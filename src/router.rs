//! Router and cluster coordinator.
//!
//! The router speaks the same gRPC API as a node and spreads the data over several *groups*. A group is either one
//! standalone node, or several replicas of one shard (one leader, the rest followers).
//!
//! * Insert: round-robin over groups, sent to the group's leader. The reply carries a global id,
//!   `(group << 32) | local_id`, so the router needs no state of its own and survives restarts.
//! * Search: sent to every group's leader in parallel; the per-group top-k lists are merged into a global top-k.
//!   The global nearest neighbours are always inside the union of the per-group top-k, so merging loses nothing.
//! * Failures: a search fails with UNAVAILABLE if any group does not answer in time, unless the router runs with
//!   `allow_partial`, in which case it answers from the groups that did and reports how many were missing.
//!   An insert that cannot reach a group moves on to the next group. A timeout is *not* retried elsewhere, because
//!   the first node may have stored the vector.
//!
//! Coordinator (replicated groups only)
//! Every `tick` the router asks each replica for its status and keeps the group healthy:
//! * a reachable leader at the highest epoch is the leader; any other node still claiming leadership is fenced;
//!   replicas the leader does not know about, or considers down, are re-attached (the leader repairs their logs);
//! * no such leader (it died, or the cluster just started): the reachable replica with the most complete log is
//!   promoted at a new, higher epoch, and the others are fenced. A lost leader must be missing for two ticks first.
//!
//! The coordinator is a single process, not a consensus group. If it dies, running nodes keep serving but nobody
//! reacts to failures until it restarts, which is safe because it keeps no state (it relearns it from the nodes).
//! Across a failover, an insert whose reply was lost may be retried and stored twice (at-least-once).

use crate::service::pb::{
    self, replica_service_client::ReplicaServiceClient, vector_service_client::VectorServiceClient, vector_service_server::VectorService,
    AddFollowerRequest, FenceRequest, InsertRequest, InsertResponse, Neighbor, NodeStatusRequest, NodeStatusResponse, PromoteRequest, SearchRequest,
    SearchResponse, StatsRequest, StatsResponse,
};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::task::JoinSet;
use tonic::transport::Channel;
use tonic::{Code, Request, Response, Status};

const NONE: usize = usize::MAX;

/// Packs a group index and that group's local id into one global id.
pub fn global_id(shard: usize, local: u64) -> u64 {
    debug_assert!(local <= u32::MAX as u64);
    ((shard as u64) << 32) | (local & 0xFFFF_FFFF)
}

/// Inverse of [`global_id`]: `(group index, local id)`.
pub fn split_id(id: u64) -> (usize, u64) {
    ((id >> 32) as usize, id & 0xFFFF_FFFF)
}

/// Merges per-group result lists (each sorted nearest first) into the global top `k`.
/// `lists[i]` holds the results of group `i` with local ids.
pub fn merge_topk(lists: &[(usize, Vec<Neighbor>)], k: usize) -> Vec<Neighbor> {
    let mut all: Vec<Neighbor> =
        lists.iter().flat_map(|(shard, hits)| hits.iter().map(move |h| Neighbor { id: global_id(*shard, h.id), distance: h.distance })).collect();
    all.sort_by(|a, b| a.distance.total_cmp(&b.distance).then(a.id.cmp(&b.id)));
    all.truncate(k);
    all
}

#[derive(Clone, Copy, Debug)]
pub struct RouterConfig {
    /// Per-call timeout towards a node.
    pub timeout: Duration,
    pub allow_partial: bool,
    /// How long a request waits for a replicated group to find a new leader.
    pub failover_wait: Duration,
    /// How often the coordinator checks the replicated groups.
    pub tick: Duration,
}

impl Default for RouterConfig {
    fn default() -> Self {
        RouterConfig {
            timeout: Duration::from_millis(2000),
            allow_partial: false,
            failover_wait: Duration::from_secs(8),
            tick: Duration::from_millis(200),
        }
    }
}

struct Replica {
    addr: String,
    data: VectorServiceClient<Channel>,
    ctl: ReplicaServiceClient<Channel>,
}

struct Group {
    replicas: Vec<Replica>,
    /// Index of the current leader, or NONE while unknown. A standalone node is always "leader" 0.
    leader: AtomicUsize,
    /// Highest epoch the coordinator has seen for this group.
    known_epoch: AtomicU64,
    misses: AtomicU32,
    had_leader: AtomicBool,
    /// The leader's log length at the previous tick; equal lengths on two ticks mean writes are quiet.
    prev_len: AtomicU64,
}

impl Group {
    fn replicated(&self) -> bool {
        self.replicas.len() > 1
    }
}

pub struct Router {
    groups: Vec<Arc<Group>>,
    next: AtomicUsize,
    cfg: RouterConfig,
}

impl Router {
    /// `groups[i]` lists the addresses (like `http://127.0.0.1:50101`) of group `i`'s replicas.
    /// A group with one address is a standalone node. Connections are lazy, so nodes may start after the router.
    pub fn new(groups: &[Vec<String>], cfg: RouterConfig) -> Result<Arc<Router>, Box<dyn std::error::Error>> {
        assert!(!groups.is_empty(), "at least one group is required");
        let mut out = Vec::new();
        for addrs in groups {
            assert!(!addrs.is_empty(), "a group needs at least one node");
            let mut replicas = Vec::new();
            for a in addrs {
                let ch = Channel::from_shared(a.clone())?.connect_timeout(cfg.timeout).connect_lazy();
                replicas.push(Replica { addr: a.clone(), data: VectorServiceClient::new(ch.clone()), ctl: ReplicaServiceClient::new(ch) });
            }
            let standalone = replicas.len() == 1;
            out.push(Arc::new(Group {
                replicas,
                leader: AtomicUsize::new(if standalone { 0 } else { NONE }),
                known_epoch: AtomicU64::new(0),
                misses: AtomicU32::new(0),
                had_leader: AtomicBool::new(false),
                prev_len: AtomicU64::new(u64::MAX),
            }));
        }
        // Start at a time-based offset so restarts do not always favour group 0.
        let start = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.subsec_nanos() as usize).unwrap_or(0);
        Ok(Arc::new(Router { groups: out, next: AtomicUsize::new(start), cfg }))
    }

    pub fn shard_count(&self) -> usize {
        self.groups.len()
    }

    /// Starts the background task that elects and repairs leaders. A no-op when no group is replicated.
    pub fn start_coordinator(self: &Arc<Self>) {
        if !self.groups.iter().any(|g| g.replicated()) {
            return;
        }
        let this = self.clone();
        tokio::spawn(async move {
            loop {
                for (i, g) in this.groups.iter().enumerate() {
                    if g.replicated() {
                        reconcile(i, g, &this.cfg).await;
                    }
                }
                tokio::time::sleep(this.cfg.tick).await;
            }
        });
    }
}

fn timed_out() -> Status {
    Status::deadline_exceeded("node did not answer in time")
}

/// Waits (up to `deadline`) until the group has a known leader.
async fn leader_of(g: &Group, deadline: Instant) -> Option<usize> {
    loop {
        let l = g.leader.load(Ordering::Acquire);
        if l != NONE {
            return Some(l);
        }
        if Instant::now() >= deadline {
            return None;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
}

/// Forget `idx` as the leader (unless someone already replaced it).
fn mark_failed(g: &Group, idx: usize) {
    if g.replicated() {
        let _ = g.leader.compare_exchange(idx, NONE, Ordering::AcqRel, Ordering::Acquire);
    }
}

async fn insert_into(g: &Group, vector: &[f32], cfg: &RouterConfig) -> Result<u64, Status> {
    let deadline = Instant::now() + cfg.failover_wait;
    loop {
        let Some(l) = leader_of(g, deadline).await else {
            return Err(Status::unavailable("no leader available"));
        };
        let mut c = g.replicas[l].data.clone();
        match tokio::time::timeout(cfg.timeout, c.insert(InsertRequest { vector: vector.to_vec() })).await {
            Ok(Ok(r)) => return Ok(r.into_inner().id),
            Ok(Err(e)) => match e.code() {
                Code::Unavailable | Code::FailedPrecondition if g.replicated() => {
                    mark_failed(g, l);
                    if Instant::now() >= deadline {
                        return Err(e);
                    }
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
                _ => return Err(e),
            },
            // Timed out: the node may have stored it. Not retried, so nothing is stored twice because of a timeout.
            Err(_) => {
                mark_failed(g, l);
                return Err(timed_out());
            }
        }
    }
}

async fn search_group(g: Arc<Group>, req: SearchRequest, cfg: RouterConfig) -> Result<Vec<Neighbor>, Status> {
    let deadline = Instant::now() + cfg.failover_wait;
    loop {
        let Some(l) = leader_of(&g, deadline).await else {
            return Err(Status::unavailable("no leader available"));
        };
        let mut c = g.replicas[l].data.clone();
        match tokio::time::timeout(cfg.timeout, c.search(req.clone())).await {
            Ok(Ok(r)) => return Ok(r.into_inner().neighbors),
            Ok(Err(e)) => match e.code() {
                Code::Unavailable | Code::FailedPrecondition if g.replicated() => {
                    mark_failed(&g, l);
                    if Instant::now() >= deadline {
                        return Err(e);
                    }
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
                _ => return Err(e),
            },
            Err(_) => {
                mark_failed(&g, l);
                return Err(timed_out());
            }
        }
    }
}

// -------------------------------------------------------------------------------- coordinator

async fn node_status(r: &Replica, timeout: Duration) -> Option<NodeStatusResponse> {
    let mut c = r.ctl.clone();
    tokio::time::timeout(timeout, c.status(NodeStatusRequest {})).await.ok()?.ok().map(|s| s.into_inner())
}

async fn reconcile(gi: usize, g: &Group, cfg: &RouterConfig) {
    let probe = cfg.timeout.min(Duration::from_millis(500));
    let mut set = JoinSet::new();
    for i in 0..g.replicas.len() {
        let r = Replica { addr: g.replicas[i].addr.clone(), data: g.replicas[i].data.clone(), ctl: g.replicas[i].ctl.clone() };
        set.spawn(async move { (i, node_status(&r, probe).await) });
    }
    let mut statuses: Vec<Option<NodeStatusResponse>> = vec![None; g.replicas.len()];
    while let Some(Ok((i, s))) = set.join_next().await {
        statuses[i] = s;
    }
    let reachable: Vec<usize> = (0..statuses.len()).filter(|i| statuses[*i].is_some()).collect();
    let max_epoch = reachable.iter().map(|i| statuses[*i].as_ref().unwrap().epoch).max().unwrap_or(0).max(g.known_epoch.load(Ordering::Acquire));
    g.known_epoch.fetch_max(max_epoch, Ordering::AcqRel);

    let live_leader = reachable.iter().copied().find(|i| {
        let s = statuses[*i].as_ref().unwrap();
        s.role == "leader" && s.epoch == max_epoch
    });

    if let Some(l) = live_leader {
        g.leader.store(l, Ordering::Release);
        g.had_leader.store(true, Ordering::Release);
        g.misses.store(0, Ordering::Release);
        let ls = statuses[l].as_ref().unwrap();
        let quiet = g.prev_len.swap(ls.len, Ordering::AcqRel) == ls.len;
        for &i in &reachable {
            if i == l {
                continue;
            }
            let s = statuses[i].as_ref().unwrap();
            // A node that still believes it leads an older epoch must stand down.
            if s.role == "leader" && s.epoch < max_epoch {
                let mut c = g.replicas[i].ctl.clone();
                let _ = tokio::time::timeout(probe, c.fence(FenceRequest { epoch: max_epoch })).await;
            }
            let attached = ls.followers.iter().find(|f| f.addr == g.replicas[i].addr).is_some_and(|f| !f.down);
            // A leader commits as soon as `min_sync` followers acknowledge, so a slower follower can be left behind and is
            // normally repaired by the next write. If writes have stopped, nothing would repair it: the coordinator does.
            let behind = quiet && (s.len != ls.len || s.last_entry_epoch != ls.last_entry_epoch);
            if !attached || behind {
                let mut c = g.replicas[l].ctl.clone();
                let req = AddFollowerRequest { epoch: max_epoch, addr: g.replicas[i].addr.clone() };
                // Catch-up can take a while for a node that was away; give it more time than a normal call.
                match tokio::time::timeout(cfg.timeout * 5, c.add_follower(req)).await {
                    Ok(Ok(_)) => eprintln!("group {gi}: {} is attached and caught up", g.replicas[i].addr),
                    Ok(Err(e)) => eprintln!("group {gi}: could not attach {}: {}", g.replicas[i].addr, e.message()),
                    Err(_) => eprintln!("group {gi}: attaching {} timed out", g.replicas[i].addr),
                }
            }
        }
        return;
    }

    // No live leader at the highest epoch.
    g.leader.store(NONE, Ordering::Release);
    if reachable.is_empty() {
        return;
    }
    let misses = g.misses.fetch_add(1, Ordering::AcqRel) + 1;
    if g.had_leader.load(Ordering::Acquire) && misses < 2 {
        return; // give a leader that just blinked one more tick
    }
    // The most complete log wins: compare the epoch of the last entry first, then the length.
    let best = *reachable
        .iter()
        .max_by(|a, b| {
            let (x, y) = (statuses[**a].as_ref().unwrap(), statuses[**b].as_ref().unwrap());
            (x.last_entry_epoch, x.len).cmp(&(y.last_entry_epoch, y.len)).then(b.cmp(a))
        })
        .unwrap();
    let new_epoch = max_epoch + 1;
    let followers: Vec<String> = (0..g.replicas.len()).filter(|i| *i != best).map(|i| g.replicas[i].addr.clone()).collect();
    let bs = statuses[best].as_ref().unwrap();
    let mut c = g.replicas[best].ctl.clone();
    match tokio::time::timeout(probe, c.promote(PromoteRequest { epoch: new_epoch, followers })).await {
        Ok(Ok(_)) => {
            eprintln!("group {gi}: promoted {} to leader at epoch {new_epoch} (log: {} entries)", g.replicas[best].addr, bs.len);
            g.known_epoch.store(new_epoch, Ordering::Release);
            g.leader.store(best, Ordering::Release);
            g.had_leader.store(true, Ordering::Release);
            g.misses.store(0, Ordering::Release);
            for &i in &reachable {
                if i != best {
                    let mut c = g.replicas[i].ctl.clone();
                    let _ = tokio::time::timeout(probe, c.fence(FenceRequest { epoch: new_epoch })).await;
                }
            }
        }
        Ok(Err(e)) => eprintln!("group {gi}: promoting {} failed: {}", g.replicas[best].addr, e.message()),
        Err(_) => eprintln!("group {gi}: promoting {} timed out", g.replicas[best].addr),
    }
}

// -------------------------------------------------------------------------------- client API

#[tonic::async_trait]
impl VectorService for Router {
    async fn insert(&self, req: Request<InsertRequest>) -> Result<Response<InsertResponse>, Status> {
        let vector = req.into_inner().vector;
        let n = self.groups.len();
        let first = self.next.fetch_add(1, Ordering::Relaxed) % n;
        let mut last_err = Status::unavailable("no group reachable");
        for step in 0..n {
            let shard = (first + step) % n;
            match insert_into(&self.groups[shard], &vector, &self.cfg).await {
                Ok(local) => return Ok(Response::new(InsertResponse { id: global_id(shard, local) })),
                // The node rejected the request itself (bad dimension, NaN): another would too.
                // A timeout is ambiguous (it may have been stored), so it is not retried elsewhere.
                Err(e) if matches!(e.code(), Code::InvalidArgument | Code::DeadlineExceeded) => return Err(e),
                Err(e) => last_err = e,
            }
        }
        Err(Status::unavailable(format!("no group accepted the insert: {}", last_err.message())))
    }

    async fn search(&self, req: Request<SearchRequest>) -> Result<Response<SearchResponse>, Status> {
        let r = req.into_inner();
        if r.k == 0 {
            return Err(Status::invalid_argument("k must be at least 1"));
        }
        let mut set = JoinSet::new();
        for (i, g) in self.groups.iter().enumerate() {
            let (g, req, cfg) = (g.clone(), SearchRequest { vector: r.vector.clone(), k: r.k, ef: r.ef }, self.cfg);
            set.spawn(async move { (i, search_group(g, req, cfg).await) });
        }
        let mut lists = Vec::new();
        let mut failed = 0u32;
        let mut first_error: Option<Status> = None;
        while let Some(joined) = set.join_next().await {
            match joined {
                Ok((i, Ok(neighbors))) => lists.push((i, neighbors)),
                Ok((_, Err(e))) => {
                    // A bad request fails identically everywhere; report it as such.
                    if e.code() == Code::InvalidArgument {
                        return Err(e);
                    }
                    failed += 1;
                    first_error.get_or_insert(e);
                }
                Err(e) => return Err(Status::internal(format!("search task failed: {e}"))),
            }
        }
        if failed > 0 && (!self.cfg.allow_partial || lists.is_empty()) {
            let why = first_error.map(|e| e.message().to_string()).unwrap_or_default();
            return Err(Status::unavailable(format!("{failed} of {} shards did not answer: {why}", self.groups.len())));
        }
        Ok(Response::new(SearchResponse { neighbors: merge_topk(&lists, r.k as usize), shards_failed: failed }))
    }

    async fn stats(&self, _: Request<StatsRequest>) -> Result<Response<StatsResponse>, Status> {
        let mut set = JoinSet::new();
        for g in &self.groups {
            let l = g.leader.load(Ordering::Acquire);
            if l == NONE {
                continue;
            }
            let mut c = g.replicas[l].data.clone();
            let timeout = self.cfg.timeout;
            set.spawn(async move { tokio::time::timeout(timeout, c.stats(StatsRequest {})).await });
        }
        let mut total = pb::StatsResponse { shards_total: self.groups.len() as u32, ..Default::default() };
        while let Some(joined) = set.join_next().await {
            if let Ok(Ok(Ok(resp))) = joined {
                let s = resp.into_inner();
                total.vectors += s.vectors;
                total.dim = s.dim;
                total.wal_bytes += s.wal_bytes;
                total.recovered_records += s.recovered_records;
                total.truncated_bytes += s.truncated_bytes;
                total.shards_up += 1;
            }
        }
        Ok(Response::new(total))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n(id: u64, d: f32) -> Neighbor {
        Neighbor { id, distance: d }
    }

    #[test]
    fn id_roundtrip() {
        for (shard, local) in [(0usize, 0u64), (0, 7), (3, 0), (5, u32::MAX as u64), (1000, 123_456)] {
            assert_eq!(split_id(global_id(shard, local)), (shard, local));
        }
    }

    #[test]
    fn merge_takes_the_global_nearest_across_shards() {
        let lists = vec![(0, vec![n(1, 0.5), n(2, 2.0)]), (1, vec![n(1, 0.1), n(9, 3.0)]), (2, vec![n(4, 1.0)])];
        let got = merge_topk(&lists, 3);
        let ids: Vec<(usize, u64)> = got.iter().map(|x| split_id(x.id)).collect();
        assert_eq!(ids, vec![(1, 1), (0, 1), (2, 4)]);
        assert!(got.windows(2).all(|w| w[0].distance <= w[1].distance));
    }

    #[test]
    fn merge_with_fewer_results_than_k_and_empty_shards() {
        let lists = vec![(0, vec![]), (1, vec![n(3, 1.0)])];
        assert_eq!(merge_topk(&lists, 10).len(), 1);
        assert!(merge_topk(&[], 5).is_empty());
    }

    #[test]
    fn ties_break_deterministically_by_id() {
        let lists = vec![(1, vec![n(5, 1.0)]), (0, vec![n(5, 1.0)])];
        let got = merge_topk(&lists, 2);
        assert_eq!(split_id(got[0].id), (0, 5));
        assert_eq!(split_id(got[1].id), (1, 5));
    }
}
