//! Primary/backup replication for one shard.
//!
//! Roles and epochs
//! * A node is `Leader`, `Follower` or `Unassigned` (just started). Only the leader serves clients.
//! * Every leadership term has an *epoch*, a number that only goes up. It is stored on disk, so it survives restarts.
//!   A node that has seen epoch N rejects anything from an epoch below N. That fences out a deposed leader: if it
//!   keeps taking writes, its followers refuse them, so it cannot acknowledge anything.
//!
//! Write path (leader)
//! 1. Log the entry locally without applying it (`Engine::stage`).
//! 2. Send it to every follower. A follower appends and applies it at once.
//! 3. If at least `min_sync` followers acknowledged, apply it locally (it becomes visible to searches) and answer
//!    the client. Otherwise remove it from the log again and answer UNAVAILABLE.
//!
//! So an acknowledged write is on the leader and on `min_sync` followers. With one follower and `min_sync = 1`, any
//! single node can fail without losing an acknowledged write.
//!
//! Log repair
//! Each log entry records the epoch it was written in. Two logs that hold an entry with the same index and epoch
//! agree on everything before it (one leader per epoch, one entry per index). Every append carries the epoch of the
//! entry before it; a follower whose log does not line up answers OUT_OF_SEQUENCE, and the leader then finds the last
//! entry on which the two logs agree (binary search over epochs), truncates the follower there and re-sends the rest.
//!
//! Who becomes leader is decided by the router (see `router.rs`), not by an election among the nodes.

use crate::engine::{Engine, EngineError};
use crate::service::pb::{
    replica_service_client::ReplicaServiceClient, replica_service_server::ReplicaService, AddFollowerRequest, AppendReason,
    AppendRequest, AppendResponse, Entry, EpochAtRequest, EpochAtResponse, FenceRequest, FollowerInfo, NodeStatusRequest, NodeStatusResponse,
    PromoteRequest, TruncateRequest,
};
use std::fs::{self, File};
use std::future::Future;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::task::JoinSet;
use tonic::transport::Channel;
use tonic::{Request, Response, Status};

type ReplicaClient = ReplicaServiceClient<Channel>;

/// How long a follower that just failed is skipped, so a dead follower does not cost a timeout on every write.
const DOWN_FOR: Duration = Duration::from_millis(500);
/// Entries per request when catching a follower up.
const BATCH: u64 = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Unassigned,
    Leader,
    Follower,
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Role::Unassigned => "unassigned",
            Role::Leader => "leader",
            Role::Follower => "follower",
        }
    }
}

struct FollowerConn {
    addr: String,
    client: ReplicaClient,
    down_until: Option<Instant>,
}

struct ReplState {
    role: Role,
    epoch: u64,
    followers: Vec<FollowerConn>,
}

#[derive(Debug)]
enum ReplError {
    /// The peer knows a newer epoch (its value).
    Stale(u64),
    Rpc(Status),
    Timeout,
}

impl From<ReplError> for Status {
    fn from(e: ReplError) -> Status {
        match e {
            ReplError::Stale(epoch) => Status::failed_precondition(format!("a newer epoch ({epoch}) exists")),
            ReplError::Rpc(s) => s,
            ReplError::Timeout => Status::deadline_exceeded("peer did not answer in time"),
        }
    }
}

enum Reject {
    Stale(u64),
    Conflict,
    Io(io::Error),
}

fn load_epoch(path: &Path) -> io::Result<u64> {
    match fs::read_to_string(path) {
        Ok(s) => s.trim().parse().map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "corrupt epoch file")),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(0),
        Err(e) => Err(e),
    }
}

/// Atomically and durably replaces the epoch file.
fn store_epoch(path: &Path, epoch: u64) -> io::Result<()> {
    let tmp = path.with_extension("tmp");
    {
        let mut f = File::create(&tmp)?;
        f.write_all(epoch.to_string().as_bytes())?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    if let Some(dir) = path.parent() {
        File::open(dir)?.sync_all()?;
    }
    Ok(())
}

fn connect(addr: &str, timeout: Duration) -> Result<ReplicaClient, Status> {
    let endpoint = Channel::from_shared(addr.to_string()).map_err(|e| Status::invalid_argument(format!("bad address {addr}: {e}")))?;
    Ok(ReplicaServiceClient::new(endpoint.connect_timeout(timeout).connect_lazy()))
}

fn engine_status(e: EngineError) -> Status {
    match e {
        EngineError::BadDimension { .. } | EngineError::NonFinite => Status::invalid_argument(e.to_string()),
        other => Status::internal(other.to_string()),
    }
}

pub struct Replication {
    engine: Arc<Engine>,
    state: Mutex<ReplState>,
    /// Serialises leader writes (and follower catch-up) across network round trips.
    write: tokio::sync::Mutex<()>,
    epoch_path: PathBuf,
    min_sync: usize,
    timeout: Duration,
}

impl Replication {
    pub fn open(engine: Arc<Engine>, dir: &Path, min_sync: usize, timeout: Duration) -> io::Result<Arc<Replication>> {
        let epoch_path = dir.join("epoch");
        let epoch = load_epoch(&epoch_path)?;
        Ok(Arc::new(Replication {
            engine,
            // After a restart a node never assumes it is still the leader: the router decides.
            state: Mutex::new(ReplState { role: Role::Unassigned, epoch, followers: Vec::new() }),
            write: tokio::sync::Mutex::new(()),
            epoch_path,
            min_sync,
            timeout,
        }))
    }

    pub fn role(&self) -> Role {
        self.state.lock().unwrap().role
    }

    pub fn require_leader(&self) -> Result<(), Status> {
        match self.role() {
            Role::Leader => Ok(()),
            r => Err(Status::failed_precondition(format!("not the leader (this node is {})", r.as_str()))),
        }
    }

    fn status(&self) -> NodeStatusResponse {
        let st = self.state.lock().unwrap();
        let now = Instant::now();
        NodeStatusResponse {
            role: st.role.as_str().to_string(),
            epoch: st.epoch,
            len: self.engine.len(),
            last_entry_epoch: self.engine.last_entry_epoch(),
            followers: st
                .followers
                .iter()
                .map(|f| FollowerInfo { addr: f.addr.clone(), down: f.down_until.map_or(false, |t| t > now) })
                .collect(),
        }
    }

    async fn call<T>(&self, f: impl Future<Output = Result<T, Status>>) -> Result<T, ReplError> {
        match tokio::time::timeout(self.timeout, f).await {
            Ok(Ok(t)) => Ok(t),
            Ok(Err(s)) => Err(ReplError::Rpc(s)),
            Err(_) => Err(ReplError::Timeout),
        }
    }

    /// For requests that come from a leader: reject stale epochs, adopt newer ones, and become a follower.
    fn accept_leader(&self, leader_epoch: u64) -> Result<(), Reject> {
        let mut st = self.state.lock().unwrap();
        if leader_epoch < st.epoch {
            return Err(Reject::Stale(st.epoch));
        }
        if leader_epoch == st.epoch && st.role == Role::Leader {
            return Err(Reject::Conflict);
        }
        if leader_epoch > st.epoch {
            store_epoch(&self.epoch_path, leader_epoch).map_err(Reject::Io)?;
            st.epoch = leader_epoch;
        }
        if st.role != Role::Follower {
            st.role = Role::Follower;
            st.followers.clear();
        }
        Ok(())
    }

    fn step_down(&self, newer_epoch: u64) {
        let mut st = self.state.lock().unwrap();
        if newer_epoch > st.epoch && store_epoch(&self.epoch_path, newer_epoch).is_ok() {
            st.epoch = newer_epoch;
        }
        st.role = Role::Follower;
        st.followers.clear();
    }

    // ---------------------------------------------------------------- leader write path

    /// Replicated insert. Returns the entry's id (its position in the log).
    pub async fn leader_insert(self: &Arc<Self>, v: Vec<f32>) -> Result<u64, Status> {
        let _write = self.write.lock().await;
        let (epoch, followers) = {
            let st = self.state.lock().unwrap();
            if st.role != Role::Leader {
                return Err(Status::failed_precondition(format!("not the leader (this node is {})", st.role.as_str())));
            }
            let now = Instant::now();
            let f: Vec<(usize, ReplicaClient)> =
                st.followers.iter().enumerate().filter(|(_, f)| f.down_until.map_or(true, |t| t <= now)).map(|(i, f)| (i, f.client.clone())).collect();
            (st.epoch, f)
        };

        let (engine, vv) = (self.engine.clone(), v.clone());
        let index = tokio::task::spawn_blocking(move || engine.stage(&vv, epoch))
            .await
            .map_err(|e| Status::internal(format!("stage task failed: {e}")))?
            .map_err(engine_status)?;

        let mut set = JoinSet::new();
        for (i, client) in followers {
            let (this, v) = (self.clone(), v.clone());
            set.spawn(async move { (i, this.replicate_one(client, epoch, index, &v).await) });
        }
        let (mut acks, mut deposed) = (0usize, None);
        while let Some(joined) = set.join_next().await {
            match joined {
                Ok((_, Ok(()))) => acks += 1,
                Ok((_, Err(ReplError::Stale(e)))) => deposed = Some(e),
                Ok((i, Err(_))) => {
                    if let Some(f) = self.state.lock().unwrap().followers.get_mut(i) {
                        f.down_until = Some(Instant::now() + DOWN_FOR);
                    }
                }
                Err(e) => return self.abort(Status::internal(format!("replication task failed: {e}"))).await,
            }
            if deposed.is_none() && self.min_sync > 0 && acks >= self.min_sync {
                break; // enough acknowledgements: do not wait for slower followers (their tasks are dropped)
            }
        }

        if let Some(newer) = deposed {
            self.step_down(newer);
            return self.abort(Status::failed_precondition(format!("deposed: a newer epoch ({newer}) exists"))).await;
        }
        if acks < self.min_sync {
            return self.abort(Status::unavailable(format!("replicated to {acks} follower(s), {} required", self.min_sync))).await;
        }
        // Leadership may have moved while we were waiting for the followers.
        let still_leader = {
            let st = self.state.lock().unwrap();
            st.role == Role::Leader && st.epoch == epoch
        };
        if !still_leader {
            return self.abort(Status::failed_precondition("leadership changed during the write")).await;
        }
        let engine = self.engine.clone();
        let id = tokio::task::spawn_blocking(move || engine.commit_staged(&v, epoch))
            .await
            .map_err(|e| Status::internal(format!("commit task failed: {e}")))?;
        Ok(id)
    }

    async fn abort(&self, reason: Status) -> Result<u64, Status> {
        let engine = self.engine.clone();
        match tokio::task::spawn_blocking(move || engine.abort_staged()).await {
            Ok(Ok(())) => Err(reason),
            Ok(Err(e)) => Err(Status::internal(format!("could not roll back the log after a failed write: {e}"))),
            Err(e) => Err(Status::internal(format!("rollback task failed: {e}"))),
        }
    }

    async fn replicate_one(&self, mut client: ReplicaClient, epoch: u64, index: u64, v: &[f32]) -> Result<(), ReplError> {
        for attempt in 0..2 {
            let prev = if index == 0 { 0 } else { self.engine.entry_epoch(index - 1).unwrap_or(0) };
            let req = AppendRequest { leader_epoch: epoch, prev_entry_epoch: prev, entries: vec![Entry { index, entry_epoch: epoch, vector: v.to_vec() }] };
            let resp = self.call(client.append(req)).await?.into_inner();
            match resp.reason() {
                AppendReason::Ok => return Ok(()),
                AppendReason::StaleEpoch => return Err(ReplError::Stale(resp.epoch)),
                AppendReason::OutOfSequence => {
                    if attempt == 1 {
                        return Err(ReplError::Rpc(Status::aborted("follower log still does not line up after repair")));
                    }
                    self.sync_follower(&mut client, epoch, index).await?;
                }
            }
        }
        unreachable!()
    }

    // ---------------------------------------------------------------- log repair

    async fn epoch_matches(&self, client: &mut ReplicaClient, index: u64) -> Result<bool, ReplError> {
        let theirs = self.call(client.epoch_at(EpochAtRequest { index })).await?.into_inner();
        Ok(theirs.found && Some(theirs.entry_epoch) == self.engine.entry_epoch(index))
    }

    /// Makes the follower's log identical to this leader's first `leader_len` entries.
    async fn sync_follower(&self, client: &mut ReplicaClient, epoch: u64, leader_len: u64) -> Result<(), ReplError> {
        let f_len = self.call(client.status(NodeStatusRequest {})).await?.into_inner().len;
        let m = f_len.min(leader_len);
        // Largest k such that the first k entries agree. Agreement is monotone: if entry i agrees, so does everything before it.
        let mut k = m;
        if m > 0 && !self.epoch_matches(client, m - 1).await? {
            let (mut lo, mut hi) = (0u64, m - 1); // entry `hi` is known to disagree
            while lo < hi {
                let mid = (lo + hi) / 2;
                if self.epoch_matches(client, mid).await? {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            k = lo;
        }
        if f_len > k {
            self.call(client.truncate(TruncateRequest { leader_epoch: epoch, len: k })).await?;
        }
        let mut i = k;
        while i < leader_len {
            let end = (i + BATCH).min(leader_len);
            let mut entries = Vec::with_capacity((end - i) as usize);
            for j in i..end {
                let (Some(entry_epoch), Some(vector)) = (self.engine.entry_epoch(j), self.engine.vector(j)) else {
                    return Err(ReplError::Rpc(Status::internal(format!("leader is missing its own entry {j}"))));
                };
                entries.push(Entry { index: j, entry_epoch, vector });
            }
            let prev_entry_epoch = if i == 0 { 0 } else { self.engine.entry_epoch(i - 1).unwrap_or(0) };
            let resp = self.call(client.append(AppendRequest { leader_epoch: epoch, prev_entry_epoch, entries })).await?.into_inner();
            match resp.reason() {
                AppendReason::Ok => {}
                AppendReason::StaleEpoch => return Err(ReplError::Stale(resp.epoch)),
                AppendReason::OutOfSequence => return Err(ReplError::Rpc(Status::aborted("follower rejected catch-up entries"))),
            }
            i = end;
        }
        Ok(())
    }
}

#[tonic::async_trait]
impl ReplicaService for Replication {
    async fn append(&self, req: Request<AppendRequest>) -> Result<Response<AppendResponse>, Status> {
        let r = req.into_inner();
        match self.accept_leader(r.leader_epoch) {
            Ok(()) => {}
            Err(Reject::Stale(epoch)) => {
                return Ok(Response::new(AppendResponse { reason: AppendReason::StaleEpoch as i32, epoch, len: self.engine.len() }));
            }
            Err(Reject::Conflict) => return Err(Status::failed_precondition("this node is already leader in that epoch")),
            Err(Reject::Io(e)) => return Err(Status::internal(format!("could not store epoch: {e}"))),
        }
        let engine = self.engine.clone();
        let outcome = tokio::task::spawn_blocking(move || -> Result<(), EngineError> {
            if let Some(first) = r.entries.first() {
                if first.index > 0 && engine.entry_epoch(first.index - 1) != Some(r.prev_entry_epoch) {
                    return Err(EngineError::OutOfSequence { len: engine.len() });
                }
            }
            for e in &r.entries {
                engine.replica_append(e.index, e.entry_epoch, &e.vector)?;
            }
            Ok(())
        })
        .await
        .map_err(|e| Status::internal(format!("append task failed: {e}")))?;
        let epoch = self.state.lock().unwrap().epoch;
        let reason = match outcome {
            Ok(()) => AppendReason::Ok,
            Err(EngineError::OutOfSequence { .. }) => AppendReason::OutOfSequence,
            Err(e) => return Err(engine_status(e)),
        };
        Ok(Response::new(AppendResponse { reason: reason as i32, epoch, len: self.engine.len() }))
    }

    async fn truncate(&self, req: Request<TruncateRequest>) -> Result<Response<NodeStatusResponse>, Status> {
        let r = req.into_inner();
        match self.accept_leader(r.leader_epoch) {
            Ok(()) => {}
            Err(Reject::Stale(e)) => return Err(Status::failed_precondition(format!("stale epoch; this node is at {e}"))),
            Err(Reject::Conflict) => return Err(Status::failed_precondition("this node is already leader in that epoch")),
            Err(Reject::Io(e)) => return Err(Status::internal(format!("could not store epoch: {e}"))),
        }
        let engine = self.engine.clone();
        tokio::task::spawn_blocking(move || engine.truncate_to(r.len))
            .await
            .map_err(|e| Status::internal(format!("truncate task failed: {e}")))?
            .map_err(|e| Status::internal(format!("truncate failed: {e}")))?;
        Ok(Response::new(self.status()))
    }

    async fn epoch_at(&self, req: Request<EpochAtRequest>) -> Result<Response<EpochAtResponse>, Status> {
        let e = self.engine.entry_epoch(req.into_inner().index);
        Ok(Response::new(EpochAtResponse { found: e.is_some(), entry_epoch: e.unwrap_or(0) }))
    }

    async fn status(&self, _: Request<NodeStatusRequest>) -> Result<Response<NodeStatusResponse>, Status> {
        Ok(Response::new(Replication::status(self)))
    }

    async fn promote(&self, req: Request<PromoteRequest>) -> Result<Response<NodeStatusResponse>, Status> {
        let r = req.into_inner();
        let mut followers = Vec::new();
        for addr in &r.followers {
            followers.push(FollowerConn { addr: addr.clone(), client: connect(addr, self.timeout)?, down_until: None });
        }
        {
            let mut st = self.state.lock().unwrap();
            if r.epoch <= st.epoch {
                return Err(Status::failed_precondition(format!("epoch {} is not newer than this node's epoch {}", r.epoch, st.epoch)));
            }
            store_epoch(&self.epoch_path, r.epoch).map_err(|e| Status::internal(format!("could not store epoch: {e}")))?;
            st.epoch = r.epoch;
            st.role = Role::Leader;
            st.followers = followers;
        }
        Ok(Response::new(Replication::status(self)))
    }

    async fn fence(&self, req: Request<FenceRequest>) -> Result<Response<NodeStatusResponse>, Status> {
        let epoch = req.into_inner().epoch;
        {
            let mut st = self.state.lock().unwrap();
            if epoch >= st.epoch {
                if epoch > st.epoch {
                    store_epoch(&self.epoch_path, epoch).map_err(|e| Status::internal(format!("could not store epoch: {e}")))?;
                    st.epoch = epoch;
                }
                st.role = Role::Follower;
                st.followers.clear();
            }
        }
        Ok(Response::new(Replication::status(self)))
    }

    async fn add_follower(&self, req: Request<AddFollowerRequest>) -> Result<Response<NodeStatusResponse>, Status> {
        let r = req.into_inner();
        let client = connect(&r.addr, self.timeout)?;
        {
            let mut st = self.state.lock().unwrap();
            if st.role != Role::Leader || st.epoch != r.epoch {
                return Err(Status::failed_precondition("not the leader of that epoch"));
            }
            match st.followers.iter_mut().find(|f| f.addr == r.addr) {
                Some(f) => f.down_until = None,
                None => st.followers.push(FollowerConn { addr: r.addr.clone(), client: client.clone(), down_until: None }),
            }
        }
        // Hold the write lock so no write interleaves with the catch-up.
        let _write = self.write.lock().await;
        let mut client = client;
        match self.sync_follower(&mut client, r.epoch, self.engine.len()).await {
            Ok(()) => {}
            Err(ReplError::Stale(e)) => {
                self.step_down(e);
                return Err(Status::failed_precondition(format!("deposed: a newer epoch ({e}) exists")));
            }
            Err(e) => return Err(Status::unavailable(format!("could not bring {} up to date: {}", r.addr, Status::from(e).message()))),
        }
        Ok(Response::new(Replication::status(self)))
    }
}

