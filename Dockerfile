# Builds all ShardSearch binaries into one small image. Each compose service runs a different binary from it.
FROM rust:1-bookworm AS build
WORKDIR /src
COPY . .
# The repo's .cargo/config.toml compiles for the build machine's own CPU (target-cpu=native), which can crash with
# "illegal instruction" when the image runs on a different CPU. The image therefore builds for a generic CPU.
# For a faster kernel on a known CPU: docker build --build-arg RUSTFLAGS="-C target-cpu=x86-64-v3" .
ARG RUSTFLAGS=""
ENV RUSTFLAGS=${RUSTFLAGS}
RUN rm -f .cargo/config.toml \
 && cargo build --release --locked --bins \
 && mkdir /out && cp target/release/shardsearch-server target/release/shardsearch-router target/release/shardsearch-loadgen target/release/shardsearch-rag /out/

FROM debian:bookworm-slim
RUN useradd --system --create-home --uid 10001 shardsearch && mkdir /data /store && chown shardsearch /data /store
COPY --from=build /out/ /usr/local/bin/
USER shardsearch
EXPOSE 50051 50100
CMD ["shardsearch-server", "--dir", "/data", "--dim", "256", "--addr", "0.0.0.0:50051"]
