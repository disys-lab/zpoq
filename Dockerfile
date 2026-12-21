# zpoq CLI image (linux/amd64). Built by the #dockerbuild job in
# .github/workflows/multi-build.yml.
#
# Note: this build is not reproducible, so the guest image ID inside this
# image is specific to it. Verifiers should not trust a vk made from it
# without rebuilding.

FROM rust:1-bookworm AS build
RUN cargo install rzup && rzup install rust
WORKDIR /src
COPY . .
RUN cargo build --release --bin zpoq

FROM debian:bookworm-slim
LABEL org.opencontainers.image.source=https://github.com/disys-lab/zpoq
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates libstdc++6 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/target/release/zpoq /usr/local/bin/zpoq
COPY LICENSE NOTICE /usr/share/doc/zpoq/
ENTRYPOINT ["zpoq"]
