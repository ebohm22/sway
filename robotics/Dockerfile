# Ubuntu 24.04 + ROS 2 Jazzy; Jazzy's ros_gz packages select Gazebo Harmonic.
FROM rust:1.96.0-slim-bookworm@sha256:4732ca96fd086cb9be682050c3f0176288eebaac2b80aa2bcefccfaf198e1950 AS rust
FROM ros:jazzy-ros-base-noble@sha256:c3706ef0a0aa45413c07803cf433602f543b22e45b4855f6fca955c2d8ecc4e8
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive \
    CARGO_HOME=/opt/cargo \
    RUSTUP_HOME=/opt/rustup \
    PATH=/opt/cargo/bin:$PATH \
    CARGO_TARGET_DIR=/workspace/target-linux \
    ROS_DOMAIN_ID=42 \
    ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
    LIBGL_ALWAYS_SOFTWARE=1
COPY --from=rust /usr/local/cargo /opt/cargo
COPY --from=rust /usr/local/rustup /opt/rustup
COPY robotics/apt-packages.lock /opt/sway-packages.lock
RUN apt-get update \
    && xargs -r apt-get install -y --no-install-recommends < /opt/sway-packages.lock \
    && rm -rf /var/lib/apt/lists/*
RUN rustup component add clippy rustfmt
WORKDIR /workspace
COPY robotics/entrypoint.sh /sway-entrypoint.sh
ENTRYPOINT ["/sway-entrypoint.sh"]
CMD ["bash"]
