# Workstation image for the entities-vs-net-8 GPU work (scripts/experiments/entities_compare_v1.sh):
# the repo's pinned Rust toolchain, PyTorch for CUDA 12.8 (Blackwell and older GPUs), and MageZero at
# the commit the GPU server is written against, so a new machine only needs to clone and build.
#
#   docker build -f docker/entities-gpu.Dockerfile -t mtg-kernel-gpu .
#   docker run --gpus all -it -v $PWD:/work/mtg-kernel mtg-kernel-gpu
#
# The launcher looks for MageZero next to the repo (../magezero-ee6876b); mounting the repo at
# /work/mtg-kernel puts it beside the copy baked in at /work/magezero-ee6876b.
FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04

ARG RUST_TOOLCHAIN=1.94.1
ARG MAGEZERO_COMMIT=ee6876b

ENV DEBIAN_FRONTEND=noninteractive \
    RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo \
    PATH=/opt/venv/bin:/opt/cargo/bin:$PATH \
    GIT_LFS_SKIP_SMUDGE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential pkg-config ca-certificates curl git git-lfs \
        python3 python3-venv python3-dev gdb procps \
    && rm -rf /var/lib/apt/lists/*

# Rust, as rust-toolchain.toml pins it.
RUN curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain "$RUST_TOOLCHAIN" \
        --component clippy --component rustfmt \
    && chmod -R a+rwX /opt/rustup /opt/cargo

# Python: PyTorch (CUDA 12.8 wheels) and what the GPU servers and checks import.
RUN python3 -m venv /opt/venv \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128 \
    && pip install --no-cache-dir numpy h5py pytest py-spy

# MageZero at the GPU server's commit (its large LFS data files are not needed).
RUN git clone https://github.com/WillWroble/MageZero /work/magezero-$MAGEZERO_COMMIT \
    && git -C /work/magezero-$MAGEZERO_COMMIT checkout --quiet "$MAGEZERO_COMMIT"

WORKDIR /work/mtg-kernel
