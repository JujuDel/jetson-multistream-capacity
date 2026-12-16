# Base: jetson-containers build for L4T R39.2 / CUDA 13.2 / TensorRT 10.16.1 / Python 3.12.
# Image id recorded in docker/BASE_IMAGE (local build, not on a registry: how to build it in docker/README.md).
ARG BASE=jc1576fix:r39.2.tegra-aarch64-cu132-24.04-cudastack_standard
FROM ${BASE}

# The base image points pip at pypi.jetson-ai-lab.io/jp7/cu132, which does not exist (checked 2026-12-13).
ENV PIP_INDEX_URL=https://pypi.org/simple \
    PIP_TRUSTED_HOST= \
    PIP_VERBOSE=0

ARG TORCH=2.14.1+cu132
ARG TORCHVISION=0.29.1+cu132
RUN pip install --index-url https://download.pytorch.org/whl/cu132 \
        "torch==${TORCH}" "torchvision==${TORCHVISION}"

COPY requirements.lock.txt /tmp/requirements.lock.txt
# Lock file pins everything (incl. torch==2.14.1+cu132, resolvable thanks to the cu132 extra index).
RUN pip install --extra-index-url https://download.pytorch.org/whl/cu132 -r /tmp/requirements.lock.txt

WORKDIR /workspace
