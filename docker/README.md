# Container images

Two images:

1. **Base image** `jc1576fix:r39.2.tegra-aarch64-cu132-24.04-cudastack_standard`: built locally with
   [jetson-containers](https://github.com/dusty-nv/jetson-containers) (L4T R39.2, CUDA 13.2, TensorRT 10.16.1,
   Python 3.12, Ubuntu 24.04). It is **not on a registry**: `docker/build.sh` fails until it exists locally.
2. **Measurement image** `jmc:r39.2-trt10.16-torch2.14.1`: `docker/build.sh` on top of the base image
   (`Dockerfile`: PyTorch cu132 wheels + `requirements.lock.txt`).

## 1. Base image

Upstream `cudastack` installs the TensorRT tarball into a directory that is only listed in `ld.so.conf.d`, so
TensorRT cannot `dlopen()` `libnvinfer_builder_resource_*.so` and every engine build fails on Jetson with
`Error Code 6: Unable to load library` (jetson-containers issue #1576). The base image was built with the fix
proposed in <https://github.com/dusty-nv/jetson-containers/pull/1776>:

| | |
|---|---|
| repository | <https://github.com/JujuDel/jetson-containers> (fork of dusty-nv/jetson-containers) |
| branch | `fix/1576-trt-builder-resource` (head of PR #1776, base `dev`) |
| commit | `7967576ea33eea3720cf5794e4d99aa67fd107d7` (one commit on top of upstream `03ebceb4739f631b2a1528bc5be674fa8f42837d`) |
| image id | `sha256:e5242fd87675171f5cfb9d056b9477e039e18bd4e8a05190b509e0741ac90cac` (recorded in `BASE_IMAGE`) |

```bash
git clone https://github.com/JujuDel/jetson-containers.git
cd jetson-containers
git checkout 7967576ea33eea3720cf5794e4d99aa67fd107d7
bash install.sh
export LSB_RELEASE=24.04
jetson-containers build --name jc1576fix cudastack:standard
```

This builds `build-essential`, `pip_cache:cu132`, `cuda`, `python` and `cudastack:standard`, and runs the package
tests. The TensorRT test of the PR builds a small engine; the original build logged
`TensorRT engine build OK`.

Provenance and caveats:

- The command above is reconstructed from the jetson-containers build logs of the original build (image tags
  `jc1576fix:r39.2.tegra-aarch64-cu132-24.04-*`, first stage `FROM ubuntu:24.04`, packages listed above) and from
  the shell history, which holds the same command with `--name jc1576` for an earlier build without the fix.
- The original build ran from the uncommitted working tree on 2026-12-12 (image created 11:00 +0100); the fix was
  committed as `7967576e` at 11:44 +0100.
  The build log shows the patched behaviour (TensorRT libraries installed to `/usr/lib/aarch64-linux-gnu`) and the
  output of the patched TensorRT test.
- A rebuild downloads CUDA, TensorRT and the other components from the jetson-containers servers again, so it will
  not reproduce the image id above byte for byte. `bench/check_image_lock.py` checks the Python packages of the
  measurement image against the lock file.
- The clean-clone smoke test of 2026-12-15 (image build, COCO annotations, ONNX export with
  identical sha256) ran on the
  measurement board, where the base image was already present locally: building the base image from scratch was
  not part of that test.

## 2. Measurement image

```bash
docker/build.sh                 # tag jmc:r39.2-trt10.16-torch2.14.1
docker/build.sh jmc:smoke-test  # any jmc:smoke-* tag for tests; never moves the measurement tag
```

Every container is started through `docker/run.sh` (as the calling user, never root; repo mounted at
`/workspace`).
