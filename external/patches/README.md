# Local patches to the official DROID-SLAM

`external/DROID-SLAM` is a git submodule of this project, pinned at the official commit below. It runs on this
Windows machine only with the local changes saved here. What each change does: `external/PATCHES.md`.

| Repo | Base commit | Patch |
|---|---|---|
| princeton-vl/DROID-SLAM | `2dfd39f` | `droid-slam.patch` (5 files: `setup.py`, `evaluation_scripts/test_euroc.py`, 3 CUDA kernels in `src/`) |
| thirdparty/lietorch (submodule of DROID-SLAM) | `7f68764` | `lietorch.patch` (9 files: kernels in `lietorch/extras/`, headers in `lietorch/include/`) |
| thirdparty/pytorch_scatter (submodule of DROID-SLAM) | `6cf77c4` | none |

Recreate the patched tree from a fresh clone:
```
git submodule update --init --recursive external/DROID-SLAM
git -C external/DROID-SLAM apply ../patches/droid-slam.patch
git -C external/DROID-SLAM/thirdparty/lietorch apply ../../../patches/lietorch.patch
```
Exported on 2026-12-01 with `git diff`; `git apply --check --reverse` against the working tree passed for both.
