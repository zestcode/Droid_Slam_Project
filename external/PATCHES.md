# Local patches to third-party code (Windows native build, no WSL/Docker)

Target: Windows 11, RTX 5070 Ti Laptop (sm_120), conda env `droid` (Python 3.11), torch 2.9.1+cu130,
system CUDA 13.0, MSVC 2022 BuildTools 17.14. Build scripts: `scripts/setup_env.cmd` (full), `scripts/build_ext.cmd`
(extensions only), `scripts/build_lietorch.cmd`.

DROID-SLAM: https://github.com/princeton-vl/DROID-SLAM commit 2dfd39f (2025-05-04), cloned with --recursive.

| # | File(s) | Change | Why |
|---|---|---|---|
| 1 | `thirdparty/lietorch/setup.py` | nvcc `-gencode` sm_60..sm_75 -> `compute_120,code=sm_120` (both extensions) | CUDA 13 dropped < sm_75; only sm_120 needed here |
| 2 | `thirdparty/lietorch/setup.py`, `setup.py` | Eigen include -> `external/eigen_dl/eigen-3.4.1` | bundled Eigen (2021 master snapshot 824272c) fails in nvcc 13: `Block::operator=` deleted (SimplicialLLT in droid_kernels.cu) |
| 3 | lietorch `include/{dispatch,lietorch_cpu,lietorch_gpu}.h`, `extras/*.cu` (5), DROID `src/{altcorr_kernel,correlation_kernels,droid_kernels}.cu` | `#include <torch/extension.h>` -> under `__CUDACC__` use `<torch/types.h>` + `<ATen/ATen.h>`; MSVC .cpp unchanged | torch >= 2.6 `torch/csrc/dynamo/compiled_autograd.h(1134)` gives `C2872 'std': ambiguous symbol` in nvcc's cudafe output with MSVC; types.h + ATen do not include it (checked include closure) |
| 4 | `torch_scatter` | not built; `scripts/torch_scatter_shim` (pure PyTorch `scatter_sum` / `scatter_mean` via `index_add_`) | no Windows cu130 wheel; DROID only uses 1-D index along one dim, so index_add_ is exact |

| 5 | `evaluation_scripts/test_euroc.py` | timestamp from `os.path.basename(path)` instead of `path.split('/')[-1]` (2 places) | Windows glob returns `\` separators, so float() of the split would fail; algorithm unchanged |

Eigen 3.4.1 and 5.0.0 both compiled droid_kernels.cu with patch 3 (test 2026-11-30); 3.4.1 chosen (same 3.4 API line).
