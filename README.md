# HERA: Hybrid Ellipsoid-Routed and Adaptive Spectral Bit-Plane Quantization

English | [简体中文](README.zh-CN.md)

**HERA** (*Hybrid Ellipsoid-Routed and Adaptive Spectral Bit-Plane Quantization*) is a quantized inverted file (IVF) index engine for GPU-native approximate nearest neighbor search (ANNS). This package contains the core algorithms and CUDA C++ operators of the latest HERA method (Unified v5). It supports search under matched byte budgets at `1.0`, `2.0`, and `4.0` bits per dimension (bpd), corresponding to `32x`, `16x`, and `8x` compression relative to FP32, and is designed for both in-distribution (ID) and zero-shot cross-modal / out-of-distribution (OOD) workloads.

---

## 1. Core Components

HERA integrates four components through an exact **two-level orthogonal decomposition of within-cluster residuals**:

1. **`HERA-Route` (unit-sphere BBP ellipsoidal coarse routing)**
   Normalizes within-cluster tangential residuals onto the unit sphere to remove the influence of heavy-tailed magnitudes. It combines Baik–Ben Arous–Péché (BBP) eigenvalue shrinkage with outlier-cluster gating, scoring all clusters using anisotropic ellipsoids in a single FP16 Tensor Core GEMM while reusing the computation for local tangential projections.
2. **`HERA-Radial` (zero-bit algebraic radial control variate extraction)**
   Uses the law-of-cosines norm identity involving the origin, cluster centroid, and sample/query to exactly recover radial inner products along the unit centroid axis $v_k = c_k / \|c_k\|_2$. This requires no additional encoding bits or $D$-dimensional dot products and removes variance caused by cross-modal OOD radial shifts.
3. **`HERA-Quant` (closed-form distribution-robust hybrid spectral–Haar quantization)**
   Jointly allocates local tangential `INT8x4` principal components (accelerated by hardware `__dp4a`), a global high-bit spectral head, and a mandatory unbiased Haar-rotated tail (Tail, $W_T \ge 1$). The allocation is computed in closed form under a byte budget aligned to 32-bit (`uint32`) words, without using OOD query samples.
4. **`HERA-Cascade` (two-stage sub-Gaussian-certified bit-plane cascade pruning)**
   Physically separates the `1-bit` sign plane (`MSB`) from the lower refinement planes (`Ref`) in GPU HBM. Pass 1 scans only the local `INT8` components and `1-bit MSB`, computing a variance-reduced sub-Gaussian distance lower bound to skip refinement-plane reads for `90%–99%` of candidate vectors. Pass 2 uses lossless `int64` integer centering to recover exact multi-bit inner products for the remaining candidates.

---

## 2. Repository Structure

```text
HERA/
├── README.md                  # English overview, architecture, installation, and usage
├── README.zh-CN.md            # Chinese documentation
├── pyproject.toml             # Python package build configuration and metadata
├── requirements.txt           # Core runtime dependencies
├── hera/                      # Core Python + CUDA C++ package
│   ├── __init__.py            # Public API exports (HERAIndex, IVFPartition, etc.)
│   ├── _ext.py                # CUDA architecture detection and JIT extension loader
│   ├── partition.py           # GPU k-means IVF partitioning, norms, and unit radial axes
│   ├── quantizer.py           # Closed-form OOD-robust bit allocation and 32-bit bit-plane encoding
│   ├── index.py               # HERAIndex: offline two-level decomposition and online GPU search
│   └── csrc/
│       └── hera_kernels.cu    # BBP routing, shared-memory query preparation, cascade search, and packing
└── examples/
    └── quickstart.py          # End-to-end example with synthetic OOD data or HDF5 datasets
```

---

## 3. Requirements and Installation

### Hardware and Software

- **GPU**: NVIDIA CUDA GPU (Compute Capability $\ge 8.0$ recommended, such as RTX 3090 / 4090 / A100 / H100). The current GPU's `sm_XX` architecture is detected automatically for compilation.
- **CUDA Toolkit**: Must include the `nvcc` compiler. CUDA 11.8+ / 12.x+ is recommended, matching the CUDA version used by PyTorch.
- **C++ compiler**: A host compiler supporting C++17 (`g++` on Linux or MSVC `cl.exe` on Windows).
- **Python**: `>= 3.10`, with `torch >= 2.1.0`, `numpy >= 1.24.0`, and `ninja >= 1.11.0`.

### Installation

Run the following commands in the repository root for an editable installation. On first use, `ninja` automatically JIT-compiles and caches `hera_kernels.cu`:

```bash
pip install -r requirements.txt
pip install -e .
```

To evaluate `.hdf5` datasets in the `ann-benchmarks` format, also install `h5py`:

```bash
pip install h5py
```

> **Optional environment variable**: Set `HERA_CUDA_BUILD_DIR=/path/to/cache` to specify a directory for compiled CUDA extension artifacts. Otherwise, the standard PyTorch user cache directory is used.

---

## 4. Quick Start

### 4.1 Command-Line Example

Run the built-in synthetic benchmark with anisotropic data and an OOD query shift, without downloading external datasets. This exercises CUDA compilation and reports recall, throughput (QPS), and effective scanned bit width (`Eff-bpd`) at the `1b / 2b / 4b` compression settings:

```bash
python examples/quickstart.py
```

To evaluate an HDF5 dataset in the standard `ann-benchmarks` format, with `train` and `test` splits (such as SIFT-1M, GIST-1M, GloVe-1.2M, or COCO-CLIP-OOD):

```bash
python examples/quickstart.py --hdf5 /path/to/dataset.hdf5 --bpd 1,2,4 --nprobe 32 --topk 10
```

### 4.2 Python API Examples

#### Option 1: Build an Index Directly from Vectors and Search

```python
import torch
from hera import HERAIndex

device = torch.device("cuda:0")
base = torch.randn(200_000, 512, device=device, dtype=torch.float32)
queries = torch.randn(1_000, 512, device=device, dtype=torch.float32)

# Build a 2.0 bpd (16x compression) index; use metric="angular" for normalized cosine/inner-product search.
index = HERAIndex.from_vectors(base, bpd=2, metric="l2")
print(index.memory_info())

# Retrieve the top 10 neighbors in a GPU query batch.
indices, sq_dists = index.search(queries, nprobe=32, topk=10)
```

#### Option 2: Share an IVF Partition across Bit Budgets and Inspect Cascade Statistics

```python
from hera import IVFPartition, HERAIndex

# Run GPU k-means once and share the partition across compression settings.
part = IVFPartition(base, nlist=1024, metric="angular", seed=42)

for bpd in (1, 2, 4):
    index = HERAIndex(part, bpd=bpd)
    out = index.search(queries, nprobe=32, topk=10, return_details=True)
    print(
        f"HERA-{bpd}b | cfg={index.memory_info()['config']} | "
        f"Pruned={out.prune_pct:.1f}% | Eff-bpd={out.eff_bpd:.2f}"
    )
```

---

## 5. Parameters

`HERAIndex` uses fixed, theoretically motivated zero-shot defaults across spectral distributions and OOD datasets, without manual tuning:

| Parameter | Default | Description |
| :--- | :---: | :--- |
| `bpd` | `2` | Target encoding bit budget; supports `{1, 2, 4}`, corresponding to `4 * ceil(D/32) * bpd` bytes per vector. |
| `tau_route` | `0.28` | Unit-sphere BBP ellipsoidal routing scale $\tau_{\mathrm{route}}$ in `HERA-Route`. |
| `beta_guard` | `0.18` | Upper bound $\beta$ on the relative distance reduction in `HERA-Route`. |
| `eta_ood` | `0.18` | Mixture weight $\eta$ for the isotropic OOD query prior in the closed-form `HERA-Quant` budget optimization. |
| `nu_max` | `3.5` | Upper bound on the tail subsampling ratio $\nu_{\max} = D_T / m_T$ in `HERA-Quant`. |
| `z_cert` | `2.90` | Confidence coefficient $z_{\mathrm{cert}}$ for sub-Gaussian bit-plane pruning in `HERA-Cascade`. |
| `enable_routing` | `True` | Enable unit-sphere BBP ellipsoidal coarse routing; disabling it falls back to standard spherical centroid routing. |
| `enable_radial` | `True` | Enable zero-bit orthogonal radial control variate extraction. |
| `enable_local_spikes` | `True` | Allow allocation of local tangential `INT8x4` (`__dp4a`) principal components. |
| `enable_spectral_bands` | `True` | Enable the two-band global spectral head and unbiased Haar tail. |
| `enable_cascade` | `True` | Enable two-stage sub-Gaussian-certified bit-plane cascade pruning. |
