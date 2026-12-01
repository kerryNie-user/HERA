# HERA: Hybrid Ellipsoid-Routed and Adaptive Spectral Bit-Plane Quantization

[English](README.md) | 简体中文

**HERA**（*Hybrid Ellipsoid-Routed and Adaptive Spectral Bit-Plane Quantization*）是面向 GPU 原生近似最近邻检索（GPU-Native ANNS）的量化倒排索引（IVF）核心引擎。本代码包仅保留 HERA 方法最新（Unified v5）的最核心算法与 CUDA C++ 算子实现，支持 `1.0`、`2.0`、`4.0 bpd`（相对 FP32 分别对应 `32x`、`16x`、`8x` 压缩率）的等字节预算检索，并原生适配同分布（ID）与零样本跨模态/分布偏移（OOD）负载。

---

## 1. 方法核心模块

HERA 基于精确的**两级簇内残差正交分解（Two-Level Residual Decomposition）**将以下四个核心模块统一协同：

1. **`HERA-Route`（单位球面 BBP 椭球粗路由）**
   将簇内切向残差归一化至单位球面消除重尾模长干扰，结合随机矩阵 Baik-Ben Arous-Péché（BBP）特征值收缩与离群簇门控，通过单次 FP16 Tensor-Core GEMM 完成全簇各向异性椭球打分（同步复用生成局部切向投影）。
2. **`HERA-Radial`（零比特代数径向控制变量提取）**
   利用原点、簇中心与样本/查询构成的余弦定理范数恒等式，在零额外编码比特、零 $D$ 维点积开销下精确恢复沿单位质心轴 $v_k = c_k / \|c_k\|_2$ 的径向内积，消除跨模态 OOD 径向偏移方差。
3. **`HERA-Quant`（闭式分布鲁棒混合谱-Haar 量化器）**
   在硬件对齐的 32-bit（`uint32`）字粒度字节预算约束下，无需任何 OOD 查询样本，闭式联合分配局部切向 `INT8x4` 主成分（硬件 `__dp4a` 加速）、全局高比特谱头部（Head）与强制保留的无偏 Haar 旋转尾部（Tail, $W_T \ge 1$）。
4. **`HERA-Cascade`（两阶段亚高斯认证位平面级联剪枝）**
   在 GPU HBM 中物理分离 `1-bit` 符号位平面（`MSB`）与低位精化位平面（`Ref`）：Pass 1 仅扫描局部 `INT8` 分量与 `1-bit MSB` 并计算降方差亚高斯距离下界，跳过 `90%–99%` 候选向量的精化位平面读取；Pass 2 对未剪枝候选采用无损 `int64` 整数中心化还原精确多比特内积。

---

## 2. 项目目录结构

```text
HERA/
├── README.md                  # 英文项目说明文档
├── README.zh-CN.md            # 中文项目说明文档
├── pyproject.toml             # 标准 Python 包构建与元数据配置
├── requirements.txt           # 核心运行依赖列表
├── hera/                      # HERA 核心 Python + CUDA C++ 包
│   ├── __init__.py            # 公共 API 导出（HERAIndex, IVFPartition 等）
│   ├── _ext.py                # CUDA C++ 扩展自动架构检测与 JIT 编译加载器
│   ├── partition.py           # GPU k-means 倒排分簇、预计算范数与单位径向轴
│   ├── quantizer.py           # 闭式 OOD 鲁棒比特预算优化器与 32-bit 位平面编码器
│   ├── index.py               # HERAIndex 核心类（离线两级分解建库与在线 GPU 检索）
│   └── csrc/
│       └── hera_kernels.cu    # 核心 CUDA C++ 算子（BBP 路由、共享内存查询准备、两阶段级联检索、位平面打包）
└── examples/
    └── quickstart.py          # 端到端快速运行示例（支持内置合成 OOD 数据或 HDF5 标准集）
```

---

## 3. 环境要求与安装

### 硬件与软件依赖
- **GPU**：NVIDIA CUDA GPU（推荐 Compute Capability $\ge 8.0$，如 RTX 3090 / 4090 / A100 / H100；自动检测当前 GPU `sm_XX` 架构编译）
- **CUDA Toolkit**：需包含 `nvcc` 编译器（建议 CUDA 11.8+ / 12.x+，与 PyTorch CUDA 版本匹配）
- **C++ 编译器**：支持 C++17 的主机编译器（Linux 下为 `g++`，Windows 下为 MSVC `cl.exe`）
- **Python**：`>= 3.10`，依赖 `torch >= 2.1.0`、`numpy >= 1.24.0`、`ninja >= 1.11.0`

### 安装方式

在项目根目录下执行开发模式安装（首次调用时会自动通过 `ninja` JIT 编译并缓存 `hera_kernels.cu`）：

```bash
pip install -r requirements.txt
pip install -e .
```

如需运行 `ann-benchmarks` 格式的 `.hdf5` 数据集评测，可额外安装 `h5py`：

```bash
pip install h5py
```

> **可选环境变量**：可通过设置 `HERA_CUDA_BUILD_DIR=/path/to/cache` 指定 CUDA 扩展编译产物的缓存目录；未设置时默认使用 PyTorch 标准用户缓存目录。

---

## 4. 快速开始

### 4.1 命令行一键验证

无需下载外部数据集，直接运行内置的各向异性 + OOD 偏移合成基准，验证 CUDA 算子编译以及 `1b / 2b / 4b` 三个压缩档位的召回率、吞吐率（QPS）与有效扫描位宽（`Eff-bpd`）：

```bash
python examples/quickstart.py
```

在标准 `ann-benchmarks` 格式的 HDF5 数据集（包含 `train` 与 `test` 切分，如 SIFT-1M、GIST-1M、GloVe-1.2M、COCO-CLIP-OOD 等）上运行评测：

```bash
python examples/quickstart.py --hdf5 /path/to/dataset.hdf5 --bpd 1,2,4 --nprobe 32 --topk 10
```

### 4.2 Python 核心 API 示例

#### 方式一：单行直接构建与检索

```python
import torch
from hera import HERAIndex

device = torch.device("cuda:0")
base = torch.randn(200_000, 512, device=device, dtype=torch.float32)
queries = torch.randn(1_000, 512, device=device, dtype=torch.float32)

# 构建 2.0 bpd (16x 压缩) HERA 索引；余弦/内积归一化检索可传 metric="angular"
index = HERAIndex.from_vectors(base, bpd=2, metric="l2")
print(index.memory_info())

# 在线 GPU 批量检索 Top-10 近邻
indices, sq_dists = index.search(queries, nprobe=32, topk=10)
```

#### 方式二：多比特档位共享同一个 `IVFPartition` 并查看级联剪枝统计

```python
from hera import IVFPartition, HERAIndex

# 一次 GPU k-means 倒排分簇，供多个压缩率索引共享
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

## 5. 核心参数说明

`HERAIndex` 所有超参数均锁定为零样本理论默认值，跨不同谱分布与 OOD 数据集无需手工调参：

| 参数名 | 默认值 | 说明 |
| :--- | :---: | :--- |
| `bpd` | `2` | 目标编码位宽预算，支持 `{1, 2, 4}`（对应每向量 `4 * ceil(D/32) * bpd` 字节） |
| `tau_route` | `0.28` | `HERA-Route` 单位球面 BBP 椭球路由尺度系数 $\tau_{\mathrm{route}}$ |
| `beta_guard` | `0.18` | `HERA-Route` 最大相对距离折减护栏上界 $\beta$ |
| `eta_ood` | `0.18` | `HERA-Quant` 闭式预算优化中的各向同性 OOD 查询先验混合权重 $\eta$ |
| `nu_max` | `3.5` | `HERA-Quant` 尾部子采样比上界 $\nu_{\max} = D_T / m_T$ |
| `z_cert` | `2.90` | `HERA-Cascade` 亚高斯位平面剪枝置信系数 $z_{\mathrm{cert}}$ |
| `enable_routing` | `True` | 是否启用单位球面 BBP 椭球粗路由（关闭时退化为标准球面质心路由） |
| `enable_radial` | `True` | 是否启用零比特径向控制变量正交提取 |
| `enable_local_spikes` | `True` | 是否允许分配局部切向 `INT8x4`（`__dp4a`）主成分 |
| `enable_spectral_bands` | `True` | 是否启用双频段全局谱头部 + 无偏 Haar 尾部自适应划分 |
| `enable_cascade` | `True` | 是否启用两阶段亚高斯认证位平面级联剪枝 |
