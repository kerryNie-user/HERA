"""HERA: Hybrid Ellipsoid-Routed and Adaptive Spectral Bit-Plane Quantization for GPU-Native ANNS."""

from ._ext import load_hera_cuda
from .index import HERAIndex, SearchOutput
from .partition import IVFPartition, gpu_kmeans, random_orthogonal
from .quantizer import SpectralHaarConfig, select_hybrid_budget

__version__ = "1.0.0"

__all__ = [
    "HERAIndex",
    "IVFPartition",
    "SearchOutput",
    "SpectralHaarConfig",
    "gpu_kmeans",
    "load_hera_cuda",
    "random_orthogonal",
    "select_hybrid_budget",
]
