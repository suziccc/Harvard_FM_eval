"""Harvard Eye external evaluation kit."""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic cuBLAS; must be set before CUDA starts

__version__ = "1.0.3"
