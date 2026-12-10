"""Swiggy Care Copilot source package.

PyTorch and XGBoost each ship their own OpenMP runtime on macOS; loading both in one process (agent, API)
crashes with a segmentation fault unless OpenMP uses a single thread. Setting it here, before either library
is imported through src, keeps every entry point safe. It does not change any model output.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
