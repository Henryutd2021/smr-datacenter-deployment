"""Compute backend: CPU (numpy/scipy) or GPU (CuPy) with identical semantics, plus fast separable morphology.

Selection: `SITING_GPU=1` (or `use_gpu=True`) enables CuPy when importable and a device is present. Worker
processes pin a device round-robin (`pin_device(worker_index)`). All public functions accept and return
NumPy arrays; device transfers happen inside.
"""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
from scipy import ndimage as cpu_nd
from scipy import signal as cpu_signal


@lru_cache(maxsize=1)
def gpu_available() -> bool:
    if os.environ.get("SITING_GPU", "0") not in ("1", "true", "yes"):
        return False
    try:
        import cupy as cp

        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def n_devices() -> int:
    if not gpu_available():
        return 0
    import cupy as cp

    return cp.cuda.runtime.getDeviceCount()


def pin_device(index: int) -> int:
    """Pin this process to GPU index % n_devices (no-op on CPU). Returns the device id or -1."""
    if not gpu_available():
        return -1
    import cupy as cp

    dev = index % cp.cuda.runtime.getDeviceCount()
    cp.cuda.Device(dev).use()
    return dev


def edt(mask_false_is_feature: np.ndarray, sampling: float) -> np.ndarray:
    """Euclidean distance to the nearest False cell (i.e. pass ~feature_mask), float32 metres."""
    if gpu_available():
        import cupy as cp
        import cupyx.scipy.ndimage as gnd

        g = cp.asarray(mask_false_is_feature)
        d = gnd.distance_transform_edt(g, sampling=sampling)
        out = cp.asnumpy(d).astype(np.float32)
        del g, d
        cp.get_default_memory_pool().free_all_blocks()
        return out
    return cpu_nd.distance_transform_edt(mask_false_is_feature, sampling=sampling).astype(np.float32)


def opening_square(mask: np.ndarray, k: int) -> np.ndarray:
    """Binary opening with a k x k square, implemented as separable min/max filters (O(N) per axis).

    Border handling: erosion treats outside as False (so cores never touch the array edge unless the window
    has a halo), dilation treats outside as False.
    """
    if k <= 1:
        return mask.astype(bool)
    if gpu_available():
        import cupy as cp
        import cupyx.scipy.ndimage as gnd

        o = -1 if k % 2 == 0 else 0  # dilation origin so that erosion∘dilation matches scipy.binary_opening for even k
        g = cp.asarray(mask, dtype=cp.uint8)
        er = gnd.minimum_filter(g, size=(k, 1), mode="constant", cval=0)
        er = gnd.minimum_filter(er, size=(1, k), mode="constant", cval=0)
        di = gnd.maximum_filter(er, size=(k, 1), mode="constant", cval=0, origin=(o, 0))
        di = gnd.maximum_filter(di, size=(1, k), mode="constant", cval=0, origin=(0, o))
        out = cp.asnumpy(di).astype(bool)
        del g, er, di
        cp.get_default_memory_pool().free_all_blocks()
        return out
    o = -1 if k % 2 == 0 else 0
    m = mask.astype(np.uint8)
    er = cpu_nd.minimum_filter(m, size=(k, 1), mode="constant", cval=0)
    er = cpu_nd.minimum_filter(er, size=(1, k), mode="constant", cval=0)
    di = cpu_nd.maximum_filter(er, size=(k, 1), mode="constant", cval=0, origin=(o, 0))
    di = cpu_nd.maximum_filter(di, size=(1, k), mode="constant", cval=0, origin=(0, o))
    return di.astype(bool)


def fftconvolve_same(a: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    if gpu_available():
        import cupy as cp
        import cupyx.scipy.signal as gsig

        out = cp.asnumpy(gsig.fftconvolve(cp.asarray(a, dtype=cp.float64), cp.asarray(kernel, dtype=cp.float64), mode="same"))
        cp.get_default_memory_pool().free_all_blocks()
        return out
    return cpu_signal.fftconvolve(a, kernel, mode="same")


def block_mean(a: np.ndarray, factor: int) -> np.ndarray:
    """Mean over non-overlapping factor x factor blocks (trailing partial blocks dropped)."""
    h, w = (a.shape[0] // factor) * factor, (a.shape[1] // factor) * factor
    return a[:h, :w].reshape(h // factor, factor, w // factor, factor).mean(axis=(1, 3))


def default_workers() -> int:
    """Physical cores (SMT ignored) unless SITING_WORKERS is set."""
    env = os.environ.get("SITING_WORKERS")
    if env:
        return int(env)
    try:
        import subprocess

        out = subprocess.run(["lscpu", "-p=Core,Socket"], capture_output=True, text=True, check=True).stdout
        cores = {line for line in out.splitlines() if line and not line.startswith("#")}
        return max(4, len(cores))
    except Exception:
        return max(4, (os.cpu_count() or 8) // 2)
