"""Compute backend: separable opening equals scipy binary_opening; EDT equals scipy; block mean."""

import numpy as np
from scipy import ndimage

from smr_dc_learning.siting import compute


def test_opening_square_matches_scipy():
    rng = np.random.default_rng(3)
    m = rng.random((300, 260)) > 0.35
    for k in (1, 2, 5, 8, 13):
        ref = ndimage.binary_opening(m, structure=np.ones((k, k), bool)) if k > 1 else m
        got = compute.opening_square(m, k)
        # scipy's binary_opening treats the border as False for erosion too (default border_value=0)
        assert (got == ref).all(), k


def test_edt_matches_scipy():
    rng = np.random.default_rng(4)
    feat = rng.random((200, 200)) > 0.99
    got = compute.edt(~feat, sampling=90.0)
    ref = ndimage.distance_transform_edt(~feat, sampling=90.0)
    assert np.abs(got - ref).max() < 1e-3


def test_block_mean_and_workers():
    a = np.arange(36, dtype=float).reshape(6, 6)
    b = compute.block_mean(a, 3)
    assert b.shape == (2, 2) and b[0, 0] == a[:3, :3].mean()
    assert compute.default_workers() >= 4
