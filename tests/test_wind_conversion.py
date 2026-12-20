"""Tests for the wind conversion (src/wind.py, SPEC §3.2).

A sign error here silently breaks the D4 augmentation, the equivariant model and the
Huygens anisotropy: these tests pin the meteorological convention.
"""

import numpy as np
import pytest

from src.wind import clean_patch_wind, wind_to_uv

ATOL = 1e-6


def test_north_wind_blows_south():
    u, v = wind_to_uv(0.0, 5.0)
    assert abs(u) < ATOL
    assert v < 0
    assert v == pytest.approx(-5.0)


def test_west_wind_blows_east():
    u, v = wind_to_uv(270.0, 3.0)
    assert u > 0
    assert u == pytest.approx(3.0)
    assert abs(v) < ATOL


def test_east_and_south_winds():
    u, v = wind_to_uv(90.0, 2.0)  # from the east -> towards the west
    assert u == pytest.approx(-2.0) and abs(v) < ATOL
    u, v = wind_to_uv(180.0, 2.0)  # from the south -> towards the north
    assert abs(u) < ATOL and v == pytest.approx(2.0)


@pytest.mark.parametrize("th", [0.0, 17.0, 45.0, 135.0, 200.5, 315.0, 359.9, 360.0])
def test_norm_equals_speed(th):
    vs = 4.2
    u, v = wind_to_uv(th, vs)
    assert np.hypot(u, v) == pytest.approx(vs)


def test_arrays_and_wrap_around():
    th = np.array([[0.0, 360.0], [1.0, 359.0]])
    vs = np.full_like(th, 2.0)
    u, v = wind_to_uv(th, vs)
    assert u.shape == v.shape == th.shape
    np.testing.assert_allclose(np.hypot(u, v), vs)
    # 0° and 360° are the same direction; 1° and 359° are mirror images in u.
    np.testing.assert_allclose([u[0, 0], v[0, 0]], [u[0, 1], v[0, 1]], atol=ATOL)
    np.testing.assert_allclose(u[1, 0], -u[1, 1], atol=ATOL)
    np.testing.assert_allclose(v[1, 0], v[1, 1], atol=ATOL)


def test_image_displacement_convention():
    """A north-west wind (from 315°) pushes towards the south-east: in the image (row 0 =
    north) the fire moves down (d_row = -v > 0) and right (d_col = u > 0)."""
    u, v = wind_to_uv(315.0, 1.0)
    d_col, d_row = u, -v
    assert d_col > 0 and d_row > 0


# --------------------------------------------------------------------------------------
# Repair of invalid pixels
# --------------------------------------------------------------------------------------


def test_clean_patch_unchanged_when_valid():
    rng = np.random.default_rng(0)
    th = rng.uniform(0, 360, size=(8, 8)).astype(np.float32)
    vs = rng.uniform(0, 10, size=(8, 8)).astype(np.float32)
    u, v, n = clean_patch_wind(th, vs)
    ref_u, ref_v = wind_to_uv(th.astype(np.float64), vs.astype(np.float64))
    assert n == 0
    assert u.dtype == v.dtype == np.float32
    np.testing.assert_allclose(u, ref_u, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(v, ref_v, rtol=1e-6, atol=1e-6)


def test_clean_patch_replaces_invalid_direction_by_patch_mean():
    th = np.full((4, 4), 270.0)  # west wind -> (u, v) = (vs, 0)
    vs = np.full((4, 4), 3.0)
    th[0, 0] = -465921.5
    th[1, 2] = 37735.6
    th[3, 3] = np.nan
    u, v, n = clean_patch_wind(th, vs)
    assert n == 3
    np.testing.assert_allclose(u, 3.0, atol=1e-5)
    np.testing.assert_allclose(v, 0.0, atol=1e-5)


def test_clean_patch_mean_uses_valid_pixels_only():
    th = np.array([[0.0, 180.0, 90.0, -5.0]])  # last pixel invalid
    vs = np.array([[1.0, 3.0, 2.0, 100.0]])
    u, v, n = clean_patch_wind(th, vs)
    assert n == 1
    ref_u, ref_v = wind_to_uv(th[0, :3], vs[0, :3])
    assert u[0, 3] == pytest.approx(ref_u.mean(), abs=1e-6)
    assert v[0, 3] == pytest.approx(ref_v.mean(), abs=1e-6)


def test_clean_patch_negative_speed_clipped():
    th = np.array([[90.0, 90.0]])
    vs = np.array([[-2.0, 2.0]])
    u, v, n = clean_patch_wind(th, vs)
    assert n == 0
    np.testing.assert_allclose(u, [[0.0, -2.0]], atol=1e-6)
    np.testing.assert_allclose(v, [[0.0, 0.0]], atol=1e-6)


def test_clean_patch_all_invalid_gives_zero_wind():
    th = np.full((3, 3), -1000.0)
    vs = np.ones((3, 3))
    u, v, n = clean_patch_wind(th, vs)
    assert n == 9
    assert not u.any() and not v.any()


def test_clean_patch_shape_mismatch():
    with pytest.raises(ValueError):
        clean_patch_wind(np.zeros((2, 2)), np.zeros((3, 3)))
