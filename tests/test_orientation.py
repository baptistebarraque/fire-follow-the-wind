"""Tests for the orientation scores (src/orientation.py) on synthetic patches whose
orientation is known: positive with row 0 = north, negative once the rows are flipped."""

import numpy as np
import pytest

from src.orientation import aspect_score, downwind_score, latitude_score

H = W = 32
ROWS, COLS = np.mgrid[0:H, 0:W].astype(np.float64)


def test_aspect_score_sign():
    rng = np.random.default_rng(0)
    elevation = 300 * np.sin(ROWS / 4) + 50 * np.cos(COLS / 5)
    north_facing = np.gradient(elevation, axis=0)  # terrain rising southward (row 0 = north)
    ndvi = 5000 + 20 * north_facing + rng.normal(0, 50, size=(H, W))
    assert aspect_score(elevation, ndvi) > 0.5
    assert aspect_score(np.flipud(elevation), np.flipud(ndvi)) < -0.5
    assert np.isnan(aspect_score(np.zeros((H, W)), ndvi))


def test_latitude_score_sign():
    rng = np.random.default_rng(1)
    elevation = rng.uniform(0, 2000, size=(H, W))
    tmmx = 300 - 0.0065 * elevation + 0.005 * ROWS + rng.normal(0, 1e-3, size=(H, W))
    assert latitude_score(elevation, tmmx) == pytest.approx(0.005, abs=1e-4)
    assert latitude_score(np.flipud(elevation), np.flipud(tmmx)) == pytest.approx(-0.005, abs=1e-4)
    assert np.isnan(latitude_score(elevation, np.full((H, W), 290.0)))


@pytest.mark.parametrize("u,v,sign", [(0.0, 3.0, 1), (0.0, -3.0, -1), (3.0, 0.0, 0)])
def test_downwind_score_sign(u, v, sign):
    """Fire grows northward (towards row 0); a north wind should score positive."""
    prev = np.zeros((H, W))
    prev[14:18, 14:18] = 1
    y = prev.copy()
    y[13, 14:18] = 1  # one row north of the fire
    score = downwind_score(prev, y, np.full((H, W), u), np.full((H, W), v))
    assert np.sign(score) == sign


def test_downwind_score_undefined():
    prev, y = np.zeros((H, W)), np.zeros((H, W))
    assert np.isnan(downwind_score(prev, y, np.ones((H, W)), np.ones((H, W))))
    prev[5, 5] = 1
    assert np.isnan(downwind_score(prev, y, np.zeros((H, W)), np.zeros((H, W))))
