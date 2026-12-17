"""Tests for the helpers of the wind sanity check (src/visualize.py)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

from src.constants import N_CHANNELS, PREV_FIRE_IDX, VECTOR_IDX  # noqa: E402
from src.visualize import COLORS, fire_rgb, plot_wind_arrows  # noqa: E402


def _masks():
    prev = np.zeros((16, 16))
    prev[8, 8] = 1
    return prev, np.zeros((16, 16))


def test_fire_rgb_colors():
    prev, y = _masks()
    y[8, 8] = 1  # still burning: drawn as fire today
    y[9, 8] = 1  # new fire
    y[0, 0] = -1
    img = fire_rgb(prev, y)
    assert np.allclose(img[8, 8], to_rgb(COLORS["fire_today"]))
    assert np.allclose(img[9, 8], to_rgb(COLORS["fire_new"]))
    assert np.allclose(img[0, 0], to_rgb(COLORS["unknown"]))
    assert np.allclose(img[5, 5], to_rgb(COLORS["surface"]))


def test_arrows_follow_row0_north():
    """A northward wind (v > 0) is drawn upwards: towards row 0."""
    prev, y = _masks()
    x = np.zeros((N_CHANNELS, 16, 16), dtype=np.float32)
    x[PREV_FIRE_IDX] = prev
    x[VECTOR_IDX[1]] = 2.0
    fig, ax = plt.subplots()
    plot_wind_arrows(x, y, ax, step=4)
    q = ax.collections[0]
    assert np.all(q.V < 0) and np.all(q.U == 0)  # d_row = -v
    plt.close(fig)


def test_fire_rgb_and_plot_run():
    prev, y = _masks()
    prev[0, :] = -1
    y[9, 8] = 1
    img = fire_rgb(prev, y)
    assert img.shape == (16, 16, 3)
    assert not np.allclose(img[8, 8], img[9, 8])  # today vs new fire
    x = np.zeros((N_CHANNELS, 16, 16), dtype=np.float32)
    x[PREV_FIRE_IDX] = prev
    x[VECTOR_IDX[0]] = 2.0
    fig, ax = plt.subplots()
    plot_wind_arrows(x, y, ax, step=4)
    plt.close(fig)
