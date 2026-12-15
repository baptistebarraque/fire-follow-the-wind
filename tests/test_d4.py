"""Tests for the D4 group and its actions (src/d4.py).

These tests validate the conventions on which the whole equivariance of model A relies:
they must pass before writing any layer.
"""

import itertools

import pytest
import torch

from src import d4
from src.constants import N_CHANNELS, VECTOR_IDX

G = range(d4.ORDER)
PAIRS = list(itertools.product(G, G))


# --------------------------------------------------------------------------------------
# Group structure
# --------------------------------------------------------------------------------------


def test_elements_distinct_and_orthogonal():
    mats = [d4.MATRICES[g] for g in G]
    for a, b in itertools.combinations(G, 2):
        assert not torch.equal(mats[a], mats[b])
    for m in mats:
        assert torch.equal(m @ m.T, torch.eye(2, dtype=torch.long))


def test_identity_and_generators():
    assert torch.equal(d4.MATRICES[d4.IDENTITY], torch.eye(2, dtype=torch.long))
    rot = d4.element_index(1, 0)
    flip = d4.element_index(0, 1)
    # Counter-clockwise rotation: (u, v) -> (-v, u); left-right reflection: (u, v) -> (-u, v).
    assert d4.MATRICES[rot].tolist() == [[0, -1], [1, 0]]
    assert d4.MATRICES[flip].tolist() == [[-1, 0], [0, 1]]
    # Presentation relations: r^4 = s^2 = e, s r s = r^-1.
    r4 = rot
    for _ in range(3):
        r4 = d4.compose(rot, r4)
    assert r4 == d4.IDENTITY
    assert d4.compose(flip, flip) == d4.IDENTITY
    assert d4.compose(flip, d4.compose(rot, flip)) == d4.inverse(rot)


def test_group_axioms():
    for g in G:
        assert d4.compose(d4.IDENTITY, g) == g
        assert d4.compose(g, d4.IDENTITY) == g
        assert d4.compose(g, d4.inverse(g)) == d4.IDENTITY
        assert d4.compose(d4.inverse(g), g) == d4.IDENTITY
    for a, b, c in itertools.product(G, G, G):
        assert d4.compose(d4.compose(a, b), c) == d4.compose(a, d4.compose(b, c))
    # Every row and column of the table is a permutation (Latin square).
    for g in G:
        assert sorted(d4.MUL[g].tolist()) == list(G)
        assert sorted(d4.MUL[:, g].tolist()) == list(G)


# --------------------------------------------------------------------------------------
# The actions are left actions, consistent with the table
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("a,b", PAIRS)
def test_transform_spatial_is_action(a, b):
    x = torch.randn(2, 3, 9, 9)
    lhs = d4.transform_spatial(d4.transform_spatial(x, b), a)
    assert torch.equal(lhs, d4.transform_spatial(x, d4.compose(a, b)))


@pytest.mark.parametrize("a,b", PAIRS)
def test_act_regular_is_action(a, b):
    f = torch.randn(2, 3, d4.ORDER, 8, 8)
    lhs = d4.act_regular(d4.act_regular(f, b), a)
    assert torch.equal(lhs, d4.act_regular(f, d4.compose(a, b)))


@pytest.mark.parametrize("a,b", PAIRS)
def test_act_vector_is_action(a, b):
    w = torch.randn(2, 2, 8, 8)
    lhs = d4.act_vector(d4.act_vector(w, b), a)
    assert torch.allclose(lhs, d4.act_vector(w, d4.compose(a, b)))


@pytest.mark.parametrize("a,b", PAIRS)
def test_apply_d4_is_action(a, b):
    x = torch.randn(2, N_CHANNELS, 8, 8)
    lhs = d4.apply_d4(d4.apply_d4(x, b), a)
    assert torch.allclose(lhs, d4.apply_d4(x, d4.compose(a, b)))


@pytest.mark.parametrize("g", G)
def test_inverse_undoes_action(g):
    x = torch.randn(1, N_CHANNELS, 8, 8)
    assert torch.allclose(d4.apply_d4(d4.apply_d4(x, g), d4.inverse(g)), x)
    f = torch.randn(1, 2, d4.ORDER, 8, 8)
    assert torch.equal(d4.act_regular(d4.act_regular(f, g), d4.inverse(g)), f)


@pytest.mark.parametrize("g", G)
def test_apply_d4_scalar_channels_and_target(g):
    """Scalar channels and the target only undergo the spatial transform."""
    x = torch.randn(2, N_CHANNELS, 8, 8)
    out = d4.apply_d4(x, g)
    scalar = [c for c in range(N_CHANNELS) if c not in VECTOR_IDX]
    assert torch.equal(out[:, scalar], d4.transform_spatial(x[:, scalar], g))
    y = torch.randn(2, 8, 8)
    assert torch.equal(d4.apply_d4_target(y, g), d4.transform_spatial(y, g))


# --------------------------------------------------------------------------------------
# Wind / image consistency: the test that pins down the sign convention
# --------------------------------------------------------------------------------------


def _lit_pixel(img: torch.Tensor, value: float) -> tuple[int, int]:
    idx = (img == value).nonzero()
    assert idx.shape[0] == 1
    return int(idx[0, 0]), int(idx[0, 1])


@pytest.mark.parametrize("g", G)
@pytest.mark.parametrize("uv", [(1, 0), (0, 1), (2, 1), (-1, 3), (-2, -1)])
def test_wind_image_consistency(g, uv):
    """Pixel A at the centre, pixel B shifted by (u, v) (east = column +1, north = row -1).

    After ``apply_d4``, the offset from A to B must still equal the transformed wind.
    """
    u, v = uv
    size, c = 16, 8
    x = torch.zeros(N_CHANNELS, size, size)
    x[0, c, c] = 1.0  # pixel A
    x[0, c - v, c + u] = 2.0  # pixel B, shifted in the wind direction
    iu, iv = VECTOR_IDX
    x[iu] = float(u)
    x[iv] = float(v)

    out = d4.apply_d4(x, g)
    ra, ca = _lit_pixel(out[0], 1.0)
    rb, cb = _lit_pixel(out[0], 2.0)
    new_u, new_v = out[iu, 0, 0].item(), out[iv, 0, 0].item()
    # The wind stays uniform after the transform.
    assert torch.all(out[iu] == new_u) and torch.all(out[iv] == new_v)
    assert (cb - ca, -(rb - ra)) == (new_u, new_v)


# --------------------------------------------------------------------------------------
# Link between the regular and the vector representations
# --------------------------------------------------------------------------------------


def _vector_to_regular(w: torch.Tensor) -> torch.Tensor:
    """f(h, x) = <M_h e1, w(x)>: (..., 2, H, W) -> (..., 8, H, W)."""
    dirs = d4.MATRICES[:, :, 0].to(w.dtype)  # (8, 2): M_h e1
    return torch.einsum("hc,...cij->...hij", dirs, w)


def _regular_to_vector(f: torch.Tensor) -> torch.Tensor:
    """w(x) = sum_h M_h e1 f(h, x): (..., 8, H, W) -> (..., 2, H, W) (vector head of B)."""
    dirs = d4.MATRICES[:, :, 0].to(f.dtype)
    return torch.einsum("hc,...hij->...cij", dirs, f)


@pytest.mark.parametrize("g", G)
def test_vector_regular_intertwiners(g):
    """Both maps commute with the group action.

    This test ties the permutation of ``act_regular`` to the matrices of ``act_vector``:
    a direction mistake (g instead of g^-1) in either one makes it fail.
    """
    w = torch.randn(2, 2, 8, 8, dtype=torch.float64)
    lhs = _vector_to_regular(d4.act_vector(w, g))
    assert torch.allclose(lhs, d4.act_regular(_vector_to_regular(w), g))

    f = torch.randn(2, d4.ORDER, 8, 8, dtype=torch.float64)
    lhs = _regular_to_vector(d4.act_regular(f, g))
    assert torch.allclose(lhs, d4.act_vector(_regular_to_vector(f), g))
