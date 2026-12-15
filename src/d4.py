"""Dihedral group D4 (90° rotations and reflections) and its actions on tensors.

All conventions of the project are fixed here, once, and checked by ``tests/test_d4.py``.

Conventions
-----------
* Geographic frame: ``u`` = eastward component, ``v`` = northward component.
  In image coordinates row 0 is north: a displacement (u, v) means
  ``d_col = +u`` and ``d_row = -v``.
* An element is a pair ``(r, s)`` with ``r`` in {0, 1, 2, 3} (number of counter-clockwise
  90° rotations) and ``s`` in {0, 1} (left-right reflection). Its index is
  ``g = 4 * s + r``; the identity has index 0.
* Action on an image: first the reflection ``torch.flip(x, dims=(-1,))`` if ``s = 1``,
  then ``torch.rot90(x, r, dims=(-2, -1))``.
* Associated 2x2 matrix, acting on (u, v): ``M_g = R^r F^s`` with
  ``R = [[0, -1], [1, 0]]`` (counter-clockwise rotation: (u, v) -> (-v, u)) and
  ``F = [[-1, 0], [0, 1]]`` (left-right reflection: (u, v) -> (-u, v)).
* The multiplication table ``MUL`` and the inverses ``INV`` are **computed** from the
  matrices: ``M_{MUL[a, b]} = M_a @ M_b``. All actions below are left actions:
  ``act(act(x, b), a) == act(x, MUL[a, b])``.

Field types
-----------
* Scalar (trivial representation): only positions move, ``(g.f)(x) = f(g^-1 x)``.
* Vector (standard representation): ``(g.w)(x) = M_g w(g^-1 x)``.
* Regular (8 sub-channels, one per group element, axis ``-3`` of a tensor
  ``(..., 8, H, W)``): ``(g.f)(h, x) = f(g^-1 h, g^-1 x)``.
"""

from __future__ import annotations

import torch

from src.constants import VECTOR_IDX

ORDER = 8
IDENTITY = 0

# Elements (r, s), ordered by index g = 4 * s + r.
ELEMENTS: list[tuple[int, int]] = [(g % 4, g // 4) for g in range(ORDER)]

_R = torch.tensor([[0, -1], [1, 0]], dtype=torch.long)
_F = torch.tensor([[-1, 0], [0, 1]], dtype=torch.long)
_I = torch.eye(2, dtype=torch.long)


def element_index(r: int, s: int) -> int:
    """Index of element ``(r, s)`` (``r`` quarter turns, reflection if ``s``)."""
    return 4 * (s % 2) + (r % 4)


def _matrix(r: int, s: int) -> torch.Tensor:
    m = torch.linalg.matrix_power(_R, r)
    return m @ (_F if s else _I)


# Integer matrices (8, 2, 2) acting on (u, v).
MATRICES: torch.Tensor = torch.stack([_matrix(r, s) for r, s in ELEMENTS])


def _index_of_matrix(m: torch.Tensor) -> int:
    for g in range(ORDER):
        if torch.equal(MATRICES[g], m):
            return g
    raise ValueError(f"matrix not in D4: {m.tolist()}")


# Multiplication table: M[MUL[a, b]] = M[a] @ M[b].
MUL: torch.Tensor = torch.tensor(
    [[_index_of_matrix(MATRICES[a] @ MATRICES[b]) for b in range(ORDER)] for a in range(ORDER)],
    dtype=torch.long,
)
# Inverses: MUL[g, INV[g]] = IDENTITY.
INV: torch.Tensor = torch.tensor(
    [int((MUL[g] == IDENTITY).nonzero()[0, 0]) for g in range(ORDER)], dtype=torch.long
)


def compose(a: int, b: int) -> int:
    """Index of ``a . b`` (``b`` is applied first, then ``a``)."""
    return int(MUL[a, b])


def inverse(g: int) -> int:
    """Index of ``g^-1``."""
    return int(INV[g])


def matrix(g: int, dtype: torch.dtype = torch.float32, device=None) -> torch.Tensor:
    """2x2 matrix of ``g`` acting on (u, v), in the requested dtype and device."""
    return MATRICES[g].to(dtype=dtype, device=device)


# --------------------------------------------------------------------------------------
# Actions on tensors
# --------------------------------------------------------------------------------------


def transform_spatial(x: torch.Tensor, g: int) -> torch.Tensor:
    """Transform the last two axes ``(H, W)`` of ``x`` by ``g`` (scalar field).

    Left-right reflection if ``s = 1``, then ``r`` counter-clockwise 90° rotations.
    Requires ``H == W`` whenever ``r`` is odd.
    """
    r, s = ELEMENTS[g]
    if s:
        x = torch.flip(x, dims=(-1,))
    if r:
        x = torch.rot90(x, r, dims=(-2, -1))
    return x


def rotate_vectors(w: torch.Tensor, g: int, dim: int = -3) -> torch.Tensor:
    """Apply ``M_g`` to the (u, v) components stored along axis ``dim`` (size 2).

    Positions are left unchanged: see ``act_vector`` for the full action.
    """
    m = matrix(g, dtype=w.dtype, device=w.device)
    w = w.movedim(dim, -1)
    w = w @ m.T  # (..., 2): w'_i = sum_j M_ij w_j
    return w.movedim(-1, dim)


def act_vector(w: torch.Tensor, g: int) -> torch.Tensor:
    """Action of ``g`` on a vector field ``w`` of shape ``(..., 2, H, W)``."""
    return rotate_vectors(transform_spatial(w, g), g, dim=-3)


def act_regular(f: torch.Tensor, g: int) -> torch.Tensor:
    """Action of ``g`` on a regular field ``f`` of shape ``(..., 8, H, W)``.

    ``(g.f)(h, x) = f(g^-1 h, g^-1 x)``: spatial transform, then permutation of the
    group axis (axis ``-3``): the new component ``h`` is the old component ``MUL[g^-1, h]``.
    """
    if f.shape[-3] != ORDER:
        raise ValueError(f"group axis has size {f.shape[-3]}, expected {ORDER}")
    perm = MUL[inverse(g)].to(f.device)
    return transform_spatial(f, g).index_select(-3, perm)


def apply_d4(x: torch.Tensor, g: int, vector_idx: tuple[int, int] = VECTOR_IDX) -> torch.Tensor:
    """Action of ``g`` on an input tensor ``(..., C, H, W)`` (``CHANNELS`` order).

    All channels are transformed spatially; in addition, the two wind channels
    ``vector_idx = (iu, iv)`` are rotated by ``M_g``. Used by the equivariance test and
    by D4 data augmentation.
    """
    out = transform_spatial(x, g)
    iu, iv = vector_idx
    m = matrix(g, dtype=x.dtype, device=x.device)
    u, v = out[..., iu, :, :], out[..., iv, :, :]
    new_u = m[0, 0] * u + m[0, 1] * v
    new_v = m[1, 0] * u + m[1, 1] * v
    out = out.clone()
    out[..., iu, :, :] = new_u
    out[..., iv, :, :] = new_v
    return out


def apply_d4_target(y: torch.Tensor, g: int) -> torch.Tensor:
    """Action of ``g`` on a target or mask ``(..., H, W)`` (scalar field)."""
    return transform_spatial(y, g)
