"""Wind conversion: GRIDMET direction and speed -> vector (u, v) (SPEC §3.2).

GRIDMET gives ``th``, the direction the wind blows **from**, in degrees clockwise from
north (meteorological convention), and ``vs``, the speed in m/s. The model needs the
vector that points where the wind **pushes** the fire:

* ``u = -vs * sin(th)``: eastward component;
* ``v = -vs * cos(th)``: northward component.

In image coordinates (row 0 = north, columns increasing eastwards), a displacement (u, v)
moves by ``d_col = +u`` and ``d_row = -v``. This is the convention of ``src/d4.py``.

The wind must be converted **before** any normalization: an angle is not an ordinary
number (359° and 1° are close), and (u, v) must then share one common scale.
"""

from __future__ import annotations

import numpy as np


def wind_to_uv(th_deg, vs):
    """Convert GRIDMET wind (``th`` in degrees clockwise from north, direction the wind
    blows from; ``vs`` speed) into ``(u, v)`` (u towards east, v towards north).

    Works elementwise on scalars or numpy arrays of any shape; the norm of ``(u, v)``
    equals ``vs``. In image coordinates (row 0 = north): ``d_col = +u``, ``d_row = -v``.

    Example: a north wind (``th = 0``) blows towards the south, so ``u = 0, v = -vs``.
    """
    theta = np.deg2rad(th_deg)
    return -vs * np.sin(theta), -vs * np.cos(theta)


def clean_patch_wind(th_deg, vs) -> tuple[np.ndarray, np.ndarray, int]:
    """Convert the wind of one patch to ``(u, v)``, repairing invalid pixels.

    The NDWS TFRecords contain interpolation artifacts: some ``th`` values lie far outside
    [0, 360] (down to about -5e5), sometimes on half of a patch, and a few speeds are
    negative. Rules:

    * a pixel is **invalid** if ``th`` is outside [0, 360] or if ``th`` or ``vs`` is not
      finite. Its ``(u, v)`` is replaced by the mean ``(u, v)`` of the valid pixels of the
      patch (GRIDMET wind is a daily 4 km field, almost uniform over a 64 km patch);
      if no pixel is valid, ``(u, v) = (0, 0)``;
    * a negative speed is clipped to 0 (no wind) and does not make the pixel invalid.

    Args:
        th_deg: direction the wind blows from, degrees clockwise from north, shape (H, W).
        vs: wind speed, same shape.

    Returns:
        ``(u, v, n_repaired)``: float32 arrays of the input shape, and the number of
        invalid pixels whose vector was replaced by the patch mean.
    """
    th = np.asarray(th_deg, dtype=np.float64)
    speed = np.asarray(vs, dtype=np.float64)
    if th.shape != speed.shape:
        raise ValueError(f"th and vs shapes differ: {th.shape} vs {speed.shape}")

    finite_speed = np.isfinite(speed)
    with np.errstate(invalid="ignore"):
        bad = ~np.isfinite(th) | ~finite_speed | (th < 0.0) | (th > 360.0)
    speed = np.where(finite_speed, np.maximum(speed, 0.0), 0.0)
    u, v = wind_to_uv(np.where(bad, 0.0, th), speed)

    n_repaired = int(bad.sum())
    if n_repaired:
        good = ~bad
        mean_u = u[good].mean() if good.any() else 0.0
        mean_v = v[good].mean() if good.any() else 0.0
        u = np.where(bad, mean_u, u)
        v = np.where(bad, mean_v, v)
    return u.astype(np.float32), v.astype(np.float32), n_repaired
