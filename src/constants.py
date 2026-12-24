"""Shared contract on input channels (INIT_REPO §2.1).

After wind conversion, a sample has 12 channels in the fixed order ``CHANNELS``:
``th`` (direction) and ``vs`` (speed) are replaced by the components ``u`` (towards east)
and ``v`` (towards north), see ``SPEC.md`` §3.2.

Warning: the TFRecord key names (``RAW_KEYS``) must be checked against the file
downloaded from Kaggle (SPEC §3.1).
"""

CHANNELS = [
    "elevation", "u", "v", "tmmn", "tmmx", "sph", "pr",
    "pdsi", "erc", "NDVI", "population", "PrevFireMask",
]
SCALAR_IDX = [0, 3, 4, 5, 6, 7, 8, 9, 10, 11]  # 10 scalar fields (trivial representation)
VECTOR_IDX = (1, 2)  # (u, v): one vector field (standard representation of D4)
PREV_FIRE_IDX = 11
N_CHANNELS = len(CHANNELS)

TARGET_KEY = "FireMask"
RAW_KEYS = [
    "elevation", "th", "vs", "tmmn", "tmmx", "sph", "pr",
    "pdsi", "erc", "NDVI", "population", "PrevFireMask", "FireMask",
]

H = W = 64

# Models without trainable parameter (``model.name``), evaluated by ``train.py`` like the
# others: reference lines of the results tables and figures, not series of an ablation.
BASELINES = ("persistence", "position")

# Normalization statistics written by src/prepare_data.py next to the processed arrays.
NORM_STATS_FILE = "norm_stats.json"
