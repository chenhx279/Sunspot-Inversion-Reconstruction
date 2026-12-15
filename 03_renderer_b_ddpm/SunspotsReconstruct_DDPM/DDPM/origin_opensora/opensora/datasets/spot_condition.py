"""Per-frame sunspot parameter condition tokens.

The generative model is conditioned on a flat numeric vector that is the
concatenation of the normalized white-light flux window and, for every frame of
that window, a fixed-length spot-parameter block::

    condition = [flux_0, ..., flux_{T-1}, spot_0 (46), ..., spot_{T-1} (46)]

`spot_params/spot_params_tokens.csv` (produced by `spot_params/build_spot_params.py`)
already stores the *normalized* per-frame block, so this module only has to look
rows up by timestamp and concatenate them.  The normalization constants live in
`spot_params/norm_stats.json` and must be identical for training and inference.

Layout of one frame block (``SPOT_TOKEN_DIM`` = 46 = 1 + 3 * 15)::

    [n_groups, (lon, lat, A_spot_msh) x N_MAX]

* ``lon``/``lat`` are Stonyhurst degrees (signed, west positive) scaled by 1/90,
* ``A_spot_msh`` is the de-projected true spot area in MSH, sqrt-scaled,
* omitted slots are all zeros; because ``lon``/``lat`` are signed, ``0`` means
  "disk centre" and the *valid flag is* ``A_spot_msh > 0``.
"""

import csv
import datetime as _dt
import os
import re

import numpy as np

#: Tokens emitted for one frame: n_groups + 3 fields x N_MAX(=15).
SPOT_TOKEN_DIM = 46
#: Number of groups the token layout has room for.
SPOT_N_MAX = 15
#: Fields stored per group, in token order.
SPOT_FIELDS = ("lon", "lat", "A_spot_msh")

#: HMI report filenames embed ``YYYYMMDD_HHMMSS`` right before the ``_TAI`` tag.
_TIMESTAMP_RE = re.compile(r"(\d{8}_\d{6})")
_TIMESTAMP_FMT = "%Y%m%d_%H%M%S"


def parse_timestamp(name):
    """Return the first ``YYYYMMDD_HHMMSS`` found in *name*, or ``None``."""
    match = _TIMESTAMP_RE.search(os.path.basename(str(name)))
    return match.group(1) if match else None


def _ts_to_datetime(ts):
    return _dt.datetime.strptime(ts, _TIMESTAMP_FMT)


def _datetime_to_ts(moment):
    return moment.strftime(_TIMESTAMP_FMT)


def _resolve_spot_csv(csv_path):
    """Resolve *csv_path*, falling back to a search up the directory tree.

    Configs are launched from different working directories (repo root vs. the
    reproduce folder), so a plain relative path is unreliable.  When the given
    path does not exist we walk up from it looking for
    ``spot_params/spot_params_tokens.csv``.
    """
    path = os.path.expanduser(str(csv_path))
    if os.path.exists(path):
        return path
    if not os.path.isabs(path):
        candidate = os.path.abspath(path)
        if os.path.exists(candidate):
            return candidate
    probe = os.path.dirname(os.path.abspath(path))
    for _ in range(8):
        candidate = os.path.join(probe, "spot_params", "spot_params_tokens.csv")
        if os.path.exists(candidate):
            return candidate
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    return path


class SpotTokenTable:
    """Timestamp -> normalized spot token block lookup.

    Args:
        csv_path: Path to ``spot_params_tokens.csv``.
        token_dim: Expected block width; checked against the file header so that
            a stale CSV (different ``N_MAX``) fails loudly instead of silently
            producing a vector the model cannot digest.
        zero: When True every block is returned as zeros.  This keeps the
            condition length identical while removing the sunspot information,
            which is the natural ablation / unconditional baseline.
    """

    def __init__(self, csv_path, token_dim=SPOT_TOKEN_DIM, zero=False):
        self.csv_path = _resolve_spot_csv(csv_path)
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"spot token CSV not found: {self.csv_path}")

        self.token_dim = token_dim
        self.tokens = {}
        with open(self.csv_path, "r", newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            if header is None:
                raise ValueError(f"spot token CSV is empty: {self.csv_path}")
            width = len(header) - 1  # minus the leading `timestamp` column
            if width != token_dim:
                raise ValueError(
                    f"spot token CSV {self.csv_path} holds {width} tokens per frame, "
                    f"expected {token_dim}. Re-run spot_params/build_spot_params.py "
                    f"and update SPOT_TOKEN_DIM / text_encoder.model_max_length."
                )
            for row in reader:
                if not row or not row[0].strip():
                    continue
                if len(row) != width + 1:
                    raise ValueError(
                        f"malformed row {row[0]!r} in {self.csv_path}: "
                        f"{len(row)} columns, expected {width + 1}"
                    )
                self.tokens[row[0].strip()] = np.asarray(row[1:], dtype=np.float32)

        if not self.tokens:
            raise ValueError(f"spot token CSV has no data rows: {self.csv_path}")

        self.zero = bool(zero)
        if self.zero:
            self.tokens = {key: np.zeros_like(value) for key, value in self.tokens.items()}

        self._zero = np.zeros(token_dim, dtype=np.float32)
        self.n_hits = 0
        self.n_misses = 0

    def __len__(self):
        return len(self.tokens)

    def __contains__(self, timestamp):
        return timestamp in self.tokens

    def frame(self, timestamp):
        """Normalized block for one frame; all-zero block when unknown."""
        block = self.tokens.get(timestamp)
        if block is None:
            self.n_misses += 1
            return self._zero
        self.n_hits += 1
        return block

    def sequence(self, timestamps):
        """Concatenated blocks for *timestamps*, shape ``(len(timestamps) * dim,)``."""
        if not timestamps:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate([self.frame(ts) for ts in timestamps])

    def coverage(self):
        """Fraction of lookups that resolved to a real row (diagnostics)."""
        total = self.n_hits + self.n_misses
        return 1.0 if total == 0 else self.n_hits / total

    # -- timestamp helpers -------------------------------------------------
    @staticmethod
    def parse_start_timestamp(name):
        """Best-effort ``YYYYMMDD_HHMMSS`` extraction from a prompt filename."""
        return parse_timestamp(name)

    @staticmethod
    def timestamps_from_filenames(filenames):
        """Extract frame timestamps from report PNG filenames (order preserved)."""
        timestamps = []
        for name in filenames:
            timestamp = parse_timestamp(name)
            if timestamp is None:
                raise ValueError(f"cannot parse a YYYYMMDD_HHMMSS timestamp from {name!r}")
            timestamps.append(timestamp)
        return timestamps

    @staticmethod
    def timestamps_from_start(start_timestamp, num_frames, step_hours=12):
        """Consecutive timestamps starting at *start_timestamp*.

        Used by the inference path where only the window-start file name is known.
        """
        start = _ts_to_datetime(start_timestamp)
        step = _dt.timedelta(hours=step_hours)
        return [_datetime_to_ts(start + i * step) for i in range(num_frames)]


def build_condition(flux, spot_blocks):
    """Concatenate the flux window with the flattened spot blocks.

    Args:
        flux: 1-D sequence of normalized flux values (length ``T``).
        spot_blocks: 1-D sequence of normalized spot tokens (length ``T * 46``)
            or ``None`` to fall back to flux-only conditioning.

    Returns:
        ``np.ndarray`` float32 of length ``T`` (+ ``T * 46``).
    """
    flux = np.asarray(flux, dtype=np.float32).reshape(-1)
    if spot_blocks is None:
        return flux
    spot_blocks = np.asarray(spot_blocks, dtype=np.float32).reshape(-1)
    return np.concatenate([flux, spot_blocks])
