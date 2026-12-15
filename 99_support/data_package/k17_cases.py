# -*- coding: utf-8 -*-
"""Serialise the per-window results between ``step2`` and ``step3``.

``viz_30.collect`` returns one dict per window that mixes scalars, small lists
and three 240x240 arrays (``_gt``, ``_pred``, ``_mask``, ``_raw``).  Pickling it
would work, but a figure set is something a reader may want to re-draw or audit
months later, and a pickle of numpy arrays is neither portable nor inspectable.

So the split is explicit:

``cases.json``   everything JSON-safe (scalars, flags, source lists)
``cases.npz``    the arrays, one key per ``<name>_<i>`` plus an index

``load`` puts the dicts back together in the same shape ``viz_30`` produced, so
``step3`` can call the drawing functions unmodified.
"""
from __future__ import annotations

import datetime as _dt
import json
import os

import numpy as np

#: The array-valued fields ``viz_30.collect`` attaches to a case, plus the two
#: that ``step2`` adds itself (``_tokens``/``_z`` are what the mask-scale
#: ablation needs and ``collect`` drops when it frees each window).
ARRAY_KEYS = ("_gt", "_pred", "_mask", "_raw", "_tokens", "_z")

#: ``viz_30.collect`` stores each window's start as a ``datetime``; JSON has no
#: such type, and ``viz_30.fig_parameters`` feeds it straight into
#: ``matplotlib.dates``, so it has to survive the round trip as a real datetime
#: rather than as whatever ``str()`` happened to produce.
_DT_FMT = "%Y-%m-%d %H:%M:%S"


def _enc(v):
    if isinstance(v, _dt.datetime):
        return v.strftime(_DT_FMT)
    if isinstance(v, _dt.date):
        return v.strftime("%Y-%m-%d")
    return v


def _dec(key, v):
    if not isinstance(v, str):
        return v
    for fmt in (_DT_FMT, "%Y-%m-%d"):
        try:
            return _dt.datetime.strptime(v, fmt)
        except ValueError:
            continue
    return v


def save(cases: list[dict], folder: str) -> tuple[str, str]:
    os.makedirs(folder, exist_ok=True)
    flat, arrays = [], {}
    for i, c in enumerate(cases):
        row = {}
        for k, v in c.items():
            if k in ARRAY_KEYS:
                if v is not None:
                    arrays[f"{k[1:]}_{i}"] = np.asarray(v)
                row[k] = None                      # presence is recorded by JSON
            elif isinstance(v, np.generic):
                row[k] = v.item()
            elif isinstance(v, np.ndarray):
                row[k] = v.tolist()
            else:
                row[k] = _enc(v)
        flat.append(row)

    jpath = os.path.join(folder, "cases.json")
    with open(jpath, "w", encoding="utf-8") as fh:
        json.dump(flat, fh, indent=2, ensure_ascii=False, default=str)
    npath = os.path.join(folder, "cases.npz")
    np.savez_compressed(npath, n=np.array(len(cases)), **arrays)
    return jpath, npath


def load(folder: str) -> list[dict]:
    with open(os.path.join(folder, "cases.json"), "r", encoding="utf-8") as fh:
        flat = json.load(fh)
    cases = []
    with np.load(os.path.join(folder, "cases.npz"), allow_pickle=False) as z:
        for i, row in enumerate(flat):
            c = {k: _dec(k, v) for k, v in row.items()}
            for k in ARRAY_KEYS:
                key = f"{k[1:]}_{i}"
                c[k] = z[key] if key in z.files else None
            cases.append(c)
    return cases
