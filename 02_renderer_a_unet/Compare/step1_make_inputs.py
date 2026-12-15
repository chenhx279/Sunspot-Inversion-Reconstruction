# -*- coding: utf-8 -*-
"""Step 1: turn the 15 reference windows into sunspot_Sora prompt files.

What sunspot_Sora expects
-------------------------
A ``.npz`` with a single ``data`` key holding the **16 z-scored disk-mean
brightness values** of one window -- exactly what
``dataset_report_v2/<split>/brightness/L16-S8/<stem>.npz`` already stores.  The
start timestamp is *not* in the file: ``SpotTokenTable.parse_start_timestamp``
reads it from the file stem, which is why the copies keep the original names.

So this step is a validated copy, not a transformation. It re-writes rather than
symlinks because the sora tree must not be pointed at the shared dataset (it
writes next to nothing today, but the copy keeps the two trees independent), and
because it fails loudly if a window is missing instead of silently producing a
14-row figure.

Outputs
-------
``work/inputs/<stem>.npz``   one per window, ``data`` -> float32 (16,)
``work/inputs/index.json``   window, row, start timestamp, representative frame
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

import compare_common as C


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overwrite", action="store_true",
                    help="rewrite the npz files even if they already exist")
    args = ap.parse_args(argv)

    C.ensure_dirs()
    rows = C.reference_rows()
    if len(rows) != 15:
        raise SystemExit(f"{C.REF_JSON} has {len(rows)} rows, expected 15")

    index = []
    missing = []
    for i, r in enumerate(rows):
        stem = r["window"]
        src = C.bright_npz(stem)
        if not os.path.exists(src):
            missing.append((stem, src))
            continue
        with np.load(src) as z:
            if "data" not in z:
                raise SystemExit(f"{src} has no 'data' key (keys: {list(z)})")
            curve = np.asarray(z["data"], dtype=np.float32).reshape(-1)
        if curve.size != C.SORA_NUM_FRAMES:
            raise SystemExit(f"{stem}: {curve.size} values, sora needs "
                             f"{C.SORA_NUM_FRAMES}")
        if not np.isfinite(curve).all():
            raise SystemExit(f"{stem}: non-finite brightness values")

        dst = os.path.join(C.IN_DIR, stem + ".npz")
        if args.overwrite or not os.path.exists(dst):
            np.savez(dst, data=curve)
        index.append(dict(
            row=i, window=stem,
            start_ts=stem,                     # 12h cadence, %Y%m%d_%H%M%S
            source=src, prompt=dst,
            curve_min=float(curve.min()), curve_max=float(curve.max()),
            curve_mean=float(curve.mean()),
            frame_reference=r["frame"],        # frame shown in the U-Net columns
            gt_px=r["gt_px"], unet_pred_px=r["pred_px"],
            iou=r["iou"], iou_best=r["iou_best"],
        ))

    if missing:
        for stem, path in missing:
            print(f"MISSING {stem}\n  {path}", file=sys.stderr)
        raise SystemExit(f"{len(missing)} of {len(rows)} windows are missing")

    with open(os.path.join(C.IN_DIR, "index.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(reference_figure=C.REF_FIG, reference_json=C.REF_JSON,
                       rows=index), fh, indent=2, ensure_ascii=False)

    print(f"{len(index)} prompt npz -> {C.IN_DIR}")
    print(f"{'row':>3} {'window':<18}{'curve range':>22}{'ref frame':>11}")
    for e in index:
        print(f"{e['row']:>3} {e['window']:<18}"
              f"{e['curve_min']:>10.3f} .. {e['curve_max']:<9.3f}"
              f"{e['frame_reference']:>11}")
    print(f"\n-> {os.path.join(C.IN_DIR, 'index.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
