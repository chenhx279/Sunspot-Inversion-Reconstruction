# -*- coding: utf-8 -*-
"""Delete window files left behind by a previous step1 run.

``step1`` names its output after the window's start timestamp, so a change to the
grid, the BJD conversion or the selection produces a *new* set of names and leaves
the old ones in place.  A mixed directory would make ``sr_window.list_windows``
return more than the ten windows the figure claims.  This clears them first.
"""
from __future__ import annotations

import glob
import os
import sys

import k17_common as K

KEEP = ("kepler17_preset.json", "bjd_index.json", "step1_report.json",
        "cleaned_curve.json")


def main() -> int:
    removed = []
    for pat in (os.path.join(K.BRIGHT_DIR, "*.npz"),
                os.path.join(K.WIN_DIR, "*.npz"),
                os.path.join(K.WIN_DIR, "*.json")):
        for p in glob.glob(pat):
            if os.path.basename(p) in KEEP:
                continue
            os.remove(p)
            removed.append(p)
    for d in (os.path.join(K.WORK, "cases", "windows"),):
        if os.path.isdir(d):
            import shutil
            shutil.rmtree(d)
            removed.append(d)
    print(f"removed {len(removed)} stale file(s)")
    for p in removed[:40]:
        print("  ", p)
    if len(removed) > 40:
        print(f"   ... {len(removed) - 40} more")
    return 0


if __name__ == "__main__":
    sys.exit(main())
