# -*- coding: utf-8 -*-
"""临时诊断：验证 512 图黑子检测质量。"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, r"f:\project_2026\recognition")
sys.path.insert(0, r"f:\project_2026\solar_dataset")

import config_dataset as C
import sunspot_detect
import sunspot_group
import coordinate
import importlib
m = importlib.import_module("04_spot_truth")


class Cfg:
    MIN_SPOT_AREA_PX = C.MIN_SPOT_AREA_PX
    GROUP_GAP_PX = C.GROUP_GAP_PX
    MIN_GROUP_AREA_PX = C.MIN_GROUP_AREA_PX
    BACKGROUND_METHOD = C.BACKGROUND_METHOD
    UMBRA_DELTA = C.UMBRA_DELTA
    PENUMBRA_DELTA = C.PENUMBRA_DELTA


def main():
    cfg = Cfg()
    base = r"F:\project_2026\solar_dataset\processed\04_lowres_images"
    meta = pd.read_csv(rf"{base}\metadata.csv").set_index("stem").to_dict("index")
    print(f"阈值: MIN_SPOT={cfg.MIN_SPOT_AREA_PX} GROUP_GAP={cfg.GROUP_GAP_PX} "
          f"MIN_GROUP={cfg.MIN_GROUP_AREA_PX}")

    stems = list(meta.keys())[:15]
    n_hit = 0
    for stem in stems:
        split = meta[stem]["split"]
        df = np.load(rf"{base}\{split}\{stem}.npy").astype(np.float32)
        hdr = m._build_geom_header(meta[stem], meta[stem]["T_REC"])
        seg = sunspot_detect.detect(hdr, df, cfg)
        dom = m.dominant_group_properties(hdr, df, seg, cfg)
        af = dom.get("area_spot_frac", 0.0)
        hit = dom.get("has_spot", False)
        n_hit += int(hit)
        print(f"{stem[:38]}  ha={hit}  area_frac={af:.6f}  "
              f"lat={dom.get('lat', float('nan')):.1f}  lon={dom.get('lon', float('nan')):.1f}")
    print(f"\n检出: {n_hit}/{len(stems)}")


if __name__ == "__main__":
    main()
