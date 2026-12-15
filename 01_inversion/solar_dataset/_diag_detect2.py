# -*- coding: utf-8 -*-
"""临时诊断2：细查 20140101 的群属性计算。"""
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
    m._patch_detect()          # 同步模块级阈值（512 尺度）
    cfg = Cfg()
    base = r"F:\project_2026\solar_dataset\processed\04_lowres_images"
    meta = pd.read_csv(rf"{base}\metadata.csv").set_index("stem").to_dict("index")
    stem = "hmi.Ic_noLimbDark_720s.20140101_000000_TAI.1.continuum"
    row = meta[stem]
    df = np.load(rf"{base}\{row['split']}\{stem}.npy").astype(np.float32)
    hdr = m._build_geom_header(row, row["T_REC"])

    seg = sunspot_detect.detect(hdr, df, cfg)
    print("detect: spot=%d umbra=%d pen=%d comp=%d"
          % (seg["spot"].sum(), seg["umbra"].sum(), seg["penumbra"].sum(),
             seg["n_spot_components"]))

    gl, n = sunspot_group.cluster_groups(seg["spot"], hdr, cfg)
    print("cluster_groups -> n_groups =", n)

    recs = sunspot_group.compute_group_properties(
        hdr, df, seg["spot"], seg["umbra"], seg["penumbra"], gl, n, cfg)
    print("compute_group_properties -> %d 群" % len(recs))
    for r in recs:
        print("  gid=%d n_umbra=%d n_pen=%d n_spot=%d area_spot_frac=%.8f lon=%.2f lat=%.2f"
              % (r["group_id"], r["n_umbra"], r["n_penumbra"], r["n_spot"],
                 r["area_spot_frac"], r["lon"], r["lat"]))

    dom = m.dominant_group_properties(hdr, df, seg, cfg)
    print("dominant ->", {k: dom.get(k) for k in
                          ["has_spot", "n_groups", "area_spot_frac", "lon", "lat"]})


if __name__ == "__main__":
    main()
