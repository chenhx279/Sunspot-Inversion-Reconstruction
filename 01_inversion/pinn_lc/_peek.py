# -*- coding: utf-8 -*-
"""快速查看预测质量（冒烟用）"""
import json, sys, os
import numpy as np
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

tag = sys.argv[1] if len(sys.argv) > 1 else "phi"
d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "out", f"pred_{tag}.json"), encoding="utf-8"))
print(f"窗口数 {len(d)}")
for r in d[:6]:
    o = np.array(r["dF_obs"]); h = np.array([v if v is not None else np.nan
                                             for v in r["dF_hat"]])
    at = np.array([v if v is not None else np.nan for v in r["a_total_true"]])
    ap = np.array(r["ap_pred"][0]) + np.array(r["au_pred"][0])
    lat = np.array(r["lat_pred"][0])
    resid = h - o
    rms_o = np.sqrt(np.mean(o ** 2))
    rms_r = np.sqrt(np.mean(resid ** 2))
    print(f"{r['sample_id']}  obs_rms={rms_o:.2e}  fit_rms={rms_r:.2e}  "
          f"ratio={rms_r/max(rms_o,1e-30):.3f}")
    print(f"    pred_area_med={np.median(ap):.2e}  true_area_med={np.median(at):.2e}  "
          f"lat_med={np.median(lat):+.1f}")
