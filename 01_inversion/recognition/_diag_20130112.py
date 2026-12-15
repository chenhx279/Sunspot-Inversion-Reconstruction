"""单帧诊断 / 报表：相对光度 ΔI/I0 分布 + 黑子群识别叠加图。

输出（data_validation/）：
  diag_20130112.png     —— ΔI/I0 直方图、暗像素径向分布、群参数表
  overlay_20130112.png  —— 全盘 ΔI/I0 图 + 黑子群轮廓 / 质心 / 倾角

用 sunpy 环境运行：python _diag_20130112.py [可选: 其他 FITS 路径]
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

if __package__ in (None, ""):
    import config
    import load_data
    import sunspot_detect
    import sunspot_group
    import visualize
else:
    from . import config, load_data, sunspot_detect, sunspot_group, visualize

DEFAULT_FITS = os.path.join(
    config.FITS_ROOT, "01_data",
    "hmi.Ic_noLimbDark_720s.20130112_000000_TAI.1.continuum.fits")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_FITS
    out = config.OUTPUT_DIR
    os.makedirs(out, exist_ok=True)

    cfg = config.default_config()
    loaded = load_data.load_with_mask(path)
    header, data = loaded["header"], loaded["data"]
    seg = sunspot_detect.detect(header, data, cfg)
    records, group_labels, n_groups = sunspot_group.analyze(
        header, data, seg, cfg)

    rel = seg["rel"]
    on_disk = seg["on_disk"]
    vals = rel[on_disk]
    vals = vals[np.isfinite(vals)]
    print("I0=%.4f DN/s  thresholds(ΔI/I0)=%s  method=%s" %
          (seg["i0"], seg["thresholds"], seg["background_method"]))
    print("comps=%d  groups=%d" % (seg["n_spot_components"], n_groups))

    # ---- 报表图 ----
    fig, axs = plt.subplots(2, 2, figsize=(14, 11))
    thr = seg["thresholds"]

    axs[0, 0].hist(vals, bins=120, range=(-0.8, 0.3), color="royalblue")
    axs[0, 0].axvline(thr[0], color="r", ls="--",
                      label=r"本影 ΔI/I$_0$ < %.2f" % thr[0])
    axs[0, 0].axvline(thr[1], color="orange", ls="--",
                      label=r"半影 ΔI/I$_0$ < %.2f" % thr[1])
    axs[0, 0].set_yscale("log")
    axs[0, 0].set_xlabel(r"$\Delta I/I_0$")
    axs[0, 0].set_ylabel("像素数")
    axs[0, 0].set_title(r"日面内相对光度分布（I$_0$ = 中位数 = %.4f DN/s）"
                        % seg["i0"])
    axs[0, 0].legend()

    axs[0, 1].hist(np.sqrt(seg["rho"][seg["spot"] & on_disk]), bins=50,
                   color="firebrick")
    axs[0, 1].set_xlabel(r"归一化日心距 $\rho$")
    axs[0, 1].set_ylabel("黑子像素数")
    axs[0, 1].set_title("黑子像素的日心距分布（共 %d 像素）"
                        % int(seg["spot"].sum()))

    step = max(1, int(np.ceil(data.shape[0] / 1200.0)))
    axs[1, 0].imshow(np.nan_to_num(rel[::step, ::step], nan=visualize.REL_VMIN),
                     cmap="gray", origin="lower", vmin=visualize.REL_VMIN,
                     vmax=visualize.REL_VMAX)
    colors = [plt.cm.tab10(i % 10) for i in range(max(n_groups, 1))]
    rgba = visualize.group_boundary_overlay(group_labels, step, colors)
    if rgba is not None:
        axs[1, 0].imshow(rgba, origin="lower")
    axs[1, 0].set_title("黑子群轮廓（%d 群 / %d 暗斑）"
                        % (n_groups, seg["n_spot_components"]))
    axs[1, 0].axis("off")

    axs[1, 1].axis("off")
    lines = [r"阈值口径: %s" % seg["background_method"],
             r"ΔI/I$_0$: umbra<%.2f, penumbra<%.2f" % thr,
             r"I$_0$ = %.4f DN/s" % seg["i0"], ""]
    for rec in sorted(records, key=lambda r: -r["area_spot_msh"])[:8]:
        tilt = rec["tilt_deg"]
        tilt_txt = "NULL" if not np.isfinite(tilt) else "%.0f°" % tilt
        lines.append(
            "G%d: 暗斑%d个  lon=%+.1f° lat=%+.1f° (HGS)\n"
            "     ΔI/I0 min=%+.3f  spot=%.2f MSH  tilt=%s"
            % (rec["group_id"], rec["n_components"], rec["lon"], rec["lat"],
               rec["rel_min"], rec["area_spot_msh"], tilt_txt))
    axs[1, 1].text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=8)

    fig.tight_layout()
    diag_path = os.path.join(out, "diag_20130112.png")
    fig.savefig(diag_path, dpi=120)
    plt.close(fig)
    print("saved", diag_path)

    overlay_path = visualize.overlay_groups(
        data, records, group_labels, "overlay_20130112.png",
        title="太阳黑子群识别 %s" % os.path.basename(path)[:40],
        display=rel, i0=seg["i0"], thresholds=seg["thresholds"])
    print("saved", overlay_path)


if __name__ == "__main__":
    main()
