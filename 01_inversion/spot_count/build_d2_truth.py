"""
为 solar_lightcurve_dataset_2 的每一帧计算**黑子真值**（调用 recognition 项目）。

背景
----
d1 的真值表 `solar_dataset/processed/08_lightcurve/lightcurve.csv` 只保留
**主导群**（`dom_lon` / `dom_lat` / `dom_area_*`），多群信息在落表时丢失，
这对多黑子示踪任务是不够的。本脚本对 d2 直接产出**逐群**真值。

口径
----
· 经度：**Stonyhurst（HGS）**，相对观测时刻中央子午线、向西为正，即 CMD。
  这来自 `recognition/coordinate.py::pix_to_helio`（不加 L0，非 Carrington）。
  与 `sora_bridge/format.py` 的 `lon_cmd = wrap180(Λ − L0)` 一致。
· 面积：`area_spot_msh` 是**去投影真实面积** Σ(px_area/μ)，单位 MSH，
  与日面位置、图像分辨率无关（`recognition/coordinate.py::pixels_to_msh`）。
· 分辨率：直接在 **4096 原生 FITS** 上跑，不降采样——`MIN_GROUP_AREA_MSH=20`
  在 512 图上只剩 ~1.5 px 半径，小群会被抹掉。

输出（spot_count/d2_truth/）
----
· `groups_{seg}.csv` 每行一个**黑子群**
· `frames_{seg}.csv` 每行一个**帧**（含 n_groups 与总面积）
两个文件都以 segment 分片，支持断点续跑（已完成的 segment 直接跳过）。

用法
----
    python spot_count/build_d2_truth.py                 # 全部 5 段
    python spot_count/build_d2_truth.py --seg 03_data   # 只跑一段
    python spot_count/build_d2_truth.py --workers 4
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "solar_lightcurve_dataset_2" / "01_raw_fits"
OUT = ROOT / "spot_count" / "d2_truth"

GROUP_COLS = [
    "t_rec", "date", "segment", "frame_idx", "n_groups", "group_id",
    "lon_cmd", "lat", "mu",
    "area_spot_msh", "area_umbra_msh", "area_penumbra_msh",
    "n_components", "tilt_deg", "rel_min", "rel_mean", "x_pix", "y_pix",
]
FRAME_COLS = [
    "t_rec", "date", "segment", "frame_idx", "n_groups",
    "area_spot_msh_total", "area_umbra_msh_total", "area_penumbra_msh_total",
    "n_disk", "i0", "b0", "l0", "p_angle", "rsun_obs", "cdelt1", "crpix1", "crpix2",
]


def _t_rec_to_date(t_rec: str) -> str:
    """'2019.01.01_00:00:00.000_TAI' -> '2019-01-01'。"""
    return t_rec.replace(".", "-", 2)[:10]


def process_frame(path: str) -> tuple[list[dict], dict]:
    """单帧：读 FITS -> 分割 -> 成团 -> 返回 (逐群记录, 帧级记录)。"""
    from recognition import config, coordinate, load_data, sunspot_detect, sunspot_group

    d = load_data.load_with_mask(path)
    header, data = d["header"], d["data"]
    seg = sunspot_detect.detect(header, data, config)
    records, _labels, n_groups = sunspot_group.analyze(header, data, seg, config)

    t_rec = str(header.get("T_REC", ""))
    date = _t_rec_to_date(t_rec)
    seg_name = Path(path).parent.name

    b0, l0, p_ang = coordinate._obs_angles(header)
    disk = data[d["mask"]]
    on_disk = bool(np.isfinite(disk).any())

    frame = dict(
        t_rec=t_rec, date=date, segment=seg_name, frame_idx=-1, n_groups=int(n_groups),
        area_spot_msh_total=float(sum(r["area_spot_msh"] for r in records)),
        area_umbra_msh_total=float(sum(r["area_umbra_msh"] for r in records)),
        area_penumbra_msh_total=float(sum(r["area_penumbra_msh"] for r in records)),
        n_disk=int(d["mask"].sum()),
        i0=float(np.nanmedian(disk)) if on_disk else np.nan,
        b0=b0, l0=l0, p_angle=p_ang,
        rsun_obs=float(header.get("RSUN_OBS", np.nan)),
        cdelt1=float(header.get("CDELT1", np.nan)),
        crpix1=float(header.get("CRPIX1", np.nan)),
        crpix2=float(header.get("CRPIX2", np.nan)),
    )

    groups = []
    for r in records:
        lon = float(r["lon"])
        lat = float(r["lat"])
        groups.append(dict(
            t_rec=t_rec, date=date, segment=seg_name, frame_idx=-1,
            n_groups=int(n_groups), group_id=int(r["group_id"]),
            lon_cmd=lon, lat=lat,
            mu=float(np.cos(np.radians(lat)) * np.cos(np.radians(lon))),
            area_spot_msh=float(r["area_spot_msh"]),
            area_umbra_msh=float(r["area_umbra_msh"]),
            area_penumbra_msh=float(r["area_penumbra_msh"]),
            n_components=int(r.get("n_components", 1)),
            tilt_deg=float(r.get("tilt_deg", np.nan)),
            rel_min=float(r.get("rel_min", np.nan)),
            rel_mean=float(r.get("rel_mean", np.nan)),
            x_pix=float(r["x_pix"]), y_pix=float(r["y_pix"]),
        ))
    return groups, frame


def _worker(args):
    idx, path = args
    try:
        g, f = process_frame(path)
        f["frame_idx"] = idx
        for r in g:
            r["frame_idx"] = idx
        return idx, g, f, None
    except Exception as e:                                   # noqa: BLE001
        return idx, [], {"t_rec": "", "segment": Path(path).parent.name,
                         "frame_idx": idx}, f"{type(e).__name__}: {e}"


def run_segment(seg_dir: Path, workers: int, force: bool) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gf = OUT / f"groups_{seg_dir.name}.csv"
    ff = OUT / f"frames_{seg_dir.name}.csv"
    if gf.exists() and ff.exists() and not force:
        print(f"[跳过] {seg_dir.name} 已存在 {gf.name} / {ff.name}")
        return

    files = sorted(seg_dir.glob("*.fits"))
    if not files:
        print(f"[空] {seg_dir.name} 没有 .fits")
        return
    print(f"[开始] {seg_dir.name}  {len(files)} 帧  workers={workers}")

    tasks = list(enumerate([str(p) for p in files]))
    groups_all, frames_all, errors = [], [], []
    t0 = time.time()

    if workers > 1:
        import multiprocessing as mp
        with mp.Pool(workers) as pool:
            it = pool.imap_unordered(_worker, tasks, chunksize=4)
            for k, (idx, g, f, err) in enumerate(it, 1):
                frames_all.append(f)
                groups_all.extend(g)
                if err:
                    errors.append((idx, err))
                if k % 50 == 0 or k == len(tasks):
                    el = time.time() - t0
                    eta = el / k * (len(tasks) - k)
                    print(f"   {k}/{len(tasks)}  {el:6.0f}s  ETA {eta:5.0f}s  "
                          f"err={len(errors)}", flush=True)
    else:
        for k, (idx, path) in enumerate(tasks, 1):
            idx, g, f, err = _worker((idx, path))
            frames_all.append(f)
            groups_all.extend(g)
            if err:
                errors.append((idx, err))
            if k % 50 == 0 or k == len(tasks):
                el = time.time() - t0
                eta = el / k * (len(tasks) - k)
                print(f"   {k}/{len(tasks)}  {el:6.0f}s  ETA {eta:5.0f}s  "
                      f"err={len(errors)}", flush=True)

    # imap_unordered 打乱了顺序：按原始文件序号排序后重映射成连续帧号，
    # 群记录沿用同一张映射表，保证两表 frame_idx 严格对齐。
    frames_all.sort(key=lambda d: d["frame_idx"])
    remap = {old: new for new, old in enumerate(f["frame_idx"] for f in frames_all)}
    for f in frames_all:
        f["frame_idx"] = remap[f["frame_idx"]]
    for r in groups_all:
        r["frame_idx"] = remap[int(r["frame_idx"])]
    groups_all.sort(key=lambda r: (r["frame_idx"], r["group_id"]))

    dfg = pd.DataFrame(groups_all, columns=GROUP_COLS) if groups_all else pd.DataFrame(columns=GROUP_COLS)
    dff = pd.DataFrame(frames_all, columns=FRAME_COLS)
    dfg.to_csv(gf, index=False, encoding="utf-8-sig")
    dff.to_csv(ff, index=False, encoding="utf-8-sig")
    print(f"[完成] {seg_dir.name}: {len(dff)} 帧, {len(dfg)} 群, "
          f"{(time.time()-t0)/60:.1f} min, err={len(errors)}")
    if errors:
        for idx, e in errors[:10]:
            print(f"   ! #{idx}: {e}")
        (OUT / f"errors_{seg_dir.name}.txt").write_text(
            "\n".join(f"{i}\t{e}" for i, e in errors), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", nargs="*", default=None, help="segment 目录名，如 03_data")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="已有输出也重跑")
    a = ap.parse_args()

    if not RAW.exists():
        sys.exit(f"找不到 {RAW}")
    segs = sorted([d for d in RAW.iterdir() if d.is_dir()])
    if a.seg:
        segs = [d for d in segs if d.name in set(a.seg)]
    for d in segs:
        run_segment(d, a.workers, a.force)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
