"""2-column visualization: GT (new pixel-level mapping) | generated (ema.pt baseline).
Samples are taken from the npz list in the prompt (input) dir -- exactly matching
the inference run, so no resampling mismatch.

Usage:
  python scripts/plot_v2_lightcurve_compare.py \
      --prompt-path f:/project_2026/lightcurve30_v2_input \
      --gen-dir f:/project_2026/lightcurve30_v2_output_clean \
      --out f:/project_2026/sunspot-with-sora/vae_recon_probe/comparison_v2_lightcurve30.png

Columns (per row: 2 samples -> GT | Gen | GT | Gen):
  GT        : last frame of the dataset_report_v2 validation window (480px -> SIZE)
  Generated : last decoded frame (frame_0014.png) of the given gen dir
PSNR computed at SIZE x SIZE. Each GT subplot is titled with its observation
time; each generated subplot is titled with the per-sample PSNR value.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[1]
VAL_FIG_V2 = ROOT / "dataset_report_v2" / "validation" / "figure" / "360p" / "L16-S8"
SIZE = 240  # match inference image_size


def psnr(a, b):
    mse = float(np.mean((a - b) ** 2))
    if mse == 0:
        return float("inf")
    return 20 * np.log10(1.0 / np.sqrt(mse))


def format_time(seq_name):
    """Convert 'YYYYMMDD_HHMMSS' to 'YYYY-MM-DD HH:MM:SS'."""
    if len(seq_name) != 15 or seq_name[8] != "_":
        return seq_name
    date, tm = seq_name.split("_")
    return f"{date[:4]}-{date[4:6]}-{date[6:8]} {tm[:2]}:{tm[2:4]}:{tm[4:]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-path", type=str, required=True,
                    help="dir of .npz inputs used for inference (defines sample set)")
    ap.add_argument("--gen-dir", type=str, required=True,
                    help="inference output dir with sample<ts>_0 folders")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--psnr", action="store_true",
                    help="draw per-sample PSNR label (default off)")
    args = ap.parse_args()

    prompt_path = Path(args.prompt_path)
    gen_dir = Path(args.gen_dir)
    samples = sorted(p.name.rsplit(".", 1)[0] for p in prompt_path.glob("*.npz"))
    n = len(samples)

    nrows = (n + 1) // 2
    fig, axes = plt.subplots(nrows, 4, figsize=(12.5, 2.9 * nrows))
    ps = []
    missing = []
    for i, seq_name in enumerate(samples):
        seq_dir = VAL_FIG_V2 / seq_name
        if not seq_dir.exists():
            missing.append(f"{seq_name}(no-gt)")
            continue
        frames = sorted(seq_dir.glob("*.png"))
        gt_path = frames[-1]
        gen_dir_s = gen_dir / f"sample{seq_name}_0"
        gen_frames = sorted(gen_dir_s.glob("frame_*.png"))
        if not gen_frames:
            missing.append(seq_name)
            continue
        gen_path = gen_frames[-1]

        gt_img = Image.open(gt_path).convert("L").resize((SIZE, SIZE), Image.LANCZOS)
        gt_np = np.asarray(gt_img).astype(np.float32) / 255.0
        gen_img = Image.open(gen_path).convert("L").resize((SIZE, SIZE), Image.LANCZOS)
        gen_np = np.asarray(gen_img).astype(np.float32) / 255.0

        p = psnr(gt_np, gen_np)
        ps.append(p)

        r, c = divmod(i, 2)
        col = c * 2
        ax_gt = axes[r, col]
        ax_gen = axes[r, col + 1]
        ax_gt.imshow(gt_np, cmap="gray")
        ax_gen.imshow(gen_np, cmap="gray")
        ax_gt.set_title(format_time(seq_name), fontsize=7)
        ax_gen.set_title(f"PSNR={p:.2f} dB", fontsize=7)
        ax_gt.axis("off")
        ax_gen.axis("off")

    if missing:
        print(f"WARNING missing: {missing}")
    fig.suptitle("原始数据与生成数据对比", fontsize=15)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    out_path = Path(args.out)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    if ps:
        print(f"mean PSNR = {np.mean(ps):.2f} dB (n={len(ps)})")
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
