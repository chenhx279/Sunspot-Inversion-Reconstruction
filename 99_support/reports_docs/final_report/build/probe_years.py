import numpy as np, glob, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
LC = r"e:\project_2026\solar_dataset\processed"
dates = ["20141023","20150825","20160414","20180211","20190414","20201228"]
fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.0))
for ax, d in zip(axes.ravel(), dates):
    cp = glob.glob(os.path.join(LC,"04_lowres_images","**",f"*{d}*continuum.npy"), recursive=True)[0]
    dp = glob.glob(os.path.join(LC,"05_delta_intensity","**",f"*{d}*_dI.npy"), recursive=True)[0]
    I = np.load(cp); D = np.load(dp)
    disc = np.isfinite(I)
    frac = np.nansum((D < -0.15) & disc) / disc.sum()
    c = slice(48,464)
    ax.imshow(I[c,c], cmap="gray", vmin=0.85, vmax=1.05, origin="lower")
    ax.imshow(np.where(D[c,c] < -0.15, 1.0, np.nan), cmap="autumn", alpha=0.9,
              origin="lower", interpolation="nearest")
    ax.set_title(f"{d}  A={frac*100:.2f}%", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
fig.savefig(r"e:\project_2026\final_report\build\_preview_samples.png", dpi=110)
print("saved")
