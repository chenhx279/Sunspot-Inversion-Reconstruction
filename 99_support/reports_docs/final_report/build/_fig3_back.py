# -*- coding: utf-8 -*-
"""Move Fig. 3 back into 成果简述 (after the renderer item) and tighten the text."""
import io

P = r"E:\project_2026\final_report\结题填报材料.md"
lines = io.open(P, encoding="utf-8").read().split("\n")

FIG3_PREFIX = "!FIG figs/fig09_render_grid.png"
fig_idx = [i for i, l in enumerate(lines) if l.startswith(FIG3_PREFIX)]
if len(fig_idx) != 1:
    raise SystemExit("fig3 count %d" % len(fig_idx))
fig_line = lines[fig_idx[0]]

# remove from section 四
i = fig_idx[0]
out = lines[:i] + lines[i + 1:]
if i < len(out) and not out[i].strip() and i > 0 and not out[i - 1].strip():
    out = out[:i] + out[i + 1:]

# insert right after the renderer item of 三（一）
k = [j for j, l in enumerate(out) if l.startswith("③ **两个渲染器：监督 U-Net 与像素空间 DDPM。**")]
if len(k) != 1:
    raise SystemExit("renderer item not found")
j = k[0]
out = out[:j + 1] + ["", fig_line] + out[j + 1:]

s = "\n".join(out)
s = s.replace("失败模式互补（图 3，见第四节）。", "失败模式互补（图 3）。")
io.open(P, "w", encoding="utf-8", newline="\n").write(s)
print("fig3 moved back into 三（一）③")
