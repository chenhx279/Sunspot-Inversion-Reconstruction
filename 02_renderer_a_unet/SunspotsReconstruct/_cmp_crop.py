from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
OUT = HERE / "out"

ref = OUT / "figures30" / "fig2_lightcurve_to_image.png"
img = Image.open(ref)
print("ref fig2", img.size)
w, h = img.size
# rows 0..2 (header + two rows)
img.crop((0, 0, w, int(h * 3.0 / 30.0))).save(OUT / "_cmp_ref_top.png")
img.crop((0, int(h * 8.0 / 30.0), w, int(h * 11.0 / 30.0))).save(
    OUT / "_cmp_ref_mid.png")

fig30 = PROJECT / "sunspot-with-sora_RAW" / "outputs" / "figures30"
my = Image.open(fig30 / "fig2_lightcurve_to_image.png")
print("my fig2", my.size)
mw, mh = my.size
my.crop((0, 0, mw, int(mh * 3.0 / 30.0))).save(fig30 / "_cmp_mine_top.png")
