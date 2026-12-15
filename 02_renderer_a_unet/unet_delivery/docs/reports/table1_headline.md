**Table 1 — Reconstruction quality per stage (validation split, 84 windows, cfg = 1.0)**

| Run | PSNR (dB) ↑ | SSIM ↑ | MAE ↓ | Spot IoU ↑ | Spot area err ↓ | vs mean-img (dB) |
|---|---|---|---|---|---|---|
| Stage 1 (frozen backbone, 2k) | 9.99 | -0.0051 | 0.5267 | 0.000 | 1.00 | -11.21 |
| Stage 2 (full fine-tune, 2k) | 19.35 | 0.2900 | 0.1654 | 0.000 | 15.05 | -1.85 |
| Stage 2 (full fine-tune, 6k) | 20.18 | 0.2891 | 0.1592 | 0.000 | 24.65 | -1.01 |
| Stage 2 (full fine-tune, 10k) | 20.16 | 0.2826 | 0.1587 | 0.000 | 25.68 | -1.04 |
| Stage 2 (full fine-tune, 15k) | 20.15 | 0.2790 | 0.1595 | 0.000 | 24.58 | -1.05 |
| Stage 3 (low LR, cosine, 500) | 20.13 | 0.2777 | 0.1600 | 0.000 | 21.61 | -1.06 |
| Stage 3 (low LR, cosine, 2k) | 20.12 | 0.2773 | 0.1603 | 0.000 | 21.41 | -1.08 |
| Stage 3 continuation (3k) | 20.14 | 0.2778 | 0.1596 | 0.000 | 22.83 | -1.06 |
| Stage 3 continuation (4k) | 20.12 | 0.2768 | 0.1601 | 0.000 | 22.02 | -1.07 |
| *mean image (trivial)* | 21.20 | 0.3060 | 0.1412 | 0.000 | n/a | — |
| *temporal mean (trivial)* | 30.39 | 0.7314 | 0.0322 | 0.000 | n/a | — |
