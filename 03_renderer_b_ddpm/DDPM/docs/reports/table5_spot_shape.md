**Table 5 — Sunspot *shape* accuracy (84 windows, cfg = 1.0). Disc radius 112.0 px, so distances are read relative to that. Detect rate is the fraction of spot frames where the prediction produced a spot at all; the three distance columns are conditional on detection, so they must be read together with it.**

| Run | Detect rate ↑ | Spot IoU ↑ | Centroid err ↓ (px) | Hausdorff ↓ (px) | ASD ↓ (px) |
|---|---|---|---|---|---|
| Stage 1 (frozen backbone, 2k) | 0.0% | 0.000 | n/a | n/a | n/a |
| Stage 2 (full fine-tune, 2k) | 62.3% | 0.000 | 64.0 | 133.2 | 70.5 |
| Stage 2 (full fine-tune, 6k) | 49.1% | 0.000 | 52.6 | 134.3 | 66.8 |
| Stage 2 (full fine-tune, 10k) | 48.1% | 0.000 | 52.5 | 134.6 | 67.3 |
| Stage 2 (full fine-tune, 15k) | 48.0% | 0.000 | 54.4 | 135.7 | 67.1 |
| Stage 3 (low LR, cosine, 500) | 46.8% | 0.000 | 52.7 | 134.5 | 65.8 |
| Stage 3 (low LR, cosine, 2k) | 47.0% | 0.000 | 53.4 | 133.7 | 65.9 |
| Stage 3 continuation (3k) | 47.5% | 0.000 | 54.3 | 134.3 | 66.4 |
| Stage 3 continuation (4k) | 47.4% | 0.000 | 52.4 | 133.7 | 65.7 |
| *mean image (trivial)* | 17.2% | 0.000 | 44.8 | 130.4 | 66.0 |
| *temporal mean (trivial)* | 36.1% | 0.000 | 50.8 | 126.8 | 67.1 |
