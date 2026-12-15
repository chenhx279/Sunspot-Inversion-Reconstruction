# DDPM（工程包说明）

原位置：`E:\project_2026\DDPM`

## 项目做什么

`unet_delivery` 的独立副本，用来逐步修那个 0.84 M 黑子渲染 U-Net，并加入像素空间 DDPM 做对照：

1. 黑子掩膜面积增广；
2. 逐帧光变 + FiLM 条件；
3. 深度损失；
4. 像素空间 DDPM（v-pred / cosine / T=1000 / DDIM 50 步）。

## 本目录保留了什么

- `evaluation/`：训练、数据、指标、DDPM、评测与出图代码；
- `evaluation/out/*.pt`：7 个变体的权重（baseline、v2 系列、ddpm）；
- `evaluation/figures/`、`evaluation/results/`：结果图与 JSON；
- `docs/`、`origin_opensora/`、`spot_params/`；
- `README_FULL.md`（完整实验记录）、`RESULTS.md`。

**没有复制**：`evaluation/out/cache/`（约 475 MB）和 `evaluation/out/last_epoch/`（约 21.5 MB）。缓存可通过首次运行自动重建。

## 数据

- 需要 `dataset_report_v2`；如果原始 360p 数据缺失，代码可读：
  `E:\project_2026\DDPM\evaluation\out\cache\`（training 186 / validation 84）。
- 缓存不在工程包内，路径见 [`../../../01_dataset_guide/README.md`](../../../01_dataset_guide/README.md) 第 4 节。
- 权重已经在 `evaluation/out/`，无需重新训练即可对支持的数据格式做推理。

## 怎么跑

```powershell
python evaluation\eval_variants.py --help
python evaluation\run_all.py --epochs 30 --ddpm-epochs 32
python evaluation\viz_compare.py
python evaluation\make_results.py
```

`run_all.py` 是五段全流程；`viz_compare.py` 不要在训练中途运行，否则会读到正在重写的 checkpoint。

## 注意

- 主指标是 rim-free 的 `iou_best` 与 `contrast_matched`，不要引用含临边环的上游 `iou`/`contrast`。
- 数据集根优先由 `SUNSPOT_DATA_ROOT` 指定；`data_v2` 缓存较大，删掉后会重建。
- 本包保留了 `unet_delivery` 的原始基线权重；`DDPM` 的结果只适用于它自己的训练/评测口径。
