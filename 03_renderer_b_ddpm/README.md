# 03_renderer_b_ddpm（渲染器 B：像素空间 DDPM）

对应结题报告第 3.4 节“渲染器 B：像素空间 DDPM”、第 4.5 节“渲染器 B：像素空间 DDPM”。

**一句话**：把同一套“参数条件化”任务改成条件采样：在 240×240 像素空间做去噪扩散，条件为三帧掩膜、日面掩膜和逐帧光变；用 v-prediction、cosine 调度、T=1000、DDIM 50 步。

## 目录

| 子目录 | 作用 | 关键产物 |
|---|---|---|
| `SunspotsReconstruct_DDPM/` | DDPM 版端到端链路；把 PINN、DDPM、spot_count 等逐字节副本装进同一个包 | `sr_render.py`、`verify_parity.py`、`out/figures30/` |
| `DDPM/` | 扩散渲染器原始工程与四步改进/消融 | `evaluation/out/ddpm.pt`、`RESULTS.md` |
| `trainingDiffusion/` | 独立的 512×512 条件扩散训练代码（额外实验，不在结题报告主链路内） | `train.py`、`model.py`、`physics.py` |

`SunspotsReconstruct_DDPM` 自带 PINN、spot_count、DDPM 的嵌套副本，所以本目录是三个主项目中自包含程度最高的一个。`DDPM/` 是原始工程，`SunspotsReconstruct_DDPM/DDPM/` 是运行时副本；不要同时修改两处。

## 数据位置

- 需要 `dataset_report_v2`（186 训练 / 84 验证窗，2021-11～2024-12），当前缺失。
- `DDPM/evaluation/out/cache` 原本保存了 report_v2 的派生缓存（training 186 / validation 84，约 475 MB），本包没有复制；如果要从缓存跑 `verify_parity` 或 30 窗复现，需恢复该缓存。
- `trainingDiffusion` 另需 `solar_lightcurve_dataset_2/05_preprocessed_image` 与 `06_dataset_index`，该数据集在 `99_support/`。
- 详见 [`../../01_dataset_guide/README.md`](../../01_dataset_guide/README.md) 第 2、4 节。

## 怎么跑

在渲染器 B 根目录：

```powershell
cd E:\project_2026\GitHub_Upload\02_projects\03_renderer_b_ddpm
python -m SunspotsReconstruct_DDPM --dataset report_v2 --split validation --window 20240816_120000 --n-frames 4
python -m SunspotsReconstruct_DDPM.verify_parity --window 20240816_120000
```

原始 DDPM 工程：

```powershell
python .\DDPM\evaluation\eval_variants.py --help
python .\DDPM\evaluation\run_all.py --epochs 30 --ddpm-epochs 32
```

训练额外扩散模型：

```powershell
python .\trainingDiffusion\train.py --config .\trainingDiffusion\config_small_gpu.json
```

## 结题报告里的结论

- DDPM 学的是条件分布的一个样本，幅度上“敢画”：30/30 窗越过 −0.60，预测黑子像素中位 17.5，最深值中位 −0.770。
- 但条件对齐没有学好：IoU_best = 0.006，contrast_matched = −0.003；暗像素存在但位置不对。
- 与 U-Net 的失败模式互补：U-Net 太浅，DDPM 错位。两者在黑子上都不如“不画”。
- 整合等价性由 `verify_parity.py` 证明：两窗 `max|a-b| = 0`，84 窗指标与 `DDPM/RESULTS.md` 逐位相同。

## 依赖

torch 2.2、numpy、scipy、matplotlib；`trainingDiffusion` 不支持直接生成图，因为本包没有训练好的 checkpoint。原文档的 `F:` 路径需改为 `E:\project_2026`。
