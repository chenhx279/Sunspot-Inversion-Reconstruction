# trainingDiffusion（工程包说明）

原位置：`E:\project_2026\trainingDiffusion`

## 项目做什么

用条件扩散模型从光变曲线生成 512×512 太阳光球图像。条件侧用 Fourier Encoder，去噪器是条件 U-Net；训练分为 Stage 1 预训练、Stage 2 优化、Stage 3 降噪精调，并可选地加入黑子-光度一致性物理损失。

## 本目录保留了什么

- `train.py`：三阶段训练主入口；
- `model.py`、`fourier_encoder.py`：条件 U-Net 与 Fourier 编码器；
- `dataset.py`：读取 `dataset_index.jsonl` + 512 图；
- `inference.py`：DDIM 采样；
- `physics.py`：PINN 风格的软物理约束；
- `config_default.json`、`config_small_gpu.json`、`config_rtx5090.json`；
- `run_train.ps1`、`README_FULL.md`、`training_design_report.md`。

没有复制模型 checkpoint；原 `checkpoints/` 目录为空。

## 数据

- `E:\project_2026\solar_lightcurve_dataset_2\05_preprocessed_image\`（3,195 帧 512 图 + mask）
- `E:\project_2026\solar_lightcurve_dataset_2\06_dataset_index\dataset_index.jsonl`（3,040 个 32 帧窗口）
- 当前划分：train 2,718 / validate 322。
- 数据不在包内，见 [`../../../01_dataset_guide/README.md`](../../../01_dataset_guide/README.md) 第 2 节。

## 怎么跑

```powershell
python train.py --config config_default.json
python train.py --config config_small_gpu.json
python inference.py --checkpoint checkpoints\stage3_best.pt --dataset_root E:\project_2026\solar_lightcurve_dataset_2 --num_samples 16 --ddim_steps 50
```

运行前先把配置中的 `dataset_root` / `output_dir` 从旧的 `f:/project_2026/...` 改为本机路径。

## 注意

- 原始 README 提到 `config_a100.json`，但当前目录实际只有 `config_default.json`、`config_small_gpu.json`、`config_rtx5090.json`；不要照抄不存在的配置文件。
- 原始 README 也提到 `checkpoints_old_dataset1/`、`generated/`，这些在当前工作区未出现。
- 代码默认 `dataset_root` 仍是旧的 `f:\project_2026\...`，必须显式覆盖。
- 目前没有附带训练好的 checkpoint，不能直接生成图。
