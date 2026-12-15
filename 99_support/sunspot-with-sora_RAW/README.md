# sunspot-with-sora_RAW（工程包说明）

原位置：`E:\project_2026\sunspot-with-sora_RAW`

## 项目做什么

把 Open-Sora 1.2 的文本到视频模型改造成“太阳光变曲线 → 连续谱图像”的重建模型：在条件中加入 Fourier 编码器，用 16 帧光变曲线预测 16 帧太阳图像。项目版本沿用原始公开仓库的 Apache-2.0 许可。

## 本目录保留了什么

- `origin_opensora/`：改造后的 Open-Sora 源码；
- `Data-process/`：亮度曲线与图像预处理；
- `Fine_tune/`：训练配置、数据构造、评测与推理脚本；
- `scripts/`：训练/评测 shell 脚本；
- `tests/`：单元测试；
- `assets/`：README 引用的效果图；
- `README_FULL.md`（原始英文说明）、`LICENSE`、`requirements*.txt`。

没有复制：`.git`、`outputs/`（本地推理结果）、`ema.pt`（约 4.6 GB 的模型权重）。

## 数据与权重

- 训练/评测数据期望：`E:\project_2026\sunspot_Sora\sunspot-with-sora-reproduce\dataset_report_v2`。**当前工作区缺失**，详见 [`../../../01_dataset_guide/README.md`](../../../01_dataset_guide/README.md) 第 4 节。
- 权重：`E:\project_2026\sunspot-with-sora_RAW\ema.pt`（约 4.6 GB）。
- VAE：`E:\project_2026\saved-model\OpenSora-VAE-v1.3\model.safetensors`（约 494 MB）。
- 这两份权重没有放进本包，需单独保存或使用 Git LFS。

## 怎么跑

优先看原始 [README_FULL.md](README_FULL.md) 和 `Fine_tune/inference/`。本机推理入口是：

```powershell
python Fine_tune\inference\local_preview.py
```

训练脚本位于 `Fine_tune/configs/train/fine_tune_stage{1,2,3}.py`，需要先按 `requirements.txt` 建好 Open-Sora 环境。

## 注意

- 原 README 记录的是 Linux/A100 训练环境，本机能否复现取决于 CUDA、torch 与 open-sora 依赖。
- `Compare` 项目引用的 `sunspot_Sora\transfer_unpacked\local_inference.py` 不是本目录；该运行时树当前也缺失。
- 代码与文档可能仍写旧路径 `F:\project_2026`，请改为本机路径或通过环境变量/参数指定。
