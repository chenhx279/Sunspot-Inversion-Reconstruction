# Compare（工程包说明）

原位置：`E:\project_2026\Compare`

## 项目做什么

把 `SunspotsReconstruct` 的 15 窗 U-Net 图集作为左侧四列，在右侧补一列 Sora（STDiT3-XL/2 视频扩散 + Fourier 条件）对同一批窗口的重建，形成五列对比图；同时输出逐窗黑子像素统计。

## 本目录保留了什么

- `compare_common.py`：路径、窗口列表、图版几何；
- `step1_make_inputs.py`：构造 Sora 输入；
- `step2_run_sora.py`：调用 Sora 推理；
- `step3_add_column.py`：在原图副本上加第 5 列；
- `run_compare.py`：顺序执行；
- 原文 `README_FULL.md`。

**没有复制**：`work/`（输入/预测 npz）和 `out/`（对比图与 CSV）。结果可通过重跑生成。

## 依赖和数据

- `../SunspotsReconstruct/out/figures15_rising_s2/`：本包保留了这套图集与 summary，作为左侧参考。
- `E:\project_2026\sunspot_Sora\transfer_unpacked\`：Sora 推理运行时（`local_inference.py`）。**当前原工作区中没有这套代码**，所以本包无法直接重跑完整 Compare。
- `sunspot-with-sora_RAW` 工程和 `ema.pt` 权重也不足以替代该运行时树；`Compare/README_FULL.md` 明确指定了 `transfer_unpacked`。
- 数据总览见 [`../../../01_dataset_guide/README.md`](../../../01_dataset_guide/README.md)。

## 怎么跑

```powershell
python run_compare.py
python step2_run_sora.py --num-steps 50 --seed-avg 4
```

需要先准备 Sora 运行时树、模型权重和 GPU 环境。

## 注意

- Sora 的 4× 因果 VAE 只解码 13/16 帧；代表帧在 13 之后时会取最近帧并标记，不能当作精确帧对齐。
- 本机环境与服务器环境可能有数值差异；原 README 已说明本机结果只适合同机相对比较。
