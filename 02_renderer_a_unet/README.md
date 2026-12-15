# 02_renderer_a_unet（渲染器 A：监督 U-Net）

对应结题报告第 3.3 节“渲染器 A：监督 U-Net”、第 4.4 节“渲染器 A：监督 U-Net”。

**一句话**：拿反演段给出的黑子参数，生成掩膜并条件化，训练一个约 0.84 M 参数的 4 级 U-Net，输出 240×240 单帧太阳强度图。

## 目录

| 子目录 | 作用 | 关键产物 |
|---|---|---|
| `SunspotsReconstruct/` | 端到端主链路：光变 → PINN → spot_count → U-Net → 指标 | `sr_paths.py`、`sr_pinn.py`、`sr_unet.py`、`viz_30.py` |
| `unet_delivery/` | U-Net 原始工程、训练/推理/评估与权重 | `evaluation/out/spot_unet.pt` |
| `Compare/` | Sora 与 U-Net 的同 15 窗对比（历史比较） | `compare_common.py`、`step2_run_sora.py` |
| `solar_dataset/pinn_lc/` | 运行时 PINN 依赖副本 | `out/amortized_v3.pt` |
| `spot_count/` | 运行时数目判定依赖副本 | `count.py` |
| `sora_bridge/` | 运行时格式桥接依赖副本 | `export_dataset.py` 等 |

最后三行是为了不修改上游代码、保持 `SunspotsReconstruct/sr_paths.py` 的相对路径能继续工作而保留的**代码依赖副本**；PINN 与 spot_count 的正式项目在 `01_inversion`。

## 数据位置

- 训练/评估数据期望：`E:\project_2026\sunspot_Sora\sunspot-with-sora-reproduce\dataset_report_v2\`（**当前缺失**）。
  - 186 训练 / 84 验证窗，2021-11 ～ 2024-12，16 帧 × 12 h，240×240。
- 报告里 2024 峰期的 30 窗验证集、out 结果见 `SunspotsReconstruct/out/`（本包保留了紧凑图集与 summary）。
- `DDPM/evaluation/out/cache` 可用于 report_v2 的 240px 缓存回退，但该缓存位于 `03_renderer_b_ddpm` 项目且未放进本包。
- 数据位置详见 [`../../01_dataset_guide/README.md`](../../01_dataset_guide/README.md) 第 4 节。

## 怎么跑

在渲染器 A 根目录：

```powershell
cd E:\project_2026\GitHub_Upload\02_projects\02_renderer_a_unet
python -m SunspotsReconstruct --dataset report_v2 --split validation --window 20240214_120000 --n-frames 4
python -m SunspotsReconstruct.eval_fg --n 30 --mask-scale 2
python -m SunspotsReconstruct.sens_sweep --set figures30 --device cpu
```

单独使用 U-Net：

```powershell
python .\unet_delivery\evaluation\infer_spot_unet.py --help
```

`Compare` 还依赖 Sora 的 `sunspot_Sora\transfer_unpacked\local_inference.py`，当前工作区没有这套运行时；详见 `Compare/README.md`。

## 结题报告里的结论

- U-Net 学的是条件均值，盘面内几乎不输出暗像素：真值黑子像素中位 147.5，预测中位 7.5；盘面最深约 −0.40，达不到 −0.60 阈值。
- 2024 峰期 30 窗：IoU（rim-free @ −0.60）= 0.005，IoU_best = 0.014，contrast_matched = +0.006，corr_flat − corr_null = +0.007。
- 即使喂真值参数（oracle token），未见窗上的 IoU_best 也只有 0.029（训练窗 0.093），说明瓶颈是泛化，而不是反演或调阈值。

## 依赖

torch 2.2、numpy、scipy、matplotlib；`SunspotsReconstruct` 还依赖 sunpy 与 `solar_dataset` 的标定数据。原 README 中的 `F:` 盘符需改为本机 `E:\project_2026`。
