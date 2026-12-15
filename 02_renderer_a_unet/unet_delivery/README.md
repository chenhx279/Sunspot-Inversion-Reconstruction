# unet_delivery（工程包说明）

原位置：`E:\project_2026\unet_delivery`

## 项目做什么

一个约 0.84 M 参数的全分辨率 U-Net：输入“3 帧黑子掩膜 + 日面圆盘 + 光变标量”，输出一帧 240×240 日面强度图。它是 `SunspotsReconstruct` 的默认渲染器。

本任务与扩散模型不同：这里做的是**掩膜→图像**，不是光变→图像，也没有 VAE/时序生成。

## 本目录保留了什么

- `evaluation/`：训练、加载、推理、指标、评估与出图代码；
- `evaluation/out/spot_unet.pt`：交付权重（约 3.2 MB，3 通道输出头，需用 `load_any`）；
- `evaluation/figures/`、`evaluation/data/`：结果图与逐窗 JSON；
- `origin_opensora/`：数据加载与 `build_spot_mask` 所需的源码；
- `spot_params/spot_params_tokens.csv`：黑子 token 表；
- `docs/`、`README_FULL.md`、`SHA256SUMS*`。

没有复制：`local_inference_out/`。数据集 `dataset_report_v2` 也不在包内。

## 数据

期望目录：

```
dataset_report_v2/
  training/figure/360p/L16-S8/
  training/brightness/L16-S8/
  validation/figure/360p/L16-S8/
  validation/brightness/L16-S8/
```

共有 186 训练 / 84 验证窗口，2021-11 ～ 2024-12。**当前原工作区缺失该数据**；`DDPM/evaluation/out/cache` 可作为 240 px 的验证缓存。详见 [`../../../01_dataset_guide/README.md`](../../../01_dataset_guide/README.md) 第 4 节。

## 怎么跑

```powershell
python evaluation\train_spot_unet.py --help
python evaluation\infer_spot_unet.py --help
python evaluation\eval_spot_unet_final.py
```

加载权重时必须用 `load_spot_unet.load_any()`；直接 `load_state_dict` 会因 3 通道头形状不匹配而报错。预测后还要用 `fix_offdisc()` 把盘外固定为 −1.0。

## 注意

- 引用指标时用阈值 −0.60，并且预测与真值必须同阈值；不要用 −0.98。
- 输入的光变通道实际只用 `flux.mean()`（已知缺陷），因此不能声称模型利用了 16 帧时序。
- 原文档里的 Linux/绝对路径需要按本机调整。
