# Compare — sunspot_Sora vs 交付 U-Net，同一批 15 个上升段窗口

**全部是 `.py` 脚本，没有任何 `.ipynb`。**

## 目标

`SunspotsReconstruct/out/figures15_rising_s2/fig2_lightcurve_to_image.png` 是
4 列 × 15 行（光变窗 / 真值 / 重建 / 送入 U-Net 的 spot map），画的是**交付的
U-Net**（`unet_delivery/evaluation/out/spot_unet.pt`）。

本目录把这张图**复制一份**，在副本右侧追加第 5 列：**sunspot_Sora
（STDiT3-XL/2 视频扩散 + Fourier 条件）对同样 15 个窗的重建**，于是每一行可以
直接比较两个模型。原始图**一个字节都不改**。

## 文件

| 文件 | 作用 |
| --- | --- |
| `compare_common.py` | 路径、15 个窗的列表、图版几何常量 |
| `step1_make_inputs.py` | 造 sora 的输入 `npz` |
| `step2_run_sora.py` | 跑 sunspot_Sora 推理 |
| `step3_add_column.py` | 在副本上加第 5 列，并输出像素统计表 |
| `run_compare.py` | 顺序执行上面三步 |

## 运行

```bat
cd F:\project_2026\Compare
python run_compare.py
```

或者分步（便于只重跑其中一步）：

```bat
python step1_make_inputs.py
python step2_run_sora.py --num-steps 50 --seed-avg 4
python step3_add_column.py
```

快速预览（约 15 分钟而不是 45 分钟，画面明显噪声更大）：

```bat
python run_compare.py --steps 20 --seed-avg 1
```

`step2` 会跳过 `work/sora_pred/` 里已有的窗，所以中断后重跑是续跑。

## 关键设计

**1. 原图只读，比较图是新的画布。**
`step3` 先 `shutil.copyfile` 把原图复制成
`out/fig2_lightcurve_to_image__unet_only.png`，再把这份**原始像素**贴到新画布
x=0 处，只在右侧加列。左边四列因此与报告里引用的是同一份像素，不是重画
（重画会有字体度量和抗锯齿差异）。

**2. 行位置不是估的。**
新列必须落在原来那 15 行上。行矩形由
`compare_common.row_bounds_px()` 用 matplotlib 自己的 `GridSpec` 算出来 ——
参数直接取自 `viz_30.fig_lightcurve_to_image`
（`row_in=1.78`, `dpi=190`, `figure=12.4 in`, `hspace=0.10`,
`width_ratios=[1.62,1,1,1]`, `left=0.068`, `right=0.996`, `bottom=0.016`,
`top=1-0.72/fig_h`），再按保存尺寸的亚像素取整比例缩放（原图实际高 5253 px，
名义 5253.5 px）。

**3. 15 个窗来自原图的 `summary15.json`，不是手抄。**
`compare_common.reference_rows()` 直接读
`SunspotsReconstruct/out/figures15_rising_s2/summary15.json`，因此窗口列表和每行
的"代表帧"都和原图严格一致，不会漂移。

**4. 用哪个采样器。**
用 `sunspot_Sora/transfer_unpacked/local_inference.py`，不是
`Fine_tune/inference/inference.py`。前者是 `LOCAL_INFERENCE.md` 记录的、与本机
环境对应的权威路径：训练期 VAE 配置（`micro_frame_size=17` + tiled conv3d，
16 帧 → latent `T=4`）、`cfg_scale=1.0`、每窗多种子平均。`step2` **原样复用**它的
`bootstrap_env` / `build_everything` / `build_condition` / `sample_window`，
只替换输入输出管道：模型只加载一次（15 个进程各加载一次要多花约 15 分钟），
并把原始 `(3,T,H,W)` 张量存成 float16 —— 图里要的是单帧，不是它默认的
双栏对比图。

**5. 帧号对不上的地方会标出来。**
sunspot_Sora 的 4× 因果 VAE 只还原 **13 / 16** 帧。若某行的代表帧 `f ≥ 13`，
没有精确对应帧，脚本取最近的可用帧并在格子里标 `†`，列标题也写明
"13 of 16 frames decoded"。悄悄换一帧会让对比失真。

**6. 两边的像素统计口径相同。**
`out/sora_spot_summary.csv` 里的 `sora_pred_px` 用与
`sr_unet.SpotRenderer.spots()` / `ddpm_metrics` 完全相同的几何
（`DISC_FRAC=0.476`, `RIM_ERODE=8`, `SPOT_THR=-0.60`）算出，所以能和原
`summary15.json` 的 `pred_px` 并列。Sora 的张量本来就在 `[-1,1]`，阈值可直接用。

## 产物

| 路径 | 内容 |
| --- | --- |
| `out/fig2_lightcurve_to_image__unet_only.png` | 原始 fig2 的逐字节副本 |
| `out/fig2_lightcurve_to_image__unet_vs_sora.png` | **5 列对比图**（2356+26+~593 × 5253） |
| `out/sora_spot_summary.csv` | 逐行的 GT / U-Net / Sora 黑子像素数 |
| `work/inputs/` | 15 个 prompt `npz` + `index.json` |
| `work/sora_pred/` | 15 个预测 `npz` + `run.json`（记录的采样设置） |

## 预期耗时

RTX 4060 Laptop（8 GB），按 `LOCAL_INFERENCE.md` 实测 50 步 × 4 抽样约
2.7 分钟/窗 + 1 分钟加载 → **15 窗约 45 分钟**。
`--steps 20 --seed-avg 1` 约 15 分钟。

## 已知限制（读图时请一起看）

- **绝对数值不能和服务器对比。** `LOCAL_INFERENCE.md` §5：本机同一配置比服务器低
  约 3 dB，原因是 `sm_89` 与 `sm_80` 的 bf16/attention kernel 差异在 50 步 ODE 里被放大。
  本机结果适合**看图**和**同机相对比较**，不适合引用为绝对精度。
- **黑子位置错位是模型的已知架构缺陷**，不是脚本问题：条件 token 没有位置编码，
  模型对 752 维条件的顺序完全置换不变（`LOCAL_INFERENCE.md` §6）。
- **Sora 只有 13 帧**，见上面第 5 点。

