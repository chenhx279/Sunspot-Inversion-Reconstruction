# SunspotsReconstruct_DDPM —— 光变曲线 → 黑子参数 → 像素空间 DDPM 渲染

**`SunspotsReconstruct` 的 DDPM 版**：同一条光变曲线进去，第二段渲染器从监督式
Spot U-Net 换成 `DDPM/` 的像素空间扩散模型（v-pred / cosine / T=1000 / DDIM 50 步 / η=0），
输出同样是 240×240 的 T 帧重建图。

``` 
光变曲线窗口 (16×12h)
      │
      ├─ z-score 亮度 ───────────────────────────────► DDPM 的 flux 通道（逐帧 16 点）
      │
      └─ 换算成 dF_rel (亏损为正)
              │
              ▼
      PINN (solar_dataset/pinn_lc)       ← 复制品，一行未改
              │  逐源 (CMD, lat, A_u, A_p) + 逐帧 token (T×46)
              ▼
      黑子掩膜 spot_raster.raster(area_scale=1.0)
              │
              ▼
      像素空间 DDPM (DDPM/evaluation/ddpm_spot.py)  ← 复制品，一行未改
              │  cond = [-2/0/+2 掩膜, disc] 共 5 通道
              ▼
      240×240 重建图 (T 帧) + 参数表 + 有效性标记
```

## 0. 与 `SunspotsReconstruct` 的关系（一句话）

两个上游项目（PINN、DDPM）**都整份复制进本文件夹、一行代码都没改**；`SunspotsReconstruct`
里与渲染器无关的 5 个模块也是逐字节复制。**唯一真正重写的文件是 `sr_render.py`**
（`sr_unet.SpotRenderer` → `sr_render.DDPMRenderer`），其余差异只有措辞与采样参数。

所以：**原始 `solar_dataset/`、`spot_count/`、`sora_bridge/`、`DDPM/`、`SunspotsReconstruct/`
全部保持原状**。本包只往自己的 `out/` 里写东西。

---

## 1. 装了什么

```
SunspotsReconstruct_DDPM/
├── sr_paths.py      路径引导（把复制来的 pinn_lc / spot_count / opensora 加进 sys.path）
├── sr_config.py     格式预设（两种 z-score 口径）、阈值、DDPM 采样参数
├── sr_window.py     光变曲线窗口：npz / json / csv / 命令行数值 → 统一对象   ← 逐字节复制
├── sr_pinn.py       第一段：PINN 反演 → token                              ← 逐字节复制
├── sr_render.py     第二段：token → 图像        ★ 全新，DDPM 渲染器（唯一重写点）
├── sr_pipeline.py   串联、落盘、批量统计                                   ← 复制后改 import/构造
├── sr_report.py     有效性门 + 控制台报告 + JSON                           ← 复制后换措辞
├── sr_plot.py       面板图                                                ← 逐字节复制
├── sr_cli.py        命令行入口                                            ← 复制后加 DDPM 参数
├── viz30.py         30 窗图集（← SunspotsReconstruct/viz_30.py）           ← 复制后改渲染器
├── verify_parity.py 证明 sr_render 与 DDPM 工程自己的评测器**逐像素相等**
├── __init__.py / __main__.py
├── DDPM/                        ← DDPM 工程整份复制（195 文件，566 MB）
│   ├── evaluation/              ddpm_spot.py / data_v2.py / spot_raster.py / spot_metrics.py …
│   ├── evaluation/out/ddpm.pt   实际使用的像素空间 DDPM 权重
│   ├── origin_opensora/         opensora（spot_mask、utils…）
│   └── spot_params/spot_params_tokens.csv
├── solar_dataset/
│   ├── pinn_lc/                 ← 整份复制（68 文件，含 out/amortized_v3.pt）
│   └── processed/08_lightcurve/ ← 只复制这 5 个文件（phi_calib.json 等，6.5 MB）
├── spot_count/                  ← 整份复制（72 文件）
├── sora_bridge/                 ← 整份复制（6 文件）
└── out/                         ← 唯一写入点
```

`v2_aug`/`v2`/`ddpm` 等其它 checkpoint 也一起复制在 `DDPM/evaluation/out/` 里，
`--ddpm-ckpt` 直接写 stem 就能切（见 `sr_paths.checkpoint()`）。

## 2. 复制时踩到的两个坑（不满足就会静默出错）

**(1) 相对深度不能变。** `solar_dataset/pinn_lc/pipeline.py` 用
`dirname(dirname(__file__))/spot_count` 找兄弟目录。所以副本必须保持
`SunspotsReconstruct_DDPM/solar_dataset/pinn_lc` + `SunspotsReconstruct_DDPM/spot_count`
的同层结构 —— 这样 PINN 会自动找到**副本里的** `spot_count`，而不是原工程的。
深度一变就得改上游代码，那就不算"没改"了。

**(2) `solar_dataset/processed/08_lightcurve/` 是 PINN 的运行期依赖，不是数据集。**
`spot_count/config.py` 里 `D1_LC = PROJECT/solar_dataset/processed/08_lightcurve`、
`D1_PHI = D1_LC/phi_calib.json`。少复制这一层，PINN 第一次 `estimate_n` 就
`FileNotFoundError`。共 5 个文件 6.5 MB（`phi_calib.json`、`windows.jsonl`、
`lightcurve.csv`、`dataset_stats.json`、`README.md`），已一并复制。

## 3. 跑起来

在项目根目录下（本机为 `E:\project_2026`；**必须用 `-m`**，否则包内相对导入和
bare `import config` 会串）：

```powershell
# 验证集里的某个窗口（原始数据集缺失时自动改读 DDPM 缓存，见 §8）
python -m SunspotsReconstruct_DDPM --dataset report_v2 --split validation `
    --window 20240816_120000 --n-frames 4

# 训练集（缓存在顶层 DDPM 工程里，sr_cache 会自动找到）
python -m SunspotsReconstruct_DDPM --dataset report_v2 --split training --window 0

# 任意 npz
python -m SunspotsReconstruct_DDPM --npz "E:\project_2026\sunspot_Sora\...\20240103_000000.npz"

# 手写数值（不需要数据集；必须是 16 帧，DDPM 的 flux MLP 固定 16 输入）
python -m SunspotsReconstruct_DDPM --values "0.41,0.37,...,-0.26" --unit z

# 批量
python -m SunspotsReconstruct_DDPM --dataset report_v2 --split validation --batch --limit 10
```

DDPM 专属旋钮（`sr_cli.py` "models" 组）：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--ddpm-ckpt` | `DDPM/evaluation/out/ddpm.pt` | 也可写 stem（`ddpm`、`v2_aug`…） |
| `--ddpm-steps` | 50 | DDIM 步数；`eval_variants.py` 用的就是 50 |
| `--seed` | 0 | DDIM 在 η=0 时是确定性的，同窗必然同图 |
| `--seed-avg` | 2 | 平均 N 次确定性抽样（seed…seed+N−1）。`1` = 一次采样（`verify_parity` 与 §7 的 84 窗对齐钉住的值）；`2` = 条件均值，**重建面积显著变小**，本包 §5/§6 所有数字都是 `2`，见 §6.1 |
| `--mask-scale` | 1.0 | `spot_raster.raster(area_scale=)`。**真实结果必须 1.0**，见 §4 |

**解释器**：`E:\Anaconda\envs\opensora12\python.exe`（torch 2.2.2+cu121，Py3.10，RTX 级 GPU）。
两段模型一起加载 2.9 s。单窗实测（3 窗均值）：PINN 反演 3.5 s + DDPM 渲染 6.2 s（DDIM 50 步 × 2 次抽样）
+ 真值读取 0.09 s ≈ **9.8 s/窗**；30 窗计算约 5 min，加上作图的 PNG 编码总计约 6.5 min。
对照：U-Net 渲染只要 0.1 s，扩散的代价就是慢 60 倍 —— 但它换来了"真的会画暗像素"（见 §6）。
（`--seed-avg 1` 时渲染 3.1 s、整窗 6.7 s、30 窗约 3.4 min / 总计约 5 min；面积大一个量级，见 §6.1。）

## 4. 渲染器替换的三个等价性条件

把 `SpotRenderer` 换成 `DDPMRenderer`，只要有一处对不上，输出就会错但**不报错**：

1. **`mask_scale` 必须是 1.0。** `data_v2.Split.window_masks` 训练时用
   `spot_raster.raster(area_scale=1.0)` 光栅化掩膜。喂 2.0 或 4.0 等于给去噪器一个
   它从没见过的黑子面积。`sr_config.RENDER_MASK_SCALE=1.0`，暴露出来只为了让 fig5 画消融。
2. **通道 4 必须逐帧不同。** `data_v2.batch()` 的 5 通道 = `[-2, 0, +2]` 三帧掩膜 + disc +
   **逐帧** `flux[w, f]`（每个训练样本带完整 16 点窗口；FiLM 通路吃的就是这 16 点）。
   把整窗均值铺进 16 点会让模型退回"不看光变"的行为 —— 这也正是 DDPM 工程自己
   `viz_compare.py` 那张 `flux.mean()` 对照组的做法，**本包没有这么做**。
3. **DDIM 确定性。** `seed=0`、`eta=0`、`steps=50`，与 `eval_variants.py` 一致。
   `--seed-avg N` 只把 seed…seed+N−1 这 N 次**确定性**抽样在像素域求平均，
   `N=1` 与上面这条逐像素等价（实测 `max|Δ| = 0`）。默认是 `N=2`，
   所以口径写的是「seed=0，2 次确定性抽样的均值」；`verify_parity` 固定用 `N=1`。

### 等价性证明（`verify_parity.py`，可复现）

```powershell
python -m SunspotsReconstruct_DDPM.verify_parity --window 20240816_120000
```

它把 `data_v2.Split` 造出来的**同一批条件张量**（`x` = 去噪器看到的 5 个平面，`wflux` =
整窗 16 点）push 进两个采样器：DDPM 工程自己的 `eval_variants.load_predictor(ddpm.pt,
ddim_steps=50)`，和本包的 `sr_render.DDPMRenderer.render`。**不是容差比较，是逐像素相等才算过。**

实测（两个不同窗口）：

```
window 20240816_120000   T=16
  max |a - b| over the whole window = 0
  identical
  upstream best frame 15  psnr 12.60  gt_px 200  pred_px 117  iou_best 0.007564  contrast_matched +0.0035
  ours     best frame 15  psnr 12.60  gt_px 200  pred_px 117  iou_best 0.007564  contrast_matched +0.0035
```

```
window 20240711_120000（首次跑）
  max |a - b| = 0.0
  psnr 11.53  gt_px 108  pred_px 67  iou_best 0.006993  contrast_matched -0.0124
  disc mean GT +0.1515 / pred -0.2748            # 指标也完全相同
```

也就是说**渲染段不是"差不多的复现"，是同一个函数**。加 `--full` 会再用上游评测器把整个
`validation` split（84 窗）跑一遍，实测与 DDPM 工程 `RESULTS.md` 主表「像素空间 DDPM（第 4 步）」
那一行**逐位相同**：`iou_best 0.0169`、`contrast_matched 0.0009`、`iou@thr 0.0101`、
`pred_px 60.7`、`gt_px 139.7`、`corr_flat 0.0839`、`PSNR 17.7421`、`n 84`。

> `DDPM/evaluation/out/cache/`（约 155 MB，`validation` 的 `tokens/gt/flux/meta`）是
> `verify_parity.py` 第一次运行时由 `data_v2.Split` 写出来的派生数据，**可以随时删掉**，
> 下次运行会自动重建。

另外 `sr_render._fix_offdisc()` 把盘外固定为 −1.0。实测**这一步几乎是个空操作**：DDPM 采样出来的
盘外天空已经是 −0.9997（6 窗：−0.9961…−1.0018），不像 U-Net 那样漂到约 −0.75 —— 因为
`data_v2` 的训练目标里天空本来就恒为 −1.0。保留它只是为了两个工程的 panel 严格可比。
这个只改盘外像素，**所有指标都用 `images_raw` 算**，所以不影响任何数字。

## 5. 指标口径（**先读这一节**）

同一个 run 会算出**三套** IoU 和**两套** contrast，数字差一个量级。只有一套能引用。
口径与 `SunspotsReconstruct` 完全一致（`RIM_ERODE=8`、`SPOT_THR=-0.60`），否则两边数字不可比。

| 名字（代码） | 掩膜 | DDPM 实测（2024 峰期 30 窗） | 能不能引用 |
| --- | --- | --- | --- |
| `iou_upstream` / `contrast` | `frame_metrics`，`disk = fill_holes(gt > -0.98)` | 0.154 / +0.115 | **不能**。这个 disk 含临边环，量的是"临边环画得像不像" |
| `iou`（本包 rim-free） | `disc_mask` 腐蚀 8 px | 0.002 | 能引用，但几乎恒为 0 |
| `contrast_inner` | rim-free，安静参考取整盘 | +0.003 | 能引用，但带中心-临边偏置 |
| **`contrast_matched`** | **rim-free + 同环带安静参考** | **−0.003** | **主指标**：既没有临边环，也没有中心-临边梯度 |
| **`iou_best`** | 同上，阈值逐帧从预测自身分位数取 | **0.006** | 能引用：把"没采到"和"采到但太浅"分开 |
| `corr_flat` | 逐帧减掉各自的径向廓线后的 Pearson r | +0.150 | **要配 `corr_null` 一起读** |

`corr_flat` 的坑与 U-Net 版一样：太阳盘本身中心-临边变暗，减掉径向廓线后**每一帧之间**仍
共享一个残余的方位向图案，所以任意一帧预测与**别的日期**的真值也能相关到 +0.13。
因此 `viz30.py` 同时算 `corr_null`（留一法：预测 vs 其它窗口的真值）。
**只有 `corr_flat − corr_null` 才是定位证据**，DDPM 这里是 **+0.019**
（均值；中位 +0.011，17/30 窗为正 —— 与 U-Net 的 +0.007、17/30 同量级，还是"≈0"）。

`viz30.py` 额外输出两列 DDPM 专属指标：

- **`pred_px`**：rim-free 盘内低于阈值的像素数（"它到底压黑了多少"）。
- **`min_inner`**：rim-free 盘内最暗值（"它最深能到多少"）。

这两列让"太浅"和"够黑但位置不对"可以分开读 —— 见下一节。

## 6. 30 窗实测（与 `SunspotsReconstruct/out/figures30` 同 30 个样本）

样本来源与参考工程**完全相同**：`report_v2` 的 `validation` split，20240103…20241224
（`viz30.py --windows-from` 直接读参考工程的 `summary30.json` 取窗，保证一个不差）。
2024 是太阳活动峰期，GT 黑子像素中位 148、最大 285，是**真有东西可找**的一组。

| 指标 | DDPM（本包） | U-Net（参考工程） | 读法 |
| --- | --- | --- | --- |
| `gt_px` 中位 / 最大 | 147.5 / 285 | 147.5 / 282 | **相同** → 输入与 PINN 段一致（最大值的 3 px 差见 §6 末帧选择注） |
| `amp` 中位 / 域外窗数 | 5.00e-04 / 25 | 5.00e-04 / 25 | **完全相同** → 同上 |
| `flux R²` | 0.988 | 0.988 | **完全相同** → 同上 |
| `N` 被门限拦截 / 空掩膜 | 0 / 0 | 0 / 0 | **完全相同** → 同上 |
| `pred_px` 中位（均值） | **17.5（25.7）** | 7.5 | DDPM 会画黑子，U-Net 基本不画 |
| `min_inner` 中位 / 均值 | **−0.770 / −0.812** | — | 全部 30 窗都压过 −0.60；`seed-avg 1` 时才比天空(−1.0)还暗，见 §6.1 |
| 跨过 `−0.60` 的窗数 | **30 / 30** | 少数 | 条件均值也全部越阈，但只余 17.5 个暗像素，见 §6.1 |
| `iou`（rim-free @ −0.60） | 0.002 | 0.005 | 都是 0 |
| **`iou_best`** | **0.006** | 0.014 | 都是 0；DDPM 更差 |
| **`contrast_matched`** | **−0.003** | **+0.006** | DDPM **负数**，即"黑子在的地方比周围亮" |
| `contrast_inner` | +0.003 | +0.003 | 都接近 0 |
| `corr_flat` / `corr_null` | +0.150 / +0.132 | +0.278 / +0.271 | 超出 null 的量：+0.019（中位 +0.011）vs +0.007 |
| `iou_upstream`（勿引用） | 0.154 | 0.193 | 临边环指标 |
| `contrast`（勿引用） | +0.115 | +0.444 | 临边环指标 |

采样口径：**DDIM 50 步、`seed=0`、`eta=0`、2 次确定性抽样的均值**。换成单次采样
（`--seed-avg 1`）时 `pred_px` 中位 53.5、`min_inner` 中位 −1.154、`iou_best` 0.008 ——
**引用 `pred_px` / `min_inner` 必须同时写 `seed-avg`**，见 §6.1。

`gt_px` 之外的输入量逐位相同，这是"PINN 段确实被原样复用、没被改坏"最直接的证据。
（`gt_px` 最大值 285 vs 282、以及个别窗的代表帧号差异，只来自两边"rim-free 盘"的取法不同：
本包用 `disc_mask` 腐蚀 8 px，U-Net 版用另一套 limb-ring 排除法。同一份 GT 缓存、
同一 `load_gt`，差异是口径而非 bug。）

### 核心结论：两种渲染器的失败模式是**互补**的

- **U-Net**：几乎不输出暗像素（`pred_px` 中位 7.5），**太浅**。灵敏度不足。
- **DDPM**：30/30 窗都压到 −0.60 以下，中位 17.5 个暗像素、最深 −0.770，
  但 `contrast_matched = −0.003`、`iou_best = 0.006` —— **够黑，位置不对**。
  即扩散模型在**幅度**上自由了，在**条件对齐**上没有：它生成的是一张统计上像日面的图，
  而不是"黑子在 PINN 说的那个位置"的图。
  （单次采样时它更极端：中位 53.5 个暗像素、最深 −1.154，比天空还暗。
  两种采样口径下 `iou_best` 都≈0，说明"够黑"从来不等于"黑对地方"。）


所以：

1. **瓶颈依然在渲染端**，而且换渲染器**没有解决**，只是把失败模式从"太浅"换成"错位"。
2. PINN 段是干净的：同一批 token 喂两个渲染器，输入侧统计量逐位相同，光变拟合 R² 0.988。
3. 要做"光变曲线 → 一张正确的重建图"，需要修的是**条件对齐**（DDPM 的 mask 条件强度/
   训练时的位置增广），不是继续调 PINN，也不是换指标。
4. 谁要引用本工程精度，只能引用 `contrast_matched` / `iou_best` / `corr_flat − corr_null`。

### 6.1 「相同输入、重建面积小一点」该拧哪个旋钮（实测）

直觉上的两个候选是「把掩膜画小」和「少画一点暗像素」。实测只有一个有效，
而且它顺带说明了一件比旋钮更重要的事。

**旋钮 A：`--mask-scale`（把喂给去噪器的黑子掩膜缩小）——基本无效。**

同一个窗口（`20240103_000000`），只改 `mask_scale`：

| `mask_scale` | 掩膜面积（>0.02, px/frame） | `pred_px` @ −0.60 | `min_inner` |
| --- | --- | --- | --- |
| 1.00 | 255 | 30.4 | −1.105 |
| 0.60 | 154 | 26.9 | −1.077 |
| 0.35 | 90 | 25.2 | −1.057 |

掩膜面积压到 **35%**，重建出的暗像素只少了 **17%**，`min_inner` 只抬了 0.05。
原因就是 §6 "核心结论" 说的那件事：模型对条件的敏感度只有对噪声的 1/7，
**掩膜的大小几乎不决定输出暗斑的大小**。所以这个旋钮既压不动面积，又是 OOD
（训练掩膜全是 `area_scale=1.0`），**不要用它**。

**旋钮 B：`--seed-avg`（把单次抽样换成条件均值）——有效、可控、有依据。**

8 个验证窗（`20240103…20240206`），rim-free 口径，阈值 −0.60：

| `--seed-avg` | `pred_px` 中位（均值） | `min_inner` 中位 | `iou_best` | 盘内 PSNR |
| --- | --- | --- | --- | --- |
| 1（单次采样） | **41.0（41.4）** | −1.232 | 0.0052 | 22.36 dB |
| 2 | 10.8（11.2） | −0.824 | 0.0051 | 22.87 dB |
| 4 | **0.0（0.1）** | −0.630 | 0.0052 | 23.01 dB |

（`gt_px` 中位 105；PSNR 是窗口 `20240103` 的同一窗口对比。）

读法：

1. `seed-avg` 是**连续的旋钮**：1→2 面积掉 73%，2→4 掉到 0。要几分之一的面积就往中间取值。
2. `iou_best` **完全不动**（0.0051–0.0052）。也就是说平均掉的是**噪声**，不是"命中"——
   单次采样里那些 −1.2 的暗像素本来就没落在 GT 黑子上（`contrast_matched ≈ 0`、`iou ≈ 0`）。
3. 所以"降敏感度"在这套模型上等于"把随机生成器换成条件均值估计器"。这不是调参技巧，
   是**把估计量换了**：`--seed-avg 1` 估的是 `p(x0|c)` 的一次抽样，`>1` 估的是 `E[x0|c]`。
   DDPM 工程自己踩过同一个坑（`collect_samples.py` 的固定种子 bug，`PROJECT_HANDOFF.md` 3.5），
   修复办法同样是每窗平均 4 次独立抽样。
4. **代价**：`seed-avg 4` 时盘内最暗只有 −0.63，基本贴着阈值 —— 也就是"这个模型在条件均值
   意义上根本画不出黑子"。所以在 30 窗上「30/30 跨阈」在 `seed-avg 1` 和 `2` 两种口径下都成立，
   但**余量完全不同**：中位最暗 −1.154 → −0.770，暗像素中位 53.5 → 17.5。跨阈这件事本身
   不能当成"灵敏度够"的证据，要连同 `pred_px` 和 `seed-avg` 一起读。

**因此**：想要"相同输入、重建面积更低"，用 `--seed-avg 2`（或 4）；论文里若引用
`pred_px` / `min_inner`，必须同时写清 `seed-avg` 的值，否则这两个数在单次采样和条件均值之间
可以差两个数量级。

**旋钮 C：`--area-div`（只在恒星量程外需要）——压的是喂进去的面积本身。**
`--seed-avg` 与 `--mask-scale` 都以"掩膜已被光栅化成正常大小的斑"为前提。Kepler-17 的
面积 token 有 83 % 撞在硬上限 3.0 上（中位 100 %），光栅化出来的掩膜直接盖满全盘，
前两个旋钮都无从下手。`data_package/step2b_run_ddpm.py --area-div 5` 因此把面积列
先乘 `sqrt(1/k)/5` 再截断，把 token 拉回可渲染量程：

| 口径（20 个 Kepler-17 窗） | token 触顶（均值 / 中位） | `pred_px` 中位 / 均值 | `min_inner` 中位 |
| --- | --- | --- | --- |
| `--area-div 1`（旧） | 83 % / 100 % | 316.0 / 351.4 | −1.058 |
| `--area-div 5`（默认） | 3.9 % / 0 % | 41.0 / 40.3 | −0.966 |

代价：这一步只改渲染输入，`cases.json` 里的物理面积与 `flux_r2` 不变，所以这张图
只能读作"形状与位置"，不能读作"物理面积的渲染结果"。


### 与 DDPM 工程自己的成绩单对齐

`DDPM/RESULTS.md` 主表「像素空间 DDPM（第 4 步）」那一行（84 个验证窗、阈值 −0.60、rim-free 口径）：

| iou<sub>best</sub> | contrast<sub>matched</sub> | iou@thr | pred_px | gt_px | corr<sub>flat</sub> | PSNR |
| --- | --- | --- | --- | --- | --- | --- |
| 0.017 | +0.001 | 0.010 | 60.7 | 139.7 | +0.084 | 17.74 |

`python -m SunspotsReconstruct_DDPM.verify_parity --full` 复现出来的数字与之**逐位相同**
（见 §4）。这一行是 **`seed-avg 1`** 的口径（上游 `eval_variants.py` 就是单次采样，
对齐必须逐像素，所以 `verify_parity` 固定 `--seed-avg 1`，不能改）。本包 30 窗的子集
在同口径下是 `iou_best 0.008` / `contrast_matched −0.003` / `pred_px 中位 53.5`：30 窗取自
2024 峰期，比 84 窗整体更难，方向一致，没有额外偏差。§5/§6 里那些 `pred_px 17.5` /
`min_inner −0.770` 是**默认 `seed-avg 2`** 的口径，与本节不是同一把尺子。

**所以"整合没有引入偏差"有两层证据**：输入侧（PINN）与参考工程逐位相同，渲染侧与 DDPM 工程
逐像素相同。剩下的差异全部等于"把 U-Net 换成 DDPM"这件事本身的差异。

## 7. 输出

`out/figures30/` 与 `SunspotsReconstruct/out/figures30/` **同名、同版式、同像素尺寸**：

| 文件 | 内容 | 尺寸（两工程逐像素相同） |
| --- | --- | --- |
| `fig1_light_curves.png` | 30 个窗口的光变曲线 + PINN 拟合 | 2546×2337 |
| `fig2_lightcurve_to_image.png` | **主图**：4 列 = 光变窗口 \| 真值图 \| 仅用光变的重建 \| 喂给 DDPM 的掩膜 | 2356×10326 |
| `fig3_recovered_parameters.png` | 反演出的黑子参数（N、纬度、面积、`amp`） | 2394×1406 |
| `fig4_diagnostics.png` | 逐窗诊断面板 | 2318×1444 |
| `fig5_scale_ablation.png` | `mask_scale = 1/2/4` 消融：5 窗 × (真值 + 3 个尺度)，后两列标 `(OOD)` | 1598×1997 |
| `summary30.csv` / `summary30.json` | 逐窗全部指标 + `metric_note` | — |

`fig2` 第 4 列标题在 DDPM 版里写作 **"input: spot map fed to the DDPM"**（U-Net 版是
"fed to the U-Net"），其余列标题、`width_ratios=[1.62,1,1,1]`、`row_in=1.78`、
`hspace=0.10`、`wspace=0.035` 与参考工程逐行一致。文件字节数略有差异
（`fig2` 6.59 MB vs 5.15 MB）纯粹因为图像内容更复杂、PNG 压缩率不同，不是版式差异。

重新生成：

```powershell
python -c "import sys; sys.path.insert(0, r'E:\project_2026'); from SunspotsReconstruct_DDPM import viz30; sys.exit(viz30.main(['--windows-from', r'E:\project_2026\SunspotsReconstruct\out\figures30']))"
```

`--split` 默认 `auto`：给了 `--windows-from` 就从参考 `summary30.json` 取窗，并**探测**
这些窗属于哪个 split（本次探测为 `validation`）。30 窗全跑约 5 分钟（GPU）。

只想先看看链路通不通：`--n 1 --targets fig4`（单窗 13 s，含解释器启动）。

## 8. 迁移后的路径与数据（2026-12）

原工程曾写死 `F:\project_2026`。迁移到 `E:\project_2026` 后，**代码路径全部改为自定位**，
不再依赖盘符或固定目录深度：

- `solar_dataset/pinn_lc/config_lc.py`（副本）优先读 `SUNSPOT_DATASET`，否则按文件位置上溯
  定位 `solar_dataset`（同时兼容「pinn_lc 在 solar_dataset 里」和「pinn_lc 与它同级」两种布局），
  因此 `PHI_CALIB`、`OUT_DIR` 在任何盘符下都能找到；
- `sr_paths.py` 的 `REPORT_V2` / `SORA_EXPORT` / `FLAT_FIGURE_DIR` 可用
  `SUNSPOT_DATA_ROOT` / `SUNSPOT_SORA_EXPORT` / `SUNSPOT_FLAT_FIGURE` 覆盖；
- `DDPM/evaluation/ddpm_paths.py` 用 `SUNSPOT_DATA_ROOT` 或向上搜索定位数据根。

**数据集迁移缺口。** 迁移时原始渲染数据集 `dataset_report_v2`（2021–2024）与
`sora_export`（2017–2020）没有一起搬过来：`E:\project_2026` 下找不到这两个目录。
好在 DDPM 工程的缓存 `…/evaluation/out/cache/` 保存了 `dataset_report_v2` **全部**派生态：

| 缓存位置 | split | 窗口 |
| --- | --- | --- |
| `SunspotsReconstruct_DDPM/DDPM/evaluation/out/cache/validation` | validation | 84（2024） |
| `DDPM/evaluation/out/cache/training` | training | 186（2021–2023） |
| `DDPM/evaluation/out/cache/validation` | validation | 84（2024，与副本相同） |

新增的 `sr_cache.py` 在原始 `brightness/L16-S8/*.npz` 不存在时**只读**回退到这些缓存：
`flux.npy` 就是 npz 的 `data`，`gt.npy` 就是 `load_gt` 同一 `get_transforms_video` 变换的输出，
因此 `--dataset report_v2 --split validation|training`、`--batch` 与 `viz30.py` 都能跑通，
且与原始数据集逐位一致。缓存**只服务 `report_v2`**；`--dataset sora_export` 会如实报缺数据
（两个数据集的 z-score 口径不同，绝不能混用）。

要恢复完整功能（`sora_export` 的 2020 窗口、重新训练、任意 npz）：把 `dataset_report_v2` 与
`sora_export` 放回上面默认位置，或设置 `SUNSPOT_DATA_ROOT` / `SUNSPOT_SORA_EXPORT` 指向它们，
无需改代码。

### 8.1 项目内可替代的数据集：`solar_dataset`（能跑通，但不等价）

`dataset_report_v2` 不是唯一来源。`solar_dataset` 存的是**同一个物理量**
（`Ic_noLimbDark` 绝对连续谱，宁静日面 = 1.0）：2021-11-01 的 512×512 盘面中位数 0.999814，
而 report_v2 的 `mean` 是 0.999714 —— 差 1e-4（0.3σ），单位一致。

但**导出之后逐像素并不等价**。同一窗口 `20211101_000000`，用下面的脚本导出、再走 240 px
变换，与真实缓存真值比较：

| 量 | 导出树 | 缓存真值（真实 report_v2） |
| --- | --- | --- |
| 盘面均值（[-1,1] 单位） | +0.146 | −0.200 |
| 相关系数 | — | 0.16 |

差 0.35 来自三处：裁剪框不同（3872 RSUN 方窗 vs 整幅 4096）、重采样路径不同
（3872→512 vs 4096→480）、off-disc 占比差约 2.5 个百分点。**结论：这份数据能让整条链路
跑起来、能用来重训，但不能用来复现已发表的指标。**

`tools/build_report_v2_substitute.py` 把它导出成 report_v2 的目录布局。**这一步是可选的**：
推理/评测只需要缓存 + 权重（见下表），只有在确实要重新训练时才需要它。

**推理所需的最小集合（已实测，2026-12）：**

| 用途 | 需要什么 |
| --- | --- |
| 单窗/批量推理（`--values` / `--json` / `--csv`） | 只需权重，**不需要任何数据集** |
| `--dataset report_v2` + 真值指标 | 权重 + `DDPM/evaluation/out/cache/` |
| `--dataset sora_export` | 需 `sora_export/` |
| 重新训练 | 需完整 `dataset_report_v2`，或下面的替代树 |

权重都在位且可加载（57 个 `.pt` 全部 `torch.load` 通过，0 损坏）：

| 权重 | 路径 | 用途 |
| --- | --- | --- |
| PINN | `solar_dataset/pinn_lc/out/amortized_v3.pt` | 光变 → 黑子参数 |
| Spot U-Net | `unet_delivery/evaluation/out/spot_unet.pt` | SR 的渲染器 |
| 像素 DDPM | `SunspotsReconstruct_DDPM/DDPM/evaluation/out/ddpm.pt` | SR-DDPM 的渲染器 |
| 其它对照 | `DDPM/evaluation/out/v2_*.pt`、`last_epoch/*` | 消融/对比 |

```powershell
# 2021-11..2022-12：直接用 04_lowres_images 的 512×512 .npy
python tools\build_report_v2_substitute.py --out E:\project_2026\solar_dataset\report_v2_sub `
    --split training --date-from 20211101 --date-to 20221231
# 2023-2024：.npy 缺失，但 4096 FITS 在 03_preprocessed_fits/validate（715 帧）
python tools\build_report_v2_substitute.py --out E:\project_2026\solar_dataset\report_v2_sub `
    --split validation --date-from 20231201 --date-to 20241231
$env:SUNSPOT_DATA_ROOT = "E:\project_2026\solar_dataset\report_v2_sub"
python -m SunspotsReconstruct_DDPM --dataset report_v2 --split validation --window 0
```

脚本说明：

- **步长 24 h，不是 12 h。** `04_lowres_images` / `03_preprocessed_fits` 只有每天 00:00 一帧
  （实测 3198 帧里 12:00 的为 0 帧），report_v2 是 12 h（`spot_params_tokens.csv` 2256 行里
  1128 行 12:00）。16 帧窗口跨 15 天而不是 7.5 天。
- **`--norm self`（默认）** 按本数据集自身的光变序列重算 `mean`/`std`（上游对自有数据就是这么
  做的），图像不会饱和；`--norm report_v2` 沿用 checkpoint 常量，flux 通道口径与训练一致，
  但图像会被压黑。
- **默认只保留 spot token 齐全的窗口**（`spot_params_tokens.csv` 只覆盖 2021-11..2024-12），
  否则 `SunObservationDataset` 会静默丢掉整个序列。

另外 `solar_lightcurve_dataset_2/05_preprocessed_image` 虽然覆盖 2013–2026，但它是
**带临边昏暗、归一化到 [0, 1.5]**（p50 ≈ 0.666），和渲染器的目标域不是同一个量，
**不能**直接替代。

其它原样保留的行为（与 `SunspotsReconstruct` 相同，不是 bug）：

- `amp_out_of_domain = 25/30`：2024 峰期的活跃度代理 `p99−p1` 超过 `AMP_IDENTIFIABLE`，
  此时 N 与面积是**下界**不是精确值。
- `sora_export`（2017–2020）与 `dataset_report_v2`（2021–2024）的 z-score 口径不同，
  混用会让面积差一个量级；`sr_config.PRESETS` 的 `reference` 区分了这件事（0.0 vs 1.0）。

## 9. 别做的事

- **别改副本里的上游文件。** `DDPM/`、`solar_dataset/pinn_lc/`、`spot_count/`、`sora_bridge/`
  是逐字节副本，改了就失去"与参考工程可比"这个前提。要改行为，改 `sr_*.py`。
- **别把 `--mask-scale` 调离 1.0 去"提升灵敏度"或"压低重建面积"**。那只在 fig5 里作为 OOD 消融存在；
  真实结果用 2.0/4.0 就是喂给去噪器没训练过的面积；而且它**几乎压不动**重建面积
  （掩膜面积 ×0.35 → 暗像素只 −17%，见 §6.1）。要压面积用 `--seed-avg`；
  恒星侧面积撞上 token 上限时（Kepler-17）另用 `step2b_run_ddpm.py --area-div`，见 §6.1 旋钮 C。
- **别把 `--seed-avg 1` 的 `pred_px` / `min_inner` 当成"模型灵敏度"的度量**而不注明采样次数。
  单次采样和条件均值（`seed-avg 4`）差两个数量级：中位 41 → 0。两个数都不是错，但必须配对说明。
  默认已经是 `seed-avg 2`，`verify_parity` 与 §7 的 84 窗对齐是 `seed-avg 1`，两把尺子不能混。
- **别引用 `iou_upstream` / `contrast`。** 见 §5，它们是临边环指标。
- **别把 `pred_px` 大当成好。** `seed-avg 1` 时中位 53.5（`seed-avg 2` 时 17.5），
  而 `contrast_matched` 在两种口径下都是负的 —— 这正是"够黑但位置不对"的证据。
