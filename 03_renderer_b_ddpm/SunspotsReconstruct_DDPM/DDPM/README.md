# DDPM — 修 U-Net 的四步实验（`unet_delivery` 的独立副本）

本目录是 `unet_delivery` 的**副本**，原始目录未被修改。这里只做一件事：
按实测到的失败模式，逐步修那个 0.84 M 的黑子渲染 U-Net，并在最后加一个
像素空间 DDPM 作为对照。

> **为什么叫 DDPM**：第四步是像素空间扩散模型。前三步是它的前置条件 ——
> 如果扩散模型在条件表达力不足的前提下也只能学配对记忆，那换生成范式没有意义。

---

## 0. 出发点：原始模型到底错在哪（全部可复现）

原 `spot_unet.pt` 在 84 个验证窗上的诚实指标（[`ddpm_metrics.py`](evaluation/ddpm_metrics.py)）：

| 指标 | 值 | 含义 |
| --- | --- | --- |
| `iou_best` | **0.020** | 逐帧自选阈值后的 rim-free IoU |
| `contrast_matched` | **−0.001** | 同环带安静参考的对比度 |
| `pred_px` / `gt_px` | 16.3 / 139.7 | 预测到的黑子像素中位 vs 真值 |
| PSNR (disc) | 19.85 dB | |

三个可归因的缺陷：

**A. 深度不足（→ 第 3 步）**
盘内最深预测只有 −0.40，而报告阈值是 −0.60。`SmoothL1(beta=0.1)` 在
99.5 % 是安静光球的场上，最优解是条件**中位数**，而黑子是稀疏重尾事件。
`iou_best` 是尺度等变的，所以事后拉伸（k=4 把深度拉到 −1.33）不能改变它 ——
证明问题不在阈值、也不只是深度，而在"该暗的地方没暗"。

**B. 光变被压缩成一个数（→ 第 2 步）**
`make_input` 把 `flux.mean()` 广播成 240×240 常量图。实测
`20211101_000000` 的 16 个亮度值跨度 0.34–0.59，取均值丢掉曲线形状（上升、
下降、相位），网络无法区分第 0 帧和第 15 帧。

**C. 配对记忆（→ 第 1 步）**
喂**真值** spot tokens、同一份权重：训练窗 `iou_best` 0.093，未见窗只有
0.029 —— 而未见窗的真值黑子**更大**（148 px vs 61 px），本该更容易。
说明模型学的是"这组掩膜 → 这张图"的配对，而不是一个可迁移的
`掩膜 → 变暗` 映射。

---

## 1. 四步改动

每一步都是独立开关，所以能归因。

### 第 1 步 · 掩膜增广 — [`spot_augment.py`](evaluation/spot_augment.py)

在每个 epoch 之前重写 token 行（`(T,46)`：`[n_groups, (lon,lat,A)×15]`）：

| 旋钮 | 默认 | 作用 |
| --- | --- | --- |
| `--aug-shift` | **0** | 整窗刚性平移（token 单位，1.0 = 90°）。**默认关，见下** |
| `--aug-scale` | 2.0 | 每团面积 ×log-uniform[1/2, 2] |
| `--aug-drop` | **0** | 概率删掉一个团。**默认关，见下** |

**平移是整窗一次，不是逐帧一次** —— 逐帧抖动会教网络"黑子会瞬移"，
那不是我们想要的不变性。`n_groups` 不重算，因为下游只认 `A > 0`（实测：
把 slot 0 填成 `[0,3,15,999]` 掩膜逐比特不变）。

**为什么 `--aug-shift` 默认 0。** 第一版按 0.02（约 2 px）跑，`iou_best`
在**同一轮训练内单调衰减**：

| epoch | 6 | 12 | 18 | 24 |
| --- | --- | --- | --- | --- |
| `iou_best` | 0.045 | 0.033 | 0.011 | 0.008 |

原因是结构性的，不是调参问题：这个任务的本质就是**空间对应**（掩膜在哪 →
暗区在哪）。把掩膜整体平移而真值图不动，等于把唯一要学的映射拆掉，模型只能
退化成输出平均场。要保留位置增广，必须同时移动目标图 —— 现在没有做这件事。

**为什么 `--aug-drop` 默认 0。** 第一版按 0.25 跑，实测明显更差：

| | epoch 6 | epoch 12 |
| --- | --- | --- |
| `--aug-drop 0.25` | 0.0112 | 0.0056 |
| 完全不增广 | 0.0327 | 0.0443 |

被删掉的团**在真值图里仍然存在**，所以这不是增广而是**标签噪声**，而且方向恰好相反
—— 它教模型"这里有个黑子，但你不用把它画暗"，正是四步要治的欠暗问题。

**只有 `--aug-scale` 是安全的**：它改变固定位置上黑子的**面积和强度**，那是不变性
里任务真正具备的一维。实测它把 `hit`（`iou_best ≥ 0.10` 的窗数）从 16 提到 21。

### 第 2 步 · 逐帧光变 + FiLM — [`spot_unet_v2.py`](evaluation/spot_unet_v2.py)

- 通道 4 从 `flux.mean()` 改成 `flux[f]`（该帧自己的值）
- 额外一条 FiLM 通路：对整条 16 点曲线做 MLP，为**每个 ConvBlock** 输出
  `(gamma, beta)`，块内计算 `h * (1 + gamma) + beta`
- `gamma` 经 `tanh` 后乘 0.5，即 ±50 % 有界增益 —— 无界增益在这个学习率下
  前几百步就发散

### 第 3 步 · 深度损失 — `train_v2.depth_term`

```python
spot = (gt <= thr) & inner_eroded          # 只算真值黑子，不碰临边环
gap  = relu(pred - (gt + margin))          # 只罚"比真值亮"
loss += w * (gap ** 2)[spot].mean()        # 平方 → 缺口越大梯度越强
```

单向、平方。单向是因为实测的失败是**欠暗**；平方是因为稳健 L1 在半明半暗的
黑子上给不出足够的梯度。用 `inner_eroded` 是为了排除临边环：否则这一项会把
模型推向"把环压得更黑"，那正是 `frame_metrics` 的假象。

**权重必须小。** 这是实测出来的，不是猜的：

| `--depth-weight` | `pred_px`（真值 140） | `iou@thr` | `iou_best` | PSNR |
| --- | --- | --- | --- | --- |
| 0（不加） | 0.0 | 0.000 | 0.073 | 19.43 |
| **0.25** | 570 | **0.041** | 0.070 | 18.02 |
| 2.0 | 3408 | 0.034 | 0.059 | 14.85 |

w=2 会把**整个盘面**压暗（`pred_px` 是真值的 24 倍），定位反而退化。w=0.25 是
第一个让 `iou@thr` 变正的配置 —— 它是可行起点，代价是 1.4 dB 的 PSNR。
两项都是单向平方项，所以 w 不是"越大越深"，而是**过了某个点就开始压制整盘**。

### 第 4 步 · 像素空间 DDPM — [`ddpm_spot.py`](evaluation/ddpm_spot.py)

- **v-prediction**，cosine schedule，`T = 1000`，DDIM 50 步确定性采样
- 去噪器就是第 2 步那个 4 级 U-Net（架构消融才诚实），通道 5 → 6
  （多一个 `x_t`），加时间调制
- **条件用 concat，不用 cross-attention** —— 原项目的 latent 扩散失败是因为
  30×30 latent 里黑子只占 28/900 个 cell，零化它们只带来 1.6× 背景变化；
  全分辨率拼接没有稀释问题
- 时间嵌入与光变嵌入都走 `h*(1+gamma)+beta`，两路相加

扩散在这件事上唯一的**结构性**优势：它采样 `p(x|c)` 的一个**样本**而不是均值，
所以黑子可以一次采到饱和。它**不修定位** —— 这也是它排在最后的原因。

---

## 2. 数据管线 — [`data_v2.py`](evaluation/data_v2.py)

不复用 `train_spot_unet.build_split`，因为三件事都要改，而且改原函数就没法复现基线：

1. 增广需要**栅格化之前**的 token，且每 epoch 重抽（把增广烘进缓存等于换一组记忆）
2. 逐帧光变需要该帧的值而不是窗口均值
3. **内存**：186×16 样本 ×5×240×240 float32 = 3.4 GB，本机可用内存只有 ~1 GB

所以真值和掩膜走磁盘 memmap（`float16`），token 存内存（547 KB）。

**光栅化**：[`spot_raster.py`](evaluation/spot_raster.py) 用可分离高斯
（`exp(-(dx²+dy²)/2σ²) = exp(-dx²/2σ²)·exp(-dy²/2σ²)`）复刻
`build_spot_mask`，**数值等价**（最大绝对误差 2.4e-7，非零单元数一致），
快 2.5×。每 epoch 重抽增广因此只要 ~5 s。

**批顺序**：按窗口洗牌（一个窗口的 16 帧连续取），这样每窗每 epoch 只光栅化一次。
打乱到样本级会让 LRU 命中率归零，每 epoch 白烧 5.6 s。

### 两个看起来有用、实际上无效的"参数"

改条件通路时最容易踩这两个坑，所以单独列出来（都实测过）：

**`gain` 在 U-Net 路径上恒等无效。** `build_spot_mask` 返回 `out * gain`，
而所有调用方紧接着 `maps /= maps.max()`，两处严格相消：
`(out·g)/max(out·g) ≡ out/max(out)`。实测 `gain=1` vs `gain=20`，掩膜最大差
1.2e-6、非零单元数完全相同（1756 vs 1756）、**模型输出最大差 2.0e-6**
（相对输出动态范围 1.24，即 1.6e-6）。
⚠️ 但这个结论**只对 U-Net 成立**：原扩散路径是把掩膜**加到** latent 上、没有
`/max()`，那里 `gain` 是真旋钮。

**token 第 0 格 `n_groups` 从未被读取。** `build_spot_mask` 的循环是
`base = 1 + 3*g`，永远从索引 1 开始，占用判据是 `area > 0`。
实测把 slot 0 填成 `[0, 3, 15, 999]`，掩膜**逐比特不变**；作为对照，
改一个真参数（area 0.8 → 1.5）掩膜立刻变（非零单元 1756 → 224）。
想"多画两个黑子"要改 `area`，改 `n_groups` 什么都不会发生，也不报错。

---

## 3. 指标 — [`ddpm_metrics.py`](evaluation/ddpm_metrics.py)

三套口径，只有后两套能引用：

| 名字 | 掩膜 | 能不能引用 |
| --- | --- | --- |
| `iou` / `contrast`（上游 `spot_metrics`） | `fill_holes(gt > -0.98)`，**含临边环** | **不能**。临边环是回归唯一能稳定压暗的东西，它量的是环 |
| `iou@thr` | rim-free（腐蚀 8 px） | 能，但恒为 0 |
| **`iou_best`** | rim-free，阈值逐帧从预测自身分位数取 | **主指标**，把"位置错"和"位置对但太浅"分开 |
| **`contrast_matched`** | rim-free + 同环带安静参考 | **主指标**，没有临边环也没有 CLV 梯度 |

`corr_flat` 要配 null 读：每帧共享残余方位图案，任意预测与**别的日期**的真值
也能相关到 r ≈ 0.3。只有 `corr_flat − corr_null` 是定位证据。

评分单位是**一个窗口**，取真值 rim-free 黑子像素最多的那一帧 —— 与
`SunspotsReconstruct.viz_30` 完全一致，所以两边的数字可以对齐。

---

## 4. 怎么跑

```powershell
# 先看数据是否就位
python evaluation\eval_variants.py --help

# 全流程（五段，顺序执行；日志在 evaluation/out/run_all.stdout.log）
python evaluation\run_all.py --epochs 30 --ddpm-epochs 32

# 单段
python evaluation\train_v2.py --augment --film --depth-weight 2.0 --tag myrun
python evaluation\train_ddpm.py --augment --epochs 32 --tag ddpm

# 任意 checkpoint 用同一套指标评分
python evaluation\eval_variants.py --ckpt evaluation\out\v2_aug_film.pt

# 四张对比图 + 结果表
python evaluation\viz_compare.py
python evaluation\make_results.py

# 与 SunspotsReconstruct 同版图的五张图（fig1–fig5），两个窗口集各一套
python evaluation\ddpm_gallery.py --set figures30_s2 --device cuda
python evaluation\ddpm_gallery.py --set figures15_rising_s2 --device cuda
```

⚠️ **`viz_compare.py` 必须在训练全部结束后再跑。** 它会自动收录 `out/` 下所有
存在的 checkpoint，而 `train_v2` / `train_ddpm` 每次验证发现更好的结果就会**重写**
同名文件。`torch.load` 读到半截文件不会抛异常，而是**段错误**
（实测 exit code `3221225477` = `0xC0000005`）。如果确实要在训练期间调试绘图，
用 `--only v2_plain,v2_aug` 限定到已训练完的变体。

数据根目录不再写死盘符：优先读 `SUNSPOT_DATA_ROOT`，否则从代码位置向上搜索
`sunspot_Sora/sunspot-with-sora-reproduce/dataset_report_v2` 或项目根的
`dataset_report_v2`。缓存写到 `evaluation/out/cache/`（~500 MB，首次 ~100 s 生成，
之后复用）；本副本已带 `validation`（84 窗），父工程 `DDPM/` 还带 `training`（186 窗），
所以不接原始数据集也能直接评测。

**解释器**：`E:\Anaconda\envs\opensora12\python.exe`（torch 2.2.2+cu121）。
本机 GPU 是 RTX 4060 Laptop，8 GiB / 6.9 GiB 空闲；`--batch 16` 的 U-Net
一 epoch ≈ 33 s（FiLM 版本 ≈ 35 s），DDPM（batch 8）≈ 34 s。

> **内存是真限制。** 本机 15.7 GiB RAM，空闲时常只剩 1–3 GiB。第一次跑到
> `v2_aug_film` 中途时，我并行跑了一个 CPU 推理任务，训练进程直接死于
> `numpy._exceptions._ArrayMemoryError`（要 35.2 MiB 分配不出来）。所以：
> **训练期间不要跑 `viz_compare.py`**，`--batch` 不要超过 16。

---

## 5. 结果

见 [RESULTS.md](RESULTS.md)：7 个变体在 84 个验证窗上的完整对照、逐 epoch 曲线，
以及 `evaluation/figures/` 下的四张图。结论摘要：

| 改动 | `hit`（`iou_best`≥0.10 的窗） | `iou_best` | `iou@thr` | 判定 |
| --- | --- | --- | --- | --- |
| baseline v1（交付权重，150 ep） | 4 / 84 | 0.020 | 0.009 | 参照 |
| 逐帧光变（30 ep） | **16** | 0.060 | 0.000 | ✅ 最大单项收益（4×） |
| ＋ 面积增广（第 1 步） | **21** | **0.073** | 0.000 | ✅ 最好的定位 |
| ＋ FiLM（第 2 步） | 11 | 0.050 | 0.000 | ❌ 更差 |
| ＋ 深度损失 ×2（第 3 步） | 10 | 0.059 | 0.034 | ❌ `pred_px` 3408，压暗整盘 |
| ＋ 深度损失 ×0.25 | 19 | 0.070 | **0.041** | ⚠️ 唯一跨过 −0.60 的可用配置 |
| 像素 DDPM（第 4 步） | 1 | 0.017 | 0.010 | ❌ 同预算下最差 |

**三条推翻了动手前的预期：**

1. **最有效的不是四步里的任何一步，而是我顺手改的那件事** —— 把
   `flux.mean()` 换成逐帧值。它单独就拿到 4× 的命中率提升。
2. **FiLM 反而更差**（21 → 11 `hit`）。给曲线一条作用于每层增益的显式通路，
   在 30 epoch / 186 窗的预算下更像是扰乱了本来靠掩膜通道学到的映射。
   没有"更多算力下会反超"的证据之前，不要假设 FiLM 有用。
3. **扩散在同等预算下最差**（1/84）。32 epoch 后 `v-mse` 才从 0.124 降到 0.034，
   远未收敛。这**不是**"扩散不行"的证据，只说明监督回归在这个数据量下的
   样本效率高得多。要公平比较，扩散至少需要几倍训练量。

**以及一条所有变体都没解决的问题：** 除深度损失外，所有变体的
`pred_px == 0` —— 定位可以改善（4 → 21 个窗），但**没有任何模型能稳定产出
低于 −0.60 的像素**。这是原项目的核心缺陷，四步只补齐了前一半。
深度损失 ×0.25 是第一个真正跨过阈值的配置（`iou@thr` 0.041），
代价是 PSNR 19.4 → 18.0 和 `pred_px` 570（真值 140）的过度压暗。

---

## 6. 可与 `SunspotsReconstruct` 直接对照的图集 — [`ddpm_gallery.py`](evaluation/ddpm_gallery.py)

`SunspotsReconstruct/out/figures30_s2` 与 `.../figures15_rising_s2` 各是五张图
（`fig1` 光变、`fig2` 光变→图像、`fig3` 反演参数、`fig4` 诊断、`fig5` `mask_scale`
消融），画的是 U-Net 交付权重。`ddpm_gallery.py` 用**同一套绘图函数、同一批窗、
同一个 `mask_scale=2`** 再画一遍，只是把渲染器换成 DDPM 项目自己的权重，
于是两份图集可以逐张直接对比。

**没有重写任何绘图逻辑。** 窗列表从参考目录的 `summary*.json` 读出（所以日期
完全一致），fig1–fig4 交给 `viz_30` 的函数，fig5 交给 `sens_sweep._render` /
`_score` / `_figure`。只改两处：

- **渲染器**：`sr_unet.SpotRenderer` 的子类，只覆盖 `__init__` 换成
  `spot_unet_v2` 的权重。`build_spot_mask`、`RIM_ERODE`、`frame_spots`、
  `corr_flat`、`load_gt`、`compare` 全部继承 —— 测量代码与参考图集完全相同。
- **逐帧光变**：`train_spot_unet.make_input` 往通道 4 里灌的是 `flux.mean()`，
  正是第 2 步修掉的那个缺陷。DDPM 的权重是按逐帧值训练的，这里用
  `_FluxShim` 只替换这一个调用（实测换成均值后输出差 0.114，量程 1.04，
  不是可以忽略的差异）。

| 目录 | 内容 |
| --- | --- |
| `evaluation/figures/figures30_s2__ddpm_v2_aug/` | 峰期 30 窗：fig1–fig5 + `summary30.csv/json` |
| `evaluation/figures/figures15_rising_s2__ddpm_v2_aug/` | 第 25 周上升段 15 窗：fig1–fig5 + `summary15.csv/json` |

`--ckpt` 可换成任意 v2 checkpoint（`--set` 换了就换窗口集）。注意
`baseline_v1.pt` 是 v1 的三通道头，`spot_unet_v2.load` 读不了它 —— 要用它作图
仍走 `viz_compare.py`。

链跑完 30 窗约 96 s，15 窗约 90 s（含图），瓶颈是 PINN 的 200 epoch
refine，不是渲染器。

**同窗同口径对照**（`summary30/15.json` 的 `*_mean`，`iou_best` 的候选百分位
两边都是 `0.5/1/2/5/10/20`，连代表帧的选法也一样 —— 取 GT 黑子像素最多的那帧）：

| 指标 | 峰期 30 窗 U-Net | 峰期 30 窗 DDPM | 上升段 15 窗 U-Net | 上升段 15 窗 DDPM |
| --- | --- | --- | --- | --- |
| `iou_best` | **0.017** | 0.011 | 0.0025 | **0.0029** |
| `contrast_matched` | **+0.009** | +0.001 | −0.0017 | **−0.0008** |
| `corr_flat` | 0.248 | 0.107 | 0.356 | 0.121 |
| `corr_flat − corr_null` | +0.014 | +0.010 | +0.0003 | −0.002 |
| `pred_px` 中位 | **18.5** | 0 | 0 | 0 |

**这张表和 §5 的 0.073 必须一起读。** §5 的 `iou_best` 0.073 是 84 个验证窗的
均值，这 30 个峰期窗是其中一个子集，其均值只有 0.011 —— 而 baseline 在这 30 窗
上是 0.017，在 84 窗上是 0.020（几乎持平）。也就是说 **v2_aug 的相对优势集中在
安静窗上，在最活跃、黑子最大的那批窗上反而低于交付权重**。§5 里那条
"hit 4 → 21" 的结论方向没错，但不能据此说它在峰期更好。

（顺带一提，`corr_flat` 两边差了一倍多，但这是共享的方位向残差结构不同造成的；
`corr_flat − corr_null` 才是可比的量，那边差 0.004，几乎打平。）

---

## 7. 文件

```
DDPM/
├── README.md                 本文件
├── RESULTS.md                7 个变体的完整对照 + 逐 epoch 曲线
├── env.sh                    上游遗留（数据根目录已改到 ddpm_paths.py）
├── spot_params/              黑子 token CSV（1 MB）
├── docs/                     上游交接文档（未修改）
│   ├── README_unet_delivery.md      原 README（保留：四个闸门仍成立）
│   ├── PROJECT_HANDOFF.md
│   ├── SPOT_COND_IMPLEMENTATION.md
│   ├── SPOT_MASK_GEOMETRY_FINDINGS.md
│   └── SPOT_REPRODUCTION_FINAL.md
├── origin_opensora/          上游 Open-Sora 骨架（未修改）
└── evaluation/
    ├── train_spot_unet.py    ★ 未修改 —— 基线复现器
    ├── infer_spot_unet.py    ★ 未修改
    ├── load_spot_unet.py     ★ 未修改（load_any 处理 3 通道头）
    ├── spot_metrics.py       ★ 未修改（含临边环，仅用于复现旧数字）
    ├── ddpm_paths.py         路径解析（数据根目录、缓存、输出）
    ├── ddpm_metrics.py       诚实指标：rim-free / 同环带 / iou_best
    ├── spot_augment.py       第 1 步
    ├── spot_raster.py        可分离高斯，数值等价于 build_spot_mask
    ├── data_v2.py            memmap 缓存 + 逐帧光变 + 每 epoch 增广
    ├── spot_unet_v2.py       第 2 步：FiLM + 逐帧光变
    ├── train_v2.py           第 1/2/3 步的训练器（三个独立开关）
    ├── ddpm_spot.py          第 4 步：像素空间 DDPM
    ├── train_ddpm.py         它的训练器
    ├── eval_variants.py      统一评分（v1 / v2 / ddpm 都走这里）
    ├── viz_compare.py        四张对比图
    ├── ddpm_gallery.py       ★ 与 SunspotsReconstruct 同版图的五张图（借用它的绘图函数）
    ├── run_all.py            五段顺序执行
    ├── make_results.py       从 results/*.json 生成 RESULTS.md
    ├── out/                  checkpoint + 缓存（cache/ 可删，会重建）
    │   ├── spot_unet.pt            交付的原始 checkpoint（继承脚本的默认 --ckpt）
    │   ├── baseline_v1.pt          = 上一行的逐字节副本，ladder 里按这个名字引用
    │   ├── v2_plain.pt             逐帧光变
    │   ├── v2_aug.pt               ＋ 面积增广           ← 最好的定位
    │   ├── v2_aug_film.pt          ＋ FiLM
    │   ├── v2_aug_film_depth.pt    ＋ 深度损失 ×2（退化）
    │   ├── v2_aug_film_depth025.pt ＋ 深度损失 ×0.25     ← 唯一跨阈值
    │   ├── ddpm.pt                 像素 DDPM
    │   ├── last_epoch/             最后一轮的权重（非最优轮，仅留档）
    │   └── cache/{training,validation}/    memmap 缓存，~500 MB
    ├── results/              每次训练的 history JSON + eval_all.json + 崩溃日志
    └── figures/
        ├── figA_side_by_side.png … figD_lightcurve.png    本项目的四张对比图
        ├── figures30_s2__ddpm_v2_aug/                     峰期 30 窗，fig1–fig5 + summary
        └── figures15_rising_s2__ddpm_v2_aug/               上升段 15 窗，fig1–fig5 + summary
```

---

## 8. 与原始目录的关系

| | `unet_delivery`（原） | `DDPM`（本目录） |
| --- | --- | --- |
| 训练脚本 | `train_spot_unet.py` | **未改**，作为基线复现器 |
| 推理/加载 | `infer_spot_unet.py` / `load_spot_unet.py` | **未改** |
| 数据管线 | `build_split` + `flux.mean()` | 新增 `data_v2.py` |
| 指标 | `spot_metrics.py`（含临边环） | 新增 `ddpm_metrics.py`，原文件保留 |
| 模型 | `SpotUNet`（5→1） | 新增 `SpotUNetV2`（FiLM）、`DDPMUNet`（6→1） |
| checkpoint | `out/spot_unet.pt` | `out/baseline_v1.pt`（= 原 `spot_unet.pt`）+ 新变体 |

原 `README` 与 `docs/` 保留不动：里面记录的四个闸门（阈值、盘外天空、
`load_any`、`mask_scale`）在本目录依然成立，本文档只补新增的部分。
