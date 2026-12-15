# 全分辨率黑子 U-Net 交接文档

> **这份文档只讲 U-Net。** 扩散模型（STDiT3 + VAE + RFLOW）是另一个交付物，
> 见 `PROJECT_HANDOFF.md` 与 `transfer_packages/`。两者任务不同、不可互换，
> 混谈会得出错误结论（见 §7）。

| | |
|---|---|
| **交付物** | `evaluation/out/spot_unet.pt`（**唯一保留的权重**） |
| **模型规模** | 843,078 参数（0.84 M），59 个张量 |
| **输入** | 黑子掩膜 3 帧 + 日面圆盘 + 光变标量 → `[B,5,240,240]` |
| **输出** | 单帧日面强度 `[B,1,240,240]`，值域 ≈ `[-1, +0.9]` |
| **训练数据** | 186 训练 / 84 验证 窗口，2021-11 ~ 2024-12 |
| **训练耗时** | 约 13 分钟 / 150 epoch（A800-80GB） |
| **核心指标** | 验证集 IoU **0.244**、黑子对比度 **+0.521**、面积比 **1.09×**（GT 阈值 −0.60） |

---

## 1. 它到底做了什么（一句话）

**给一张"黑子在哪、多大"的 2D 掩膜，画出一张 240×240 的日面图，把黑子画在正确的位置上。**

它**不是**扩散模型，**不是** Sora 的改造，**没有** VAE，**没有** 时序生成。
它就是一个 0.84 M 参数的卷积 U-Net，单次前向传播出图。

### 1.1 与扩散模型的区别（重要，别搞混）

| | 扩散模型 `0004` | **本 U-Net** |
|---|---|---|
| 参数 | 1,204 M | **0.84 M（小 1428×）** |
| 主干 | STDiT3，28 层 | 4 级卷积 U-Net |
| 输入 | 光变 16 点 + 黑子 token 752 维 | 掩膜 3×240×240 + 光变**标量** |
| 生成方式 | 50 步扩散 + VAE 解码 | 单次前向 |
| 输出 | 13 帧 | **1 帧** |
| 训练 | 26 h / 21,500 步 | **13 min / 150 epoch** |
| 黑子 IoU | ≈ 0（阈值问题，见 §6.1） | **0.244** |

> 结论：在"掩膜 → 图像"这个任务上，0.84 M 的 U-Net 比 1.2 B 的扩散模型好得多。
> 这不代表 U-Net 更好，只代表**任务被简化了**。

---

## 2. 目录与文件清单（本地还原需要哪些）

### 2.1 交付文件夹在哪

```
/root/autodl-tmp/Prog/
├── Sunspots_Sora/         原项目（扩散模型 + 全部历史实验）
|`-- unet_delivery/        ★ 本交付物，自包含，可直接拷走
```

`unet_delivery/` 与 `Sunspots_Sora/` **同级**，不依赖原项目任何文件
（数据集除外，见 §2.2）。整目录 **9.1 MB**。

### 2.2 交付文件夹内部结构

```
unet_delivery/
├── README.md                     ★ 本文件
├── env.sh                        ★ 自定位环境脚本（source 即用）
├── evaluation/
│   ├── out/spot_unet.pt          ★ 权重 3.4 MB（唯一权重）
│   ├── train_spot_unet.py        ★ 训练 + 模型定义 + build_split/make_input
│   ├── load_spot_unet.py         ★ 权重加载器（只依赖 torch，必须用它，见 §4.1）
│   ├── spot_metrics.py           ★ 单帧黑子指标（轻量，不拉扩散栈）
│   ├── infer_spot_unet.py        ★ 单窗口/任意输入推理 CLI（见 §4.3）
│   ├── eval_spot_unet_final.py   ★ 阈值扫描 + 出图
│   ├── viz_best_spot_model.py    ★ 最终对比图（含天空修正）
│   ├── viz_compare_variants.py     多模型横向对比
│   ├── viz_spot_unet.py            预测对比图
│   ├── common.py                   绘图/PSNR 辅助
│   ├── data/spot_unet_final.json   ★ 评估结果（逐窗口）
│   ├── data/spot_unet_results.json ★ 训练后指标
│   └── figures/*.png             ★ 效果图（best / final / compare）
├── local_inference_out/            本地推理输出（§4.3 生成，可删）
├── origin_opensora/opensora/      数据加载 + 掩膜几何（0.9 MB）
├── spot_params/spot_params_tokens.csv ★ 黑子 token 表（0.9 MB）
├── SPOT_REPRODUCTION_FINAL.md      黑子重现的完整结论与踩坑记录
├── SPOT_MASK_GEOMETRY_FINDINGS.md  几何标定（已修正版）
├── SHA256SUMS                      全文件校验和（**原始交付记录**，勿覆盖）
└── SHA256SUMS.local_run             本地复跑后的差异记录（`infer_spot_unet.py` 等）
```

**能带的都带了，唯一缺的是数据集**（491 MB，见 §2.3）。

> `SHA256SUMS` 记录的是**交付时的原样**，故意不更新。本地跑过
> `eval_spot_unet_final.py` 之后会有 6 个文件与它不一致（README、`spot_unet_final.json`、
> 4 张 PNG），这属于正常现象：
> * `spot_unet_final.json` 里只变了 `checkpoint` 的绝对路径，**所有指标逐位相同**；
> * 4 张图字节不同是因为 v2/v3/v4 权重已从交付里删掉，出图脚本"文件存在才画该列"，
>   于是列数变少、版式随之改变。数据本身是确定性的。
>
> 差异与新增的完整清单见 `SHA256SUMS.local_run`。

### 2.3 唯一需要你自备的：数据集（491 MB，未打包）

| 内容 | 是否已带 | 说明 |
|---|---|---|
| 权重 `spot_unet.pt` | ✅ | 3.4 MB |
| 全部代码 | ✅ | 加载 / 推理 / 训练 / 评估 / 出图 |
| 掩膜几何 + 数据加载器 | ✅ | `origin_opensora/`，0.9 MB |
| 黑子 token 表 | ✅ | 0.9 MB，2256 帧 × 46 token |
| 评估结果 JSON + 效果图 | ✅ | 逐窗口指标 |
| **数据集 `dataset_report_v2/`** | ❌ | **491 MB，需自备** |

数据目录布局（`build_split` 硬依赖这个结构）：

```
dataset_report_v2/
├── training/figure/360p/L16-S8/     # 每窗口一个子目录，内含 16 张 240×240 PNG
├── training/brightness/L16-S8/      # 每窗口一个 16 点光变曲线
├── validation/figure/360p/L16-S8/
└── validation/brightness/L16-S8/
```

期望：**186 训练 / 84 验证** 窗口，共 2256 帧。

### 2.4 已清理（不用找了）

2026-11-20 清理，**共释放 14 G**：

| 删除项 | 体积 | 原因 |
|---|---|---|
| `outputs/0001-Sunspot_STDiT3-XL-2/` | 14 G | 失败的 2D 条件扩散实验（step 500/3000，已证无效） |
| `evaluation/out/spot_unet_v2/v3/v4.pt` | 各 3.4 MB | 效果均不如 v1（见 §6.2） |
| `evaluation/out/spot_unet_gtmask.pt` | 3.4 MB | oracle 上界诊断模型，不能用于推理 |
| `evaluation/data/samples/final_seed0_buggy/` | 131 MB | 已知 bug 的采样产物 |
| `wandb/`（顶层） | 51 MB | 离线日志，各 run 目录内仍有副本 |
| 所有 `__pycache__/` | — | 可再生 |

> ⚠️ **`spot_unet_v2.pt` 已删除**。文档中仍会出现 v2 的指标（用于说明取舍），
> 但那些数字**无法再用现有权重复现**，需要重新训练。

---

## 3. 环境

```bash
conda activate sunspot          # Python 3.10.22
# torch 2.2.2+cu121 / torchvision 0.17.2+cu121
# numpy 1.26.4, scipy, matplotlib  ← U-Net 只需要这些
```

**U-Net 不依赖 colossalai / flash_attn / xformers / diffusers / mmengine。**
那些只给扩散模型用。实测跑通 U-Net 只需：`torch numpy scipy matplotlib`。

> `opensora` 包（1.1 MB）已随交付包一起提供，它只用于 `SunObservationDataset`
> 读图和 `build_spot_mask` 算几何，不会加载任何模型。

```bash
source Sunspots_Sora/env.sh     # 会 cd 到 sunspot-with-sora/
```

---

## 4. 怎么用（四条命令）

### 4.1 加载权重（**必须用 `load_any`**）

这个权重是 **3 通道输出头**（`out.weight` 形状 `(3,32,1,1)`，
`base_val` 形状 `(1,3,1,1)`）。而 `train_spot_unet.SpotUNet` 现在是单通道，
直接 `load_state_dict` 会报：

```
RuntimeError: size mismatch for base_val: copying a param with shape
torch.Size([1, 3, 1, 1]) from checkpoint, the shape in current model is
torch.Size([1, 1, 1, 1]).
```

正确做法：

```python
import sys; sys.path.insert(0, "Sunspots_Sora/evaluation")
from load_spot_unet import load_any, fix_offdisc

model = load_any("Sunspots_Sora/evaluation/out/spot_unet.pt")   # 已 .eval()
```

`load_any` 内部会重建 3 通道头、加载权重、把 3 个通道**平均**成 1 通道。
平均是精确的：3 个通道训练目标相同，实测差异 < 0.15，看 §6.3。

### 4.2 推理 + 天空修正

```python
import numpy as np, torch, sys, os
sys.path.insert(0, "Sunspots_Sora/evaluation")
from train_spot_unet import RES, build_split, disc_mask, make_input
from load_spot_unet import load_any, fix_offdisc

# 数据（需要 env.sh 里的 SUNSPOT_DATA_ROOT / SUNSPOT_SPOT_CSV）
root = os.environ["SUNSPOT_DATA_ROOT"]; csv = os.environ["SUNSPOT_SPOT_CSV"]
X, F, Y, names = build_split(root, "validation", csv, 16, RES)   # X=掩膜, F=光变, Y=真值

dm = disc_mask(RES)
model = load_any("Sunspots_Sora/evaluation/out/spot_unet.pt")

k, f = 0, 0
xi = torch.from_numpy(make_input(X[k], F[k], f, dm)[None]).cuda()
with torch.no_grad():
    pred = model(xi).cpu().numpy()[0, 0]

pred = fix_offdisc(pred, dm == 0)      # ★ 必须做，否则天空是灰的（见 §6.4）
```

### 4.3 单窗口推理（`infer_spot_unet.py`，命令行）

§4.2 的片段是给写代码用的；`evaluation/infer_spot_unet.py` 是它的**可执行版本**，
上面的两种注意事项（`load_any`、`fix_offdisc`）都已经内置。它支持三种输入：

```bash
source env.sh

# A. 数据集里的某个窗口（索引或目录名，--frames 可只取几帧）
python evaluation/infer_spot_unet.py --split validation --window 0
python evaluation/infer_spot_unet.py --split validation --window 20240711_120000 \
    --frames 0,4,8,12

# B. 任意黑子配置（不需要数据集）：{"flux": [16 个数], "groups": [[lon,lat,area], ...]}
python evaluation/infer_spot_unet.py --prompt-json prompt.json --prompt-name demo

# C. 直接喂 token（16×46 或 752 维），flux 单独给 16 个数
python evaluation/infer_spot_unet.py --tokens-npy tokens.npy \
    --flux 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
```

`groups` 里用的是 **token 空间**的数值，和 `spot_params/spot_params_tokens.csv` 一致：
`lon_n = lon/90`、`lat_n = lat/90`、`area_n = sqrt(A)/sqrt(p99_A_spot_msh)`
（`p99 = 1191.4254365671309`）。`area_n > 0` 同时充当"该槽位有黑子"的标志。
`n_groups` 字段可省略 —— `build_spot_mask` 不读它，只有扩散模型读。

每个窗口输出到 `local_inference_out/<name>/`：

| 文件 | 内容 |
| --- | --- |
| `sample.npz` | `gt`（合成输入时无）、`pred`（已修天空）、`pred_raw`、`input_maps`、`flux`、`disc` |
| `panel.png` | 真值 / 预测 / 输入掩膜 / 叠加（合成输入时为三列） |
| `metrics.json` | 逐帧 IoU、contrast、GT 面积、盘面 PSNR + 输入参数 |

`sample.npz` 的字段名刻意和扩散工程
`sunspot_Sora/transfer_unpacked/evaluation/collect_samples.py` 产出的
`evaluation/samples/<tag>/<window>/sample.npz` 保持一致，方便两个模型的样本放在一起比较。
注意 `fig_analysis.py` / `make_tables.py` 属于**扩散工程**，不在这份交付里。

> **指标一律在 `pred_raw` 上算。** `fix_offdisc` 只改盘外像素，改不了 IoU / contrast /
> 覆盖率，但它会把全图 MAE 和天空值改掉（§6.4）。
>
> **阈值默认 −0.60**，且预测与真值必须用同一个阈值，否则会把能用的模型判成死的（§6.1）。

实测（验证集窗口 43 = `20240711_120000`，取 4 帧）：IoU 0.691 / 0.707 / **0.021** / 0.736。
第 8 帧单独塌掉，说明指标必须逐帧看、不能只看均值。
验证集窗口 0（`20240103_000000`，00:00 UTC）是一个暗场离群样本：真值盘面均值 −0.347，
预测 +0.085，IoU 只有 0.163，低于验证集均值 0.244。挑窗口做演示时别默认用 0。

### 4.4 评估 / 出图

```bash
cd unet_delivery            # 交付文件夹
source env.sh               # 自定位，无需改任何路径
# 若数据集不在 ./dataset_report_v2：export SUNSPOT_DATA_ROOT=/your/path 后再 source

# 阈值扫描 + 逐窗口指标 + 出图
python evaluation/eval_spot_unet_final.py
#   -> evaluation/figures/fig_spot_unet_final.png
#   -> evaluation/data/spot_unet_final.json

# 最终对比图（含天空修正前后）
python evaluation/viz_best_spot_model.py --rows 5
#   -> evaluation/figures/fig_spot_unet_best.png
```

**实测输出**（可用来校验你的环境是否一致）：

```
       thr   GT px     IoU  contrast  GT covered  area pred/GT  disc bias
     -0.98      73   0.001    -0.016          1%          2.26     +0.081
     -0.90     162   0.118    +0.484         41%          1.26     +0.019
     -0.75     309   0.199    +0.525         47%          1.20     +0.019
     -0.60     431   0.244    +0.521         49%          1.09     +0.019
     -0.50     615   0.253    +0.458         44%          0.93     +0.019
```

> 数字对不上就说明数据或 `spot_mask.py` 版本不一致，先查 `env.sh` 的路径。

---

## 5. 模型结构与损失

### 5.1 输入 5 通道（`make_input`）

```python
fr = [maps[f-2], maps[f], maps[f+2]]      # 3 帧黑子掩膜（夹住当前帧）
fl = np.full((240,240), flux.mean())      # 光变曲线均值，广播成常数图
return np.stack([*fr, dmask, fl])         # -> [5,240,240]
```

- 掩膜来自 `build_spot_mask()`：CSV 的 `(lon,lat,A)` → 高斯斑 → 像素图
- 第 4 通道是日面圆盘（半径 `0.476 × 240`），告诉网络边界在哪
- 第 5 通道是光变标量 —— **这是一个已知缺陷，见 §6.5**

### 5.2 网络

```
e1 = ConvBlock(5 → 32)                  # 240×240
e2 = ConvBlock(32 → 64)                 # 120×120
e3 = ConvBlock(64 → 128)                #  60×60
b  = ConvBlock(128 → 128)               #  30×30
d3 = ConvBlock(256 → 64)                #  60×60
d2 = ConvBlock(128 → 32)                # 120×120
d1 = ConvBlock(64 → 32)                 # 240×240
out = base_val + Conv2d(32 → 1, 1×1)
```

`ConvBlock = Conv2d → GroupNorm(8) → SiLU → Conv2d → GroupNorm(8) → SiLU`。
`base_val` 是可学习的全局基线，让网络只学细节。

### 5.3 损失

```python
w  = spot_weight   if 掩膜>0  else 1.0        # 黑子区权重 20
w  = offdisc_weight if 盘外                    # 盘外权重 3
l1 = mean(w * SmoothL1(pred, gt, beta=0.1))   # 平滑 L1，不是纯 L1
lg = L1(有限差分)                              # 保边（临边 + 黑子边缘）
loss = l1 + 0.5*lg + bias_weight*|盘内均值差|  # bias_weight=5
```

三个参数的动机（都是实测出来的）：

| 参数 | 值 | 为什么 |
|---|---|---|
| `--spot-weight` | 20 | 黑子只占盘内 0.46% 像素，不加权就被背景淹没 |
| `--offdisc-weight` | 3 | 否则盘外天空无监督，模型漂到 −0.750（见 §6.4） |
| `--bias-weight` | 5 | 纯 L1 在 99.5% 安静光球上偏向中位数，会抹平黑子 |

### 5.4 训练

```bash
python ../evaluation/train_spot_unet.py \
    --epochs 150 --batch 12 --lr 5e-4 --base 32 \
    --spot-weight 20 --offdisc-weight 3 --bias-weight 5 \
    --ckpt ../evaluation/out/spot_unet.pt
```

`--resume <ckpt>` 只加载形状兼容的张量（旧 3 通道权重仍能贡献主干）。

---

## 6. 关键发现与已知缺陷（**接手前必读**）

### 6.1 阈值 −0.98 曾把一个能用的模型判成"完全失败"

这是本任务最大的坑。同一份权重，只改评估阈值：

| GT 阈值 | GT 黑子像素 | IoU | contrast |
|---|---|---|---|
| −0.5 | 615 | 0.233 | +0.416 |
| **−0.6** | **431** | **0.244** | **+0.521** |
| −0.75 | 309 | 0.199 | +0.525 |
| −0.9 | 162 | 0.118 | +0.484 |
| **−0.98** | **73** | **0.001** | **−0.016** |

`−0.98` 只抓到最深的 73 个像素。预测掩膜有数百像素，并集爆炸 → IoU ≡ 0。
**这个阈值让数轮本已有效的训练被误判为失败。**

> **规则：报告黑子指标时用 −0.60，且预测阈值必须等于 GT 阈值。**

### 6.2 四个版本，v1 最好

| 模型 | IoU@−0.6 | 覆盖 | 面积比 | contrast | 盘外天空 |
|---|---|---|---|---|---|
| **v1（保留）** | **0.244** | **49%** | **1.09×** | **+0.521** | −0.750 → 修 |
| v2（已删） | 0.237 | 47% | 0.83× | +0.496 | −1.000 ✅ |
| v3（已删） | 0.221 | 45% | 0.73× | +0.480 | −1.000 ✅ |
| v4（已删） | 0.237 | 42% | 0.52× | +0.439 | −1.000 ✅ |

- **v3**：加大 `spot-weight` 到 60 → 过拟合（loss 在 epoch 104 后从 0.065 回升到 0.080）
- **v4**：把掩膜面积放大到物理正确的 1.09×（`--mask-scale 10`）→ 反而变差，
  说明模型本来就在靠"放大"这个任务隐式补偿
- **v1+v2 平均**：MAE 降到 0.2128，但 IoU 降到 0.232–0.240，**不采用**

### 6.3 v1 是 3 通道头

训练时用了 3 通道输出（3 个通道都对齐同一个灰度目标），结果是三个通道几乎相同：

```
ch0 mean=-0.1879  ch1 mean=-0.1873  ch2 mean=-0.1751
ch0-ch1 最大差 = 0.03887
ch0-ch2 最大差 = 0.15068
```

所以平均成 1 通道是安全的，但**不能**裸 `load_state_dict`。用 `load_any()`。

### 6.4 v1 唯一的真实缺陷：盘外天空亮了 0.25

| 量 | 真值 | v1 | v2 |
|---|---|---|---|
| 盘内均值 | −0.081 | **−0.054**（正常） | −0.067 |
| **盘外均值** | **−1.000** | **−0.750** ❌ | −1.000 ✅ |

这不是"盘内偏亮"，而是**天空是灰的**。原因：旧损失的 `disc_mask` 把盘外梯度
清零，天空完全自由，模型漂走了。

**修复**：盘外区域在推理时已知（只由半径 `0.476·H` 决定），直接置 −1.0：

```python
pred = fix_offdisc(pred, dm == 0)   # 不改动任何盘内像素
```

IoU / contrast / 覆盖率**完全不变**，只是天空变黑。

### 6.5 光变曲线实际上没被利用 ⚠️

`make_input` 把 16 点光变曲线压成**一个标量** `flux.mean()`，再广播成常数图：

```
原始 16 点: [0.409, 0.369, 0.281, 0.156, 0.018, ...]  范围 [-0.265, +0.409]
        ↓ flux.mean()
一个标量: +0.0301
        ↓ np.full
240×240 的常数图
```

实测（v2 权重）：

| 测试 | 输出最大变化 |
|---|---|
| 光变通道置零 | 1.07 ~ 1.28（分布外，不可信） |
| **换成另一个窗口的真实光变值** | **0.085** |

**结论：模型只把光变当成粗略的全局亮度旋钮，16 帧时序信息完全丢失。**

因此本模型**不能**支持任何关于"光变曲线 → 日面演化"的结论。它就是一个
**掩膜 → 图像**的翻译器。若要真正建模时序，需要改成：

- 1D CNN / MLP 编码 16 点 → 向量
- 用 **FiLM**（逐层 `γ,β` 调制）注入 U-Net 各层

工作量约半天，尚未实现。

### 6.6 输入掩膜面积只有真实暗区的 0.11×

实测 `area_scale=1.0` 时，光栅化掩膜总面积只有真实暗区的 **0.11×（小约 7 倍）**，
而覆盖率只有 **1%**。但模型仍能达到 49% 覆盖 —— 说明它在靠先验补偿。
把面积调对（v4）反而更差，这条路已放弃，但**这是理解模型行为的必要背景**。

### 6.7 其他已验证事实

| 事实 | 数值 |
|---|---|
| CSV 群点 → 最近真实暗像素 | 中位 **6.4 px**（打乱对照 12.2 px，**0.52×**，有信息） |
| 日面半径 | **0.476 × H**（实测 114.30/240，不是文档旧值 0.46） |
| 投影公式 x 轴 | **必须取负**：`cx = c - R·cos(lat)·sin(lon)` |
| 取负后定位精度 | 中位 3.74 格 → **1.37 格**，2 格内命中 29% → **89%** |
| 相对气候平均的质量提升 | 与真值差距 0.3001 → **0.1473（降 49%）** |
| 高通相关系数 vs 气候平均 | **0.823 vs 0.609**（这是唯一能区分"学会黑子"与"学会日面"的指标） |

> 关于"原始 r"这个指标：盘内 Pearson r 被临边昏暗主导，**常数气候平均图能得
> 0.928，反而高于真模型的 0.885**。所以不要用原始 r 评价这个模型。

---

## 7. 不能声称什么（重要）

| ❌ 不能说 | ✅ 应该说 |
|---|---|
| "改进了 Sora / 扩散模型" | "一个 0.84 M 的 U-Net 在掩膜→图像任务上优于 1.2 B 扩散模型" |
| "模型学会了光变曲线到图像的映射" | "模型只输入了光变均值，时序信息未使用" |
| "黑子 IoU 为 0" | "在 −0.98 阈值下 IoU 为 0；正确阈值 −0.6 下为 0.244" |
| "端到端生成日面视频" | "给定掩膜生成单帧" |

---

## 8. 后续可做的事（按性价比排序）

| 优先级 | 事项 | 预期 | 工作量 |
|---|---|---|---|
| 1 | 把光变 16 点用 FiLM 真正注入 | 让模型具备时序条件能力 | 半天 |
| 2 | 多帧输出（现在只出 1 帧） | 变成真正的序列模型 | 1 天 |
| 3 | 修正掩膜几何精度（0.52× → 更高） | 可能突破 IoU 0.30 | 待定 |
| 4 | 加感知损失 / 对抗损失 | 黑子边缘更锐 | 半天 |

---

## 9. 我在这轮犯的错（留给后来人避坑）

| # | 错误 | 后果 | 教训 |
|---|---|---|---|
| 1 | 用全局阈值 `<-0.9` 检测黑子 | 临边被切成 139–202 块碎屑，拿碎屑质心当"真值"，得出"CSV 几何随机" | **假真值会否定真数据** |
| 2 | 先按 y 配对再算 y 的残差 | 得出"相关 0.976"，是循环论证 | 配对后的残差不是独立证据 |
| 3 | 轻信 `SPOT_THR=-0.98` | 能用的模型被判"完全失败"，白跑数轮 | 多阈值对照 |
| 4 | 引用无法复现的数字 | 文档写了 IoU 0.308 / 覆盖 80% / 偏差 +0.43，全部来自已删脚本 | 数字必须能被现有脚本复现 |
| 5 | 用过期权重出图 | 给你看的图是 04:01 的旧权重，不是刚训完的 | 出图必须打印 ckpt 路径与 mtime |
| 6 | 指标定义不一致 | 同一张图标题用预测阈值 −0.30，扫描表用 −0.60 | 预测阈值统一等于 GT 阈值 |

**共同模式：反复用"看起来合理"的指标下结论，而没有先问"这个指标测的
是不是我以为的东西"。**

---

## 10. 快速自检清单

### 10.1 在交付文件夹内（推荐，不需要原仓库）

```bash
cd unet_delivery
source env.sh                      # 自动设好 SPOT_CSV / UNET_CKPT
# 数据集需自备：放到 ./dataset_report_v2，或先 export SUNSPOT_DATA_ROOT=/your/path

# 1. 纯 torch 加载（验证权重完好）
python -c "
import sys; sys.path.insert(0,'evaluation')
from load_spot_unet import load_any
m = load_any('evaluation/out/spot_unet.pt', device='cpu')
print('params =', sum(p.numel() for p in m.parameters()))"
# 期望: params = 843078

# 2. 架构与训练脚本一致
python -c "
import sys; sys.path.insert(0,'evaluation')
from load_spot_unet import check_matches_training
print(check_matches_training())"
# 期望: ok (parameter names and shapes identical)

# 3. 完整评估（需数据集）
python evaluation/eval_spot_unet_final.py
# 期望: -0.60 行 IoU 0.244 / contrast +0.521 / area 1.09x / covered 49%

# 4. 出图
python evaluation/viz_best_spot_model.py --rows 5
# 期望: v1 + sky fix 行 sky = -1.000

# 5. 单窗口推理（需数据集）
python evaluation/infer_spot_unet.py --split validation --window 20240711_120000 \
    --frames 0,4,8,12
# 期望: mean over spot frames: IoU 0.539   contrast +0.702
#       sky before fix: -0.736   after fix: -1.000
```

### 10.2 在原仓库内

```bash
cd Sunspots_Sora/sunspot-with-sora && source ../env.sh
python ../evaluation/eval_spot_unet_final.py     # 同一组数字
```

> 两个布局都支持：`train_spot_unet.py` 会自动查找 `origin_opensora`
> （仓库里在 `sunspot-with-sora/` 下，交付文件夹里在根目录）。
