# 2D 黑子掩膜条件（方案 ②）实现说明

> 状态：**已实现并跑通，训练中**。本文档记录改动清单、几何标定的实测依据、
> 以及验收闸门的判定标准。
> 关联章节：`PROJECT_HANDOFF.md` §3.6（架构缺陷）/ §6.1b（工期预算）。

---

## 1. 为什么需要这个改动

诊断脚本 `evaluation/diag_condition_usage.py` 给出了决定性证据：

| 条件干预（同一 latent / timestep） | fp32 下输出相对变化 |
|---|---|
| 同一条件跑两遍 | **0** |
| **随机置换全部 752 维** | **2.3e-06** |
| **对 752 维排序** | **2.4e-06** |
| 黑子块置零 | 0.0571 |

置换后输出变化 2.3e-6 = 纯浮点噪声 = **模型对条件 token 的顺序完全不变换敏感**。

原因（代码位置）：

1. `fourier.py::FourierFeatureEmbedder.forward` 是逐标量、无参数映射
   `x -> [cos(x·f₁), sin(x·f₁), …]`，只编码**数值**，不含 token 下标。
2. `FourierFeatureEncoder.encode` 输出 `[B, 752, 256]`，**没有位置编码**。
3. `STDiT3` 的 cross-attention 对 key 序列**也没有位置编码**。

所以「第 3 帧第 1 群的经度」和「第 11 帧第 5 群的面积」对网络是同一个输入。
**黑子的空间位置信息在进入网络前就被销毁了。**

修法：把同一份黑子参数**光栅化成图像形状的张量**，直接加到 patch embedding 上，
空间位置由数据布局天然保留。

---

## 2. 改动清单

### 2.1 新增文件

| 文件 | 作用 |
|---|---|
| `origin_opensora/opensora/datasets/spot_mask.py` | 黑子参数 → `[T, G, G]` 掩膜的光栅化器；含正交投影、去投影面积→半径、亚像素高斯 |
| `evaluation/smoke_spot_cond.py` | 冒烟测试：验证零初始化是精确 no-op、通路已接线、位置敏感 |
| `evaluation/gate_spot_cond.py` | 快速闸门评估：`iou` / `spot_contrast` / `dark_hit_rate` 三档指标 |
| `run_spot_cond.sh` | 闸门训练启动脚本 |

### 2.2 修改文件

**`origin_opensora/opensora/models/stdit/stdit3.py`**（4 处）

```python
# STDiT3Config.__init__ 新增参数
use_spot_cond=False,

# STDiT3.__init__ 新增模块（仅当 use_spot_cond=True）
self.use_spot_cond = getattr(config, "use_spot_cond", False)
if self.use_spot_cond:
    self.x_embedder_spot = PatchEmbed3D(config.patch_size, 1, config.hidden_size)
#                                                              ^ 输入只有 1 个通道

# _basic_init 零初始化，保证加载旧权重后数值完全不变
if self.use_spot_cond:
    torch.nn.init.zeros_(self.x_embedder_spot.proj.weight)
    torch.nn.init.zeros_(self.x_embedder_spot.proj.bias)

# forward 签名新增 spot_map=None，并在 x_embedder 之后相加
if spot_map is not None and self.use_spot_cond:
    if spot_map.shape[0] != B:          # CFG 会把 batch 翻倍
        spot_map = spot_map.repeat(B // spot_map.shape[0], 1, 1, 1, 1)
    x = x + self.x_embedder_spot(spot_map.to(x.dtype))
```

**`origin_opensora/opensora/datasets/datasets.py`**（`SunObservationDataset`）

- 新增 `spot_map_grid=0`、`spot_map_frames=None` 两个参数
- `__getitem__` 返回 `ret["spot_map"]`，形状 `[1, T_lat, G, G]`
  （多出的前置 1 让 `default_collate` 直接给出 `[B, 1, T_lat, G, G]`）

**`Fine_tune/configs/train/fine_tune_stage3.py` / `evaluate.py`**

```python
_SPOT_MAP_GRID = int(os.environ.get("SUNSPOT_SPOT_MAP_GRID", "0"))
_USE_SPOT_COND = _SPOT_MAP_GRID > 0
# dataset 里加 spot_map_grid=_SPOT_MAP_GRID
# model   里加 use_spot_cond=_USE_SPOT_COND
```

**用环境变量而非硬编码**：`SUNSPOT_SPOT_MAP_GRID=0`（默认）完全保持原有行为，
旧结果可原样复现。

**`evaluation/collect_samples.py` / `Fine_tune/eval/evaluate_checkpoints.py`**

- 构建 dataset 时读 `cfg.dataset["spot_map_grid"]`
- 采样时把 `batch["spot_map"]` 放进 `additional_args` →
  `scheduler.sample` 会 merge 进 `model_kwargs` → `model(..., spot_map=...)`

**`origin_opensora/scripts/train.py`**：**无需修改**。
`for k, v in batch.items(): model_args[k] = v.to(device, dtype)` 会自动
把 `spot_map` 传进去。

---

## 3. 几何标定（实测，不是猜的）

这部分最容易出错，所以全部数值都是实测反推的。

### 3.1 日面圆盘半径 = 0.476 × H

实测 240×240 的 `hmi.Ic_noLimbDark` 报告图：

```
limb radius: p50=80.54  p99=113.34  max=114.30
=> 114.30 / 240 = 0.47625
```

不是文档里先前用的 0.46。

### 3.2 投影公式：x 轴必须取负

对 115 组「GT 暗斑 ↔ 预测群」配对做回归：

| 公式 | 与观测的相关系数 | RMSE |
|---|---|---|
| `y = +sin(lat)` | **+0.976** | 0.067 |
| `x = +cos(lat)·sin(lon)` | **−0.551** | 0.887 |
| `x = −cos(lat)·sin(lon)` | **+0.551** | 0.887 |

`y` 几乎完美（+0.976 = 方位角约定正确），`x` 符号相反。
**取负**后定位精度：

| x 方向 | 到最近预测群的中位格距 | 2 格内命中率 |
|---|---|---|
| `+x`（原） | 3.74 格 | 29% |
| **`−x`（修正后）** | **1.37 格** | **89%** |

最终公式（`G` = 网格边长，`R = 0.476·G`）：

```
cx = (G-1)/2 - R·cos(lat)·sin(lon)
cy = (G-1)/2 - R·sin(lat)
```

### 3.3 面积 → 半径

token 里存的是 `sqrt(A_msh)/sqrt(p99_A)` 并 clip 到 [0,3]，所以：

```
A_msh      = (min(A_n,3)^2) · p99_A        p99_A = 1191.4254 MSH
projected  = A_msh · mu                    mu = cos(lon)·cos(lat) 去投影
radius_px  = R · sqrt(projected / 5e5)     5e5 = 可见半球投影面积
```

### 3.4 亚像素问题与高斯渲染

30×30 latent → patch(1,2,2) → **15×15 token 网格**，日面只占约 148 个 token。
中位黑子 99 px（240 分辨率）换算下来只有 **0.39 个 token**，即**亚格点级**。

硬二值掩膜会把位置量化到格点，丢掉的正是要保留的信息。因此每个群画成
**各向同性高斯**，中心是精确浮点位置，`sigma = clip(radius_px, 0.55, 5.0)`。

- `MIN_SIGMA = 0.55`：防止单像素黑子被吸附到格点
- `TAIL_EPS = 0.02`：截掉高斯尾部，让掩膜稀疏（非零从 66% 降到 **7%**）

### 3.5 时间池化用 max 不用 mean

VAE 把 16 像素帧压成 4 latent 帧。原来用 `mean` 会把振幅除以 4，
本来就很弱的信号再压 4 倍。改用 `max`：表示「这个 latent 步内这里有黑子」。

### 3.6 标定结果（验证集实测）

| 指标 | 修正前 | 修正后 |
|---|---|---|
| 掩膜 vs GT 黑子 相关性 | +0.027 | **+0.354**（13 倍） |
| 每 latent 帧相关性 | — | 0.41 – 0.73 |
| 掩膜非零占比 | 66% | **7%** |

---

## 4. 冒烟测试结果（已通过）

`python ../evaluation/smoke_spot_cond.py`：

```
1. BUILD
   use_spot_cond=False -> x_embedder_spot present: False
   use_spot_cond=True  -> x_embedder_spot present: True
   spot proj weight shape (1152, 1, 1, 2, 2)  absmax=0.0e+00  zeros=4608/4608

2. ZERO-INIT IS A TRUE NO-OP
   ||v(spot=0, branch) - v(uncond)|| / ||v|| = 0.000e+00   OK (no-op)

3. BRANCH IS WIRED
   spot map vs empty map        : 5.4772e-03   OK
   rolled map vs original map   : 5.5002e-03   OK (position matters)

4. CONTRAST WITH FLAT TOKEN
   flat vector, full permutation : 2.3e-06   <- no information
   2D map, 5-cell shift          : 5.50e-03
```

两点最关键：

- **零初始化是精确 no-op**（3e-16 级），所以可以安全地在此基础上继续训练，
  不会破坏已学到的权重。
- **掩膜平移 5 格后输出变化 5.5e-3**，而平面 token 全置换只有 2.3e-6。
  差 2400 倍 —— 位置信息真的进去了。

---

## 5. 基线（建立闸门参考）

原模型（`0004/epoch799-global_step4000/ema.pt`，无 2D 条件）
在 8 个验证窗口、82 个含黑子帧上：

| 指标 | 基线值 | 含义 |
|---|---|---|
| `spot_iou` | **0.0000** | 预测掩膜为空 |
| `spot_contrast` | **−0.0267** | 负值 = 安静区比 GT 黑子区更暗，即完全无关 |
| `dark_hit_rate` | **0.0002** | 暗像素落在 GT 黑子上的比例 |
| chance level | 0.0009 | 随机水平 |
| **lift** | **0.2×** | **低于随机** |

关键发现：模型在日面内**几乎不产生任何低于 −0.5 的像素**。
之前误以为的「2–3% 暗像素」其实全在盘外（背景恒为 −1.0）。

---

## 6. 验收闸门

| 闸门 | 步数 | 判据 | 现状 |
|---|---|---|---|
| 闸门 1 | 6 | `x_embedder_spot.proj.weight.absmax() > 1e-6` | ✅ 1.207e-06 |
| 闸门 2 | 1000 | `spot_iou > 0.15` 或 `spot_contrast > 0.05` 或 `lift > 3×` | ⏳ 训练中 |
| 闸门 3 | 3000 | `spot_iou > 0.40`（VAE 上限 0.77 的一半） | 未开始 |

**闸门 2 是决策点**。若 1000 步后三个指标都还在基线附近，
说明这条路也不通，应转向方案 ③（改成分割任务）。

### 6.1 第一次尝试失败：学习率太小（重要教训）

**第一轮（`0006`）用主干的 `lr=2e-5` 训练，200 步后完全无效。**
`spot_iou` / `spot_contrast` / `dark_hit_rate` 与基线**逐位相同**。

诊断（这一步不能靠猜，必须算）：

| 量 | 实测 |
|---|---|
| `x_embedder` 权重 absmean | `1.691e-02` |
| `x_embedder_spot` 权重 absmean（200 步后） | `5.007e-04` |
| 主分支每 token 输出量级（64 元素 × O(1) 输入） | `1.0825` |
| 新分支每 token 输出量级（4 元素 × O(0.3) 输入） | `0.000601` |
| **相对影响** | **0.056%** |

权重确实在增长（EMA 从 4.4e-08 → 7.85e-04，18000 倍），
所以梯度链路是通的、`spot_map` 也确实传进去了。**问题是量级**：
要让新分支产生可比影响（约 30%），权重需再增大约 540 倍，
以 200 步线性外推需要 **约 108,000 步 ≈ 390 GPU 小时**。

**根因**：零初始化 + 主干的小学习率。这是一个通用的 adapter 陷阱 ——
从零起步的新模块在 `lr=2e-5` 下每步只移动 2e-5，
而主干权重已经处于 `O(1e-2)` 的尺度。文献里 adapter/LoRA 类模块
一律使用主干的 10–100 倍学习率，正是为此。

**修复**：把 `x_embedder_spot` 放进独立参数组（`train.py`）：

```python
_spot_mult = float(cfg.get("spot_cond_lr_mult", 0) or 0)
# 975 个主干参数 @ lr，2 个新分支参数 @ lr * mult
optimizer = HybridAdam([
    {"params": _other_params, "lr": _base_lr},
    {"params": _spot_params,  "lr": _base_lr * _spot_mult},
], ...)
```

`LambdaLR`（两个调度器的共同基类）对所有组乘同一个 lambda，
因此**组间比例在整个训练过程中保持不变**。

配置：`spot_cond_lr_mult = 50`（环境变量 `SUNSPOT_SPOT_COND_LR_MULT`）。
实测日志确认：`spot-map branch: 2 tensors at lr=1.00e-03 (50x the trunk's 2.00e-05)`。

按此设置，约 100 步后新分支相对影响可达 ~11%，1000 步后应足以产生可测效应。

> **可迁移的教训**：任何"零初始化 + 冻结/小 lr 主干"的增量模块，
> 在启动前都应先算一次「新模块输出量级 / 主分支输出量级」。
> 若比值 < 1%，即使用高 10–100 倍的 lr 也要几百步才有意义。

### 6.2 第二次尝试仍无效果：输入量纲失配（更隐蔽）

把 `lr` 提到 50× 后，100 步时权重已达主干的 62%
（live absmean `1.04e-2` vs `x_embedder` `1.69e-2`），
但闸门指标**仍然逐位等于基线**。说明不是"权重没学"，而是**输入太小**。

实测（live 权重，同一噪声，掩膜 vs 零掩膜）：

| 掩膜增益 | 输出 RMSE | 说明 |
|---|---|---|
| 1× | `2.52e-03` | 影响存在，但仅占图像动态范围的 0.2% |
| 5× | `1.03e-02` | |
| 20× | `3.13e-02` | |
| 50× | `7.01e-02` | |

**影响与增益严格成正比** → 干净的可调旋钮，不是建模问题。

**根因（量化）**：

| 量 | 值 |
|---|---|
| `spot_map` 均值 | **0.0087** |
| `spot_map` 峰值 | 0.53 |
| 非零格占比 | 7% |
| **latent 输入 `\|z\|`** | **≈ 1.0** |

掩膜稀疏（只有 7% 格子非零）导致均值极低，与 latent 相差 **115 倍**。
patch embedding 之后贡献只有图像动态范围的 0.2%，损失函数自然没有动机用它。

**修复**：`SPOT_MAP_GAIN = 20.0`（`spot_mask.py`）。增益后
峰值 10.5、均值 0.17 —— 峰值与 latent 同量级，均值仍远低于 latent，
既能扰动主干又不会压倒它。

**修复后的即时验证**（用已训 100 步的 live 权重 + 8 个验证窗口）：

| 设置 | `spot_contrast` |
|---|---|
| 无掩膜 | **−0.0487** |
| 20×（最终设置） | **+0.0911** ✅ 超过闸门 2 的 +0.05 |
| 400× | +0.3443（过强，会主导 latent） |

方向正确且幅度显著：从"暗在错误的地方"（−0.05）变成
"暗在 GT 黑子的地方"（+0.09）。

> **第二个可迁移的教训**：零初始化 adapter 除了学习率，
> 还必须检查**输入量纲**。稀疏输入（本例 7% 非零）的均值会被稀释得极小，
> 即使权重正常也可能被主干淹没。诊断方法：把输入乘不同增益看输出是否成比例变化。

### 6.3 决定性诊断：分支确实可学（`diag_spot_grad.py`）

第三轮（gain=20 + lr 50×）跑到 200 步时 EMA 指标仍未改善，于是写了
`evaluation/diag_spot_grad.py` 直接测梯度，而不是继续盲跑。

**第一次跑错了 checkpoint**：用 `0004`（无 spot 分支的原始权重），
新分支必然是零初始化，所以测得 `d(loss)/d(spot_map) = 0`、
`loss` 三种输入完全相同（`rel.L2 = 0.0e+00`）。
这是一个**必要的对照**——它确认了零初始化在数值上确实完全中性。

**第二次用 `0009`（已训 200 步）**，结论完全反转：

| 指标 | 值 | 判读 |
|---|---|---|
| `d(loss)/d(spot_map)` | **3.757e-04** | ✅ 梯度健康 |
| `‖grad(x_embedder_spot)‖ / ‖grad(x_embedder)‖` | **0.140** | ✅ 14% 更新份额 |
| 梯度落在掩膜格上的比例 | **8.4%**（掩膜占 7.4% 格） | ✅ 对位准确，高于随机 |
| loss：无掩膜 | 1.77760 | |
| loss：零掩膜 | 1.77712 | |
| **loss：真实掩膜** | **1.77539** | ✅ **三者最低** |
| 掩膜平移 4 格 → 输出变化 | **6.93%** | ✅ 位置敏感 |

**结论：机制正确，只是在 200 步内太慢。** 不需要改架构、不需要改几何。

同时定位于两个"慢"的原因：

1. **学习率**：梯度份额 14% 是健康的，但 `lr=1e-3` 相对主干的
   `2e-5` 在 200 步内只能让权重到 `4.6e-3` 量级（主干 `1.7e-2`）。
2. **EMA 滞后**：`ema_decay=0.99` 有约 100 步记忆。200 步后 EMA 副本
   只有 live 的 **65%**（`2.94e-3` vs `4.55e-3`），
   所以**用 EMA 评估会系统性低估新分支**，这也是前几轮指标"纹丝不动"的主因。

### 6.4 正式训练配置（以最终模型效果为目标）

脚本：`sunspot-with-sora/run_spot_cond_prod.sh`

| 参数 | 闸门值 | **正式值** | 依据 |
|---|---|---|---|
| `max_steps` | 1000 | **3000** | 机制已验证，只需更多步 |
| `spot_cond_lr_mult` | 50 | **100** | 梯度健康，可承受更大步长 |
| `ema_decay` | 0.99 | **0.95** | 0.99 时 EMA 只有 live 的 65% |
| `ckpt_every` / `keep` | 100 / 20 | **500 / 4** | 每个 ckpt 12 GB，避免爆盘 |
| `warmup_steps` | 30 | **200** | 新分支 100× lr 需要更长热身 |

预期：3000 步 × 13 s ≈ **11 小时**，累计约 47 万样本，
新分支相对影响应达数十个百分点量级。

### 6.5 第三次尝试仍无效果：损失占比太小（真正的根因）

`gain=20` + `lr 100×` + `ema 0.95` 跑到 500 步，`spot_contrast` 仍是 `−0.0278`
（基线 `−0.0267`）。此时必须停下来算一件事，而不是继续加步数。

**先排除指标失真**（重要，避免误判）：

| 量 | 值 | 结论 |
|---|---|---|
| GT 自身 `contrast` | **+0.807** | 指标有效（黑子确实暗 0.8） |
| 预测 `contrast` | −0.019 | 模型完全没学会 |
| quiet 与 spot 的平均半径 | 75.4 vs 60.3 px | 临边昏暗只造成 15 px 偏差，不足以解释 |

所以指标没有问题，是模型真没学。

**真正的根因（在 latent 上实测）**：

| 量 | 值 |
|---|---|
| 掩膜格占 latent 格比例 | 7.44% |
| **掩膜格贡献的损失比例** | **7.87%** |
| 掩膜格内损失 | 1.8796 |
| 掩膜格外损失 | 1.7693 |
| **比值** | **1.06×** |

含义：黑子格的误差只比噪声底噪高 **6%**。即使模型完美利用掩膜，总损失也只能
降低 `0.06 × 7.44% ≈ 0.4%`。**这个梯度信号太小，任何学习率、任何步数都学不出来。**

> 这与 §6.2 的"量级"问题是**不同**的：那里是输入信号被淹没（已用 gain 修复），
> 这里是**损失函数的激励**不足。前者改输入，后者必须改损失。

**修复：黑子区加权损失**（`rectified_flow.py` + 配置项）

```python
# scheduler 配置
spot_loss_weight = 10.0     # 环境变量 SUNSPOT_SPOT_LOSS_WEIGHT

# training_losses 内部
m = (spot_map > 0).to(dtype)
spot_weights = 1.0 + (spot_w - 1.0) * m
terms["loss"] = mean_flat(spot_weights * sq, mask=mask)
```

加权后掩膜区的损失占比：

| `W` | 掩膜区损失占比 |
|---|---|
| 1（关闭） | 7.4% |
| 5 | 28.7% |
| **10（采用）** | **44.6%** |
| 20 | 61.7% |

这是标准的 weighted diffusion loss / hard-region mining，不是新模型，
也不改变推理路径（推理时 `spot_loss_weight` 不起作用）。

**副作用**：训练日志里的 `loss` 数值会变大（实测 1.24 → 2.08），
因为它现在是加权平均。**不要把这个变化误读成训练崩溃**。

### 6.6 最终训练配方（003 版）

| 参数 | 值 | 修的是哪个问题 |
|---|---|---|
| `spot_map_grid` | 30 | 提供位置信息（§3.6 架构缺陷） |
| `SPOT_MAP_GAIN` | 20 | §6.2 输入量纲失配 |
| `spot_cond_lr_mult` | 100 | §6.1 零初始化 + 小 lr |
| `ema_decay` | 0.95 | §6.3 EMA 滞后导致评估低估 |
| **`spot_loss_weight`** | **10** | **§6.5 损失占比太小（关键）** |
| `max_steps` | 3000 | — |





---

## 7. 训练与评估命令

```bash
cd /root/autodl-tmp/Prog/Sunspots_Sora/sunspot-with-sora

# 闸门训练（1000 步，从已训好的 4000 步 EMA 继续）
setsid nohup ./run_spot_cond.sh 1000 --warmup-steps 30 \
    > /root/autodl-tmp/spotcond_1000.log 2>&1 &

# 查看进度
tail -f logs/spotcond_*.log

# 闸门评估（对任一 checkpoint）
SUNSPOT_SPOT_MAP_GRID=30 python ../evaluation/gate_spot_cond.py \
    --ckpt outputs/0006-*/epoch40-global_step200/ema.pt \
    --windows 12 --num-steps 20 --tag step200

# 结果追加写入
cat ../evaluation/data/gate_spot_cond.jsonl
```

---

## 8. 已知限制与风险

1. **零初始化激活慢**。Adam 在 warmup 后每步约移动 `lr`，`lr=2e-5`。
   要达到有意义的量级（~1e-2）约需 500+ 步。所以 1000 步内看不到变化
   不等于失败，要看 `spot_contrast` 的趋势。
2. **模型可能偷懒**。黑子只占 0.458% 像素、但贡献 39% 的 MSE 能量，
   理论上模型有强动机学它；但剩余 61% 能量来自光球，模型仍可能选择忽略条件。
3. **条件通路不与 latent 帧一一对应**。池化后 4 个 latent 帧各有一张掩膜，
   但黑子在 16 帧里会随转轴移动，`max` 池化只保留「最显著」的一帧。
4. **几何口径残差 ~2°**。CSV 里的 `lon/lat` 是群质心/面积加权中心，
   GT 暗斑是**本影核**，两者本来就不完全重合。校准后中位误差 1.37 格
   （15×15 token 网格下约 2.7°，符合预期）。
5. **x 轴符号依赖具体数据集**。`−x` 是针对 `hmi.Ic_noLimbDark` 这套报告图
   标定的；若换东南/西约定相反的数据集需要改回 `+x`（`spot_mask.py` 里常量）。

---

## 9. 如果成功，如何整合进主文档

`PROJECT_HANDOFF.md` §3.6 的「修复方向」应更新为：方案 ② 已实施并验证到
闸门 N，`spot_iou` 从 0.000 提升到 X.XX。同时需要在 §3.1 主表补一列
「2D 条件」的结果，并在 §8.2 把 ② 从建议改为已完成。
