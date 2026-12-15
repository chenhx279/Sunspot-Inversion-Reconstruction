# SunspotsReconstruct / SunspotsReconstruct_DDPM —— 原理与逐步流程

> 一条 16 帧光变曲线 → PINN 反演黑子参数 → 渲染成 240×240 日面图。
> 两个工程共用第 0–2 步，只在第 3 步分叉：U-Net（监督回归）或 DDPM（像素空间扩散）。

```
[0] 光变窗口 16×12h（z-score）
      │  deficit = reference − (z·std + mean)
      ▼
[1] PINN 反演 ────────────────► tokens (16×46) + 逐源参数 + 有效性标记
      │                          两包同一份代码
      ▼
[2] 掩膜光栅化（高斯斑叠加）──► (16,240,240)，再 /max 归一化
      │
      ├──[3A] Spot U-Net ──────► 一次前向（0.1 s）
      └──[3B] DDPM + DDIM ─────► 50 步采样（×2 抽样，6.2 s）
      ▼
[4] 盘外天空钉到 −1.0
      ▼
[5] 指标 / 有效性门 / 落盘
```

| 文件                                      | 作用                                      |
| ----------------------------------------- | ----------------------------------------- |
| `SunspotsReconstruct/sr_unet.py`        | 3A 渲染器（调用 `unet_delivery`，未改） |
| `SunspotsReconstruct_DDPM/sr_render.py` | 3B 渲染器（**唯一重写点**）         |
| 其余 `sr_*.py`                          | 逐字节相同，只做编排/落盘                 |

---

## 步骤 0 · 输入窗口

16 帧、间隔 **12 h**（不是 24 h），共 7.5 天。`data` 是 z-score，按数据集口径还原成
相对通量亏损（**亏损为正**，与 PINN 标定时的 `deficit_sign=+1` 一致）：

$$
\delta F_{\text{rel}}(t)=\text{reference}-\big(z_t\cdot \text{std}+\text{mean}\big)
$$

| preset          | 年份       | `data` 的物理含义              | reference | mean       | std      |
| --------------- | ---------- | -------------------------------- | --------- | ---------- | -------- |
| `sora_export` | 2017–2020 | 零基亮度异常                     | 0.0       | −1.99e−5 | 9.62e−5 |
| `report_v2`   | 2021–2024 | 绝对盘面平均亮度（宁静期 = 1.0） | 1.0       | 0.999714   | 3.51e−4 |

两个常数都是从上游自己写的 `stats.json` / `brightness_v3_meta.json` 里读的。
**口径弄反，所有面积会差一个量级**：用 `reference=0` 去算 `report_v2` 会得到约 −1.0 的
"亏损"，PINN 会把面积开到荒谬的大。

---

## 步骤 1 · PINN：光变 → 黑子参数（两包完全相同）

### 1.1 未知量与欠定性

每个黑子群每帧 4 个参数：经度 $\lambda$、纬度 $b$、本影面积 $A_u$、半影面积 $A_p$。
$N_{\max}=3,\ T=16$ ⇒ $3\times16\times4=192$ 个未知量，而观测只有 **16 个标量**。
所以 PINN 的物理先验不是装饰，是唯一能让解唯一的东西。

### 1.2 可微正演

$$
\hat{\delta F}(t)=\sum_{s=1}^{N}\alpha_{\text{eff}}\,A_s(t)\,\Phi\!\big(\mu_s(t)\big),
\qquad
\mu_s(t)=\sin b_s\sin B_0+\cos b_s\cos B_0\cos\!\big(\lambda_s-L_0\big)
$$

- $\mu$：黑子相对日心的方向余弦（盘心 $\mu=1$，临边 $\mu\to0$）
- $\Phi(\mu)$：临边昏暗校准因子（`phi_lc.py`，幂律或饱和形式）
- $\alpha_{\text{eff}}$：面积 → 相对通量亏损的换算系数（由标定得到，不是自由参数）

### 1.3 优化目标

$$
\mathcal L=\underbrace{\lambda_d\ \overline{\Big(\tfrac{\hat{\delta F}-\delta F_{\text{obs}}}{\sigma}\Big)^2}}_{\text{数据}}
+\lambda_o\mathcal L_{\text{ode}}
+\lambda_s\mathcal L_{\text{smooth}}
+\mathcal L_{\text{reg}}
+\lambda_{\text{sep}}\mathcal L_{\text{sep}}
+0.05\,\mathcal L_{\text{area}}
$$

| 项              | 形式                                                                              | 权重            | 作用                                     |
| --------------- | --------------------------------------------------------------------------------- | --------------- | ---------------------------------------- |
| 数据 $\chi^2$ | $\overline{((\hat{\delta F}-\delta F)/\sigma)^2}$，$\sigma=1.05\times10^{-5}$ | 1.0             | 拟合观测                                 |
| ODE             | $\overline{((\mathrm d\phi/\mathrm dt-1.31)/10)^2}$                             | 1.0             | 共转经度守恒（较差自转残差 1.31 °/day） |
| 平滑            | 面积/纬度的二阶时间差分 $/\mathrm dt^4$                                         | 0.1             | 抑制逐帧抖动（16 帧观测噪声主导）        |
| 正则            | 活动带 $\mathrm{softplus}(\lvert b\rvert-40°)$ + 本影/半影比 0.33 + 半球一致性 | 1.0 / 0.3 / 0.3 | 物理可行域                               |
| 分离            | 两源角距小于下限时的软惩罚（<60° 合并）                                          | 0.5             | 防止两源塌到同一个点                     |
| 面积先验        | $\lvert\log A-\log A_{\text{seed}}\rvert$                                       | 0.05            | 贴住初值，防跑飞                         |

### 1.4 求解顺序（每窗一次）

1. **定 $N$**：`spot_count.estimate_n` 按窗口活动度自适应给出 $N$ 与候选区间；
   活动度超限时 $N$ 只报告为**下界**（`n_identifiable=False`）。
2. **出初值**：摊销网络 `amortized_v3.pt` 给 $(\lambda,b,A)$ 初值；不可用时退回匹配滤波峰。
3. **精修**：Adam，`lr=2e-3`，**200 epoch**，CosineAnnealing，梯度裁剪 5.0，
   损失即上式；`prior_weight=0.3` 表示同时轻微拉向摊销先验。
4. **合并**：同窗两源角距 <60° 时按面积几何平均合并。
5. **不确定度**：对每源算 Fisher 信息矩阵 → $1\sigma$（经度/纬度/$\log A$），
   用于判断"纬度是否真的定了"。

### 1.5 写 token 前的两道门

| 门             | 阈值      | 不过会怎样                                                                                        |
| -------------- | --------- | ------------------------------------------------------------------------------------------------- |
| 可见性 $\mu$ | $>0.10$ | 临边源在图像上几乎不可见，Sora 的条件空间里也没有这种样本                                         |
| 可检出性 SNR   | $>3.0$  | 实测 41% 的解贴在经度边界、面积被压低一个量级 —— 那是"窗口里没有可检出黑子"时优化器的退化停靠点 |

两源全被滤掉而 $N>0$ ⇒ 报 **`tokens_empty_despite_sources`（error）**：
光变有亏损、图像却干净，自相矛盾。

### 1.6 token 编码（16×46）

| 位置          | 内容 | 归一化                                                                                                                   |
| ------------- | ---- | ------------------------------------------------------------------------------------------------------------------------ |
| `[t, 0]`    | 源数 | $\log(1+\min(n,15))/\log 16$ —— **渲染器从不读取**（`build_spot_mask` 从索引 1 开始，占用判据是 `area>0`） |
| `[t, 1+3g]` | 经度 | $\lambda/90°\in[-1,1]$                                                                                                |
| `[t, 2+3g]` | 纬度 | $b/90°\in[-1,1]$                                                                                                      |
| `[t, 3+3g]` | 面积 | $\sqrt{A/A_{p99}}$，裁到 $[0,3]$（$A_{p99}=1191.4$ MSH）                                                           |

$g=0\ldots14$。**想"多画一个黑子"必须改面积格**，改第 0 格什么都不会发生，也不报错。

---

## 步骤 2 · 掩膜光栅化（两包同一几何）

每个黑子群画成一个二维高斯斑，可分离实现，逐帧取最大值累加：

$$
M_t(\mathbf p)=\max_g\ a_g\exp\!\left(-\frac{\lVert\mathbf p-\mathbf c_{g,t}\rVert^2}{2\sigma_{g,t}^2}\right),
\qquad
\hat M_t=\frac{M_t}{\max_{\mathbf p,t}M_t+\epsilon}
$$

参数化（与 `build_spot_mask` 数值等价，最大误差 2.4e−7）：

$$
A_g=a_g^2A_{p99},\quad
\sigma_{g,t}=\mathrm{clip}\!\left(R_{\text{disc}}\sqrt{\frac{A_g\,\mu_{g,t}\,s}{A^{\text{proj}}_{p99}}},\,0.55,\,60\right)
$$

$$
\mathbf c_{g,t}=\big(C-R\cos b\sin\lambda,\ \ C-R\sin b\big),\quad R=0.476\cdot240=114.2\ \text{px}
$$

| 常数                      | 值            | 说明                                                              |
| ------------------------- | ------------- | ----------------------------------------------------------------- |
| $A_{p99}$               | 1191.4 MSH    | 面积归一化基准                                                    |
| $A^{\text{proj}}_{p99}$ | 5.0e5         | 投影面积归一化基准                                                |
| `TAIL_EPS`              | 0.02          | 高斯尾部截断（成稀疏图，省内存）                                  |
| $s$ = `area_scale`    | **1.0** | 训练时就是 1.0；改成 2/4 等于喂没见过的斑块尺寸（只在消融图里用） |

量级自检：$A=A_{p99},\mu=1$ ⇒ $\sigma\approx5.6$ px，对应百像素量级的暗斑，
与真值 `gt_px` 中位 148 一致。

**一个解析结论：增益 $g$ 恒等无效。**
`build_spot_mask` 返回 $gM$，所有调用方紧接着除以自身最大值：

$$
\frac{gM}{\max(gM)}\equiv\frac{M}{\max M}
$$

实测 $g=1$ 与 $g=20$：掩膜最大差 $1.2\times10^{-6}$、模型输出最大差 $2.0\times10^{-6}$。
所以能调灵敏度的是 `area_scale`（改 $\sigma$），不是 `gain`。

---

## 步骤 3A · U-Net 渲染器（SunspotsReconstruct）

### 3A.1 构造条件张量（5 通道）

$$
\mathbf x_t=\big[\hat M_{t-2},\ \hat M_t,\ \hat M_{t+2},\ D,\ c\big]\in\mathbb R^{5\times240\times240}
$$

- 三帧邻域掩膜：给网络一点时间上下文，`f-2/f/f+2` 在边界处钳位
- $D$：日面圆盘掩膜（几何量，与黑子无关）
- $c$：亮度通道 —— 上游 `make_input` 写的是 **整窗均值** `flux.mean()` 铺满全图

> 这就是已知缺陷 B：16 个值跨度可达 0.25，取均值丢掉曲线的上升/下降/相位，
> 网络无法区分第 0 帧和第 15 帧。本工程按"不改上游"的约束**原样保留了它**；
> DDPM 版在训练时已改成逐帧值。

### 3A.2 网络前向

4 级编码-解码，`Conv3×3 → GroupNorm(8) → SiLU` 两层一块，`base=32`：

| 阶段 | 通道          | 操作                              |
| ---- | ------------- | --------------------------------- |
| e1   | 5→32         | Conv×2                           |
| e2   | 32→64        | avgpool2 + Conv×2                |
| e3   | 64→128       | avgpool2 + Conv×2                |
| bott | 128→128      | avgpool2 + Conv×2                |
| d3   | (128+128)→64 | nearest×2 + concat(e3) + Conv×2 |
| d2   | (64+64)→32   | nearest×2 + concat(e2) + Conv×2 |
| d1   | (32+32)→32   | nearest×2 + concat(e1) + Conv×2 |
| out  | 32→1         | Conv1×1，再加可学习基线 $b_0$  |

$$
\hat y=b_0+\mathrm{Conv}_{1\times1}(h_1)\in\mathbb R^{240\times240},\qquad b_0\in\mathbb R
$$

参数量 ≈ **0.84 M**。交付 checkpoint 是 3 通道头（当年训练的遗留），
`load_any` 把三通道取平均成一通道（实测三通道最大差 0.15，等价）。

### 3A.3 训练损失

$$
\mathcal L=\mathbb E_{\mathbf p}\Big[w(\mathbf p)\,\mathrm{SmoothL1}_{\beta}\big(\hat y,y\big)\Big]
+0.5\,\mathcal L_{\text{grad}}
+\lambda_b\Big|\overline{\hat y}_{D}-\overline{y}_{D}\Big|
+\lambda_{\text{depth}}\mathcal L_{\text{depth}}
$$

$$
\mathrm{SmoothL1}_{\beta}(e)=
\begin{cases}
e^2/(2\beta), & \lvert e\rvert<\beta\\
\lvert e\rvert-\beta/2, & \text{otherwise}
\end{cases},\qquad \beta=0.1
$$

| 项                           | 默认                        | 作用                                 |
| ---------------------------- | --------------------------- | ------------------------------------ |
| $w$                        | 掩膜内 20 / 盘外 2 / 其余 1 | 把注意力压到稀疏黑子上，同时约束天空 |
| $\mathcal L_{\text{grad}}$ | 权重 0.5                    | 匹配一阶差分，保临边和黑子边缘       |
| $\lambda_b$                | 0（可选）                   | 对齐盘内均值，抵消稳健损失的系统偏置 |
| $\lambda_{\text{depth}}$   | 0（可选）                   | 单向平方项，只罚"比真值亮"，专治欠暗 |

训练：Adam `lr=5e-4`、batch 8、60 epoch（脚本默认）；交付权重训了 **150 epoch**。

### 3A.4 推理

一次前向，约 **0.1 s/窗**（16 帧一起），确定性。之后 `fix_offdisc` 把盘外钉到 −1.0。

### 3A.5 为什么它在数学上必然"太浅"

对固定条件 $c$，逐点最小化 $\mathbb E[\lvert y-\hat y\rvert\mid c]$ 的解是**条件中位数** $m(c)$，
不是条件均值。黑子只占盘面约 0.2%，于是

$$
P\big(y\le-0.6\mid c\big)\ll\tfrac12
\ \Longrightarrow\
m(c)\approx\text{宁静光球值}\ (\approx-0.05)
$$

逐点最优解天然不会画出深黑子 —— 实测盘内最深只到 **−0.40**，够不到阈值 **−0.60**。

而且 $iou_{\text{best}}$ 对单调变换尺度等变（阈值逐帧从预测自身分位数取），
所以事后拉伸 $k=4$（把 −0.40 拉到 −1.33）**不能改变它**。
这证明问题不是阈值、也不只是深度，而是"该暗的地方没暗"。

---

## 步骤 3B · DDPM 渲染器（SunspotsReconstruct_DDPM）

### 3B.1 前向扩散

cosine 调度（Nichol–Dhariwal，$s=0.008$），$T=1000$：

$$
\bar\alpha_t=\frac{f(t)}{f(0)},\qquad
f(t)=\cos^2\!\left(\frac{t/T+s}{1+s}\cdot\frac{\pi}{2}\right)
$$

$$
q(\mathbf x_t\mid\mathbf x_0)=\mathcal N\!\big(\sqrt{\bar\alpha_t}\,\mathbf x_0,\ (1-\bar\alpha_t)\mathbf I\big),
\qquad
\mathbf x_t=\sqrt{\bar\alpha_t}\,\mathbf x_0+\sqrt{1-\bar\alpha_t}\,\boldsymbol\epsilon
$$

### 3B.2 v-参数化与损失

网络不预测噪声 $\epsilon$ 也不预测干净图 $\mathbf x_0$，而预测

$$
\mathbf v=\sqrt{\bar\alpha_t}\,\boldsymbol\epsilon-\sqrt{1-\bar\alpha_t}\,\mathbf x_0,
\qquad
\mathcal L_{\text{ddpm}}=\mathbb E_{\mathbf x_0,c,t,\epsilon}
\big\lVert \mathbf v_\theta(\mathbf x_t,t,c)-\mathbf v\big\rVert^2
$$

采样时解析反代（$\hat{\mathbf x}_0$ 与 $\hat{\boldsymbol\epsilon}$ 都由同一个 $\mathbf v_\theta$ 得到）：

$$
\hat{\mathbf x}_0=\sqrt{\bar\alpha_t}\,\mathbf x_t-\sqrt{1-\bar\alpha_t}\,\mathbf v_\theta,
\qquad
\hat{\boldsymbol\epsilon}=\sqrt{\bar\alpha_t}\,\mathbf v_\theta+\sqrt{1-\bar\alpha_t}\,\mathbf x_t
$$

用 $v$ 而不是 $\epsilon$：$t\to0$ 时 $\mathbf v$ 的尺度有界，低噪声段不需要重要性采样也能正常收敛。
训练：AdamW `lr=2e-4`、`weight_decay=1e-4`、batch 6、40 epoch（CosineAnnealing）。

### 3B.3 条件张量（6 通道）

$$
\text{in}_t=\big[\mathbf x_t,\ \hat M_{t-2},\ \hat M_t,\ \hat M_{t+2},\ D,\ c_t\big]\in\mathbb R^{6\times240\times240}
$$

- **concat，不用 cross-attention**：原项目的 latent 扩散把 240² 压到 30²，
  黑子在 900 个 cell 里只占 28 个，零化它们只带来 1.6× 背景变化 —— 条件在进网络前就被稀释。
  全分辨率拼接没有这个问题。
- $c_t$ 是**该帧自己的**亮度值（不是窗口均值），并且整条 16 点曲线另走 FiLM 通路。

### 3B.4 网络与调制

去噪器就是 3A.2 那套 4 级 U-Net（架构消融才诚实），输入 6 通道，加两路调制：

$$
h\leftarrow h\,(1+\gamma)+\beta,\qquad
\gamma=\underbrace{\gamma_{\text{time}}(t)}_{\text{正弦嵌入+MLP}}
+\underbrace{\gamma_{\text{curve}}(\mathbf c_{1:16})}_{\text{16→64→64→2Σw}},
\qquad
\gamma=\tfrac12\tanh(\cdot)\in[-0.5,\,0.5]
$$

$\gamma$ 有界 ±50% 是必需的：无界增益在这个学习率下前几百步就发散。
参数量 ≈ **1.19 M**（0.84 M 主干 + 0.35 M 时间/光变嵌入）。

### 3B.5 DDIM 采样（η=0，确定性）

$$
\mathbf x_{t-1}=\sqrt{\bar\alpha_{t-1}}\,\hat{\mathbf x}_0
+\sqrt{1-\bar\alpha_{t-1}-\sigma_t^2}\;\hat{\boldsymbol\epsilon}
+\sigma_t\mathbf z
$$

$$
\sigma_t=\eta\sqrt{\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}}\sqrt{1-\frac{\bar\alpha_t}{\bar\alpha_{t-1}}}
$$

$\eta=0\Rightarrow\sigma_t=0$，从 $t=999$ 到 $0$ 取 **50 步**等距子序列。
同一窗口 + 同一 seed 必然同一张图 —— 这也是 `verify_parity.py` 能要求
**逐像素相等**（`max|a-b|=0`）而不是容差比较的前提。

**可选的平均化（`--seed-avg N`）。** 默认 `N=2`：把 seed…seed+N−1 这 N 次**确定性**
抽样在像素域求平均，即用样本均值近似 $E[\mathbf x_0\mid c]$。`N=1` 与上面的单次采样逐像素等价，
也正是 `verify_parity.py` 钉住的值（上游 `eval_variants.py` 只采一次）。这个旋钮把
`pred_px` 中位从 53.5 压到 17.5、`min_inner` 中位从 −1.154 抬到 −0.770，而 `iou_best`
反而从 0.008 掉到 0.006 —— 平均掉的是采样噪声，不是"命中"。DDPM 工程自己踩过同一个坑
（`collect_samples.py` 的固定种子 bug，`PROJECT_HANDOFF.md` 3.5），修复办法同样是每窗平均 4 次抽样。

### 3B.6 为什么它"够黑"，却"位置不对"

采样得到的是 $p(\mathbf x\mid c)$ 的**一个样本**，不受条件中位数约束，于是黑子可以一次采到饱和：
实测 30/30 窗越过 −0.60，中位 54 个暗像素，最深 **−1.15**（比天空还暗）。

但采样位置由整条分布决定：盘面统计先验（临边昏暗、纹理）的能量远大于
"掩膜指定位置变暗"这一项，而掩膜条件被 $/\max$ 归一化成弱信号，只占 6 通道中的 3 个。近似地

$$
p_\theta(\mathbf x\mid c)\approx p_\theta(\mathbf x\mid c_t)+\text{微弱掩膜修正}
\quad\Longrightarrow\quad
\text{样本位置与掩膜弱相关}
$$

这正是实测的 `contrast_matched = −0.003`（黑子该在的地方反而更亮）与 `iou_best = 0.006`（单次采样 0.008）。
**扩散修的是幅度，代价是定位。**

---

## 步骤 4 · 盘外修复

$$
\hat y(\mathbf p)\leftarrow-1.0\quad\text{若}\ \mathbf p\notin D
$$

盘外区域在推理时完全已知（由盘半径确定），所以这是合法的后处理，且**只碰盘外像素**。
实测这一步在 DDPM 上几乎是空操作（采样出来的天空已是 −0.9997），
而 U-Net 会漂到约 −0.75，必须修。所有指标都在 `images_raw`（修复前）上计算，
所以修复不会美化任何数字。

---

## 步骤 5 · 指标口径

阈值 `SPOT_THR = −0.60`；`RIM_ERODE = 8 px`（去掉 480→240 重采样留下的临边环，约 700 px 的假黑子）。

| 指标                           | 掩膜 / 参考                                              | 能否引用                                                                           |
| ------------------------------ | -------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| `iou_upstream`、`contrast` | `fill_holes(gt > −0.98)`，**含临边环**          | **不能**。临边环是回归唯一能稳定压暗的地方，它量的是环                       |
| `iou`                        | rim-free                                                 | 能，但恒≈0                                                                        |
| `contrast_inner`             | rim-free，参考取整盘                                     | 能，但带中心-临边偏置                                                              |
| **`contrast_matched`** | rim-free + **同环带**（4 px 宽环）宁静参考         | **主指标**，无临边环也无 CLV 梯度                                            |
| **`iou_best`**         | rim-free，阈值逐帧从预测自身分位数取（0.5/1/2/5/10/20%） | **主指标**，把"没采到"和"采到但太浅"分开                                     |
| `corr_flat`                  | 逐帧减掉自身径向廓线后的 Pearson r                       | 必须配 `corr_null`（与**别的日期**真值的相关）一起读；只有差值才是定位证据 |

---

## 步骤 6 · 有效性门与输出

`sr_report.evaluate_gates` 会直接列出触发的问题，这是判读数字的**前置条件**：

| 标记                                                     | 级别            | 含义                                                                |
| -------------------------------------------------------- | --------------- | ------------------------------------------------------------------- |
| `amplitude_out_of_domain`                              | warn            | $p_{99}-p_1>2.5\times10^{-4}$，$N$ 与面积只是下界               |
| `deficit_beyond_calibration`                           | warn            | $\max\lvert\delta F\rvert>1.15\times10^{-3}$，PINN 在标定域外外推 |
| `short_window`                                         | info            | 7.5 天 vs 标定用的 55 天，时间冗余基本不存在                        |
| `latitude_not_determined` / `latitude_on_grid_point` | warn            | 纬度未定或落在 ±30/±15/0 网格边界                                 |
| `source_near_limb`                                     | info            | $\mu<0.2$，面积/位置严重简并                                      |
| `tokens_empty_despite_sources`                         | **error** | 有源但全被门滤掉 → 渲染出干净盘，自相矛盾                          |
| `mask_empty`                                           | warn            | 掩膜为空 → 宁静日面                                                |
| `sky_repaired`                                         | info            | 盘外原值不是 −1.000，已被钉平                                      |

域错配是结构性的：PINN 标定在 2017–2021（极小期），渲染器数据集是 2021–2024（极大期），
日期完全不重叠；2024 的 $\delta F$ p90 约为标定 p90 的 15–20 倍。
所以 `report_v2` 的窗几乎必然触发前三个标记。

输出：`reconstruction.npz`（`images`/`images_raw`/`masks`/`disc`/`z`/`deficit`/`tokens`/`timestamps`）、
`panel.png`、`result.json`；图集 `fig1`–`fig5` 与 `summary30.{csv,json}`。
两包的图版式、像素尺寸、列标题逐行一致（DDPM 版只把"fed to the U-Net"改成"fed to the DDPM"）。

---

## 两个渲染器的逐项对比

| 维度           | U-Net（`SunspotsReconstruct`）                      | DDPM（`_DDPM`）                                                        |
| -------------- | ----------------------------------------------------- | ------------------------------------------------------------------------ |
| 学习目标       | 条件中位数 $\hat y\approx m(c)$（稳健 L1 的最优解） | 分布的一个样本 $\mathbf x\sim p_\theta(\mathbf x\mid c)$               |
| 通道 4（亮度） | 整窗均值 `flux.mean()` 铺满                         | **逐帧** `flux[t]`                                               |
| 光变曲线通路   | 仅通道 4 一个数                                       | 通道 4 + FiLM（16 点整曲线进每个块）                                     |
| 条件张量       | 5 通道                                                | 6 通道（多 $\mathbf x_t$）                                             |
| 参数量         | ≈0.84 M                                              | ≈1.19 M                                                                 |
| 单窗前向       | 1 次，≈0.1 s                                         | 50 步 × 2 抽样，≈6.2 s（约 60×；`--seed-avg 1` 时 3.1 s）             |
| 训练           | Adam 5e-4，150 epoch（已收敛）                        | AdamW 2e-4，40 epoch（32 epoch 时 v-mse 0.124→0.034，**未收敛**） |
| 确定性         | 是                                                    | 是（$\eta=0$ + 固定 seed；默认对 seed 与 seed+1 两次抽样取均值）        |
| 失败模式       | **太浅**（最深 −0.40，过不了 −0.60）          | **错位**（够黑，但与掩膜不对齐）                                   |

---

## 实测效果（同一批 30 个 2024 峰期验证窗）

| 指标                           | U-Net            | DDPM                        | 读法                       |
| ------------------------------ | ---------------- | --------------------------- | -------------------------- |
| `gt_px` 中位 / 最大          | 147.5 / 282      | 147.5 / 285                 | 输入与 PINN 段一致（3 px 差是盘口径） |
| `amp` 中位 / 域外窗数        | 5.00e−4 / 25    | 5.00e−4 / 25               | 同上                       |
| `flux R²`                   | 0.988            | 0.988                       | 同上                       |
| `pred_px` 中位（均值）       | 7.5              | **17.5（25.7）**      | DDPM 会画暗像素（单次采样 53.5） |
| `min_inner` 中位 / 均值      | −0.40           | **−0.770 / −0.812** | 单次采样时 −1.154，比天空（−1.0）还暗 |
| 跨过 −0.60 的窗数             | 少数             | **30 / 30**           | 越阈 = 够深，不等于画对     |
| `iou`（rim-free @ −0.60）   | 0.005            | 0.002                       | 都≈0                      |
| **`iou_best`**         | **0.014**  | 0.006                       | 都≈0                      |
| **`contrast_matched`** | **+0.006** | **−0.003**           | DDPM 为负 = 黑子处反而更亮 |
| `corr_flat − corr_null`     | +0.007           | +0.019（中位 +0.011）        | 定位证据都≈0              |
| `iou_upstream`（勿引用）     | 0.193            | 0.154                       | 临边环指标                 |

DDPM 列口径：`DDIM 50 步 + seed 0 + 2 次确定性抽样取均值`（`--seed-avg 2`，默认值）。
引用 `pred_px` / `min_inner` 时必须同时写清 `seed-avg`，否则两个口径差一个量级。

DDPM 在全部 84 个验证窗上（`--seed-avg 1`，与上游 `eval_variants.py` 逐像素对齐的口径）：
`iou_best` 0.017、`contrast_matched` +0.001、`pred_px` 60.7、`gt_px` 139.7、`corr_flat` 0.084、PSNR 17.74 dB。

`verify_parity.py` 复现该行**逐位相同**；同时两个窗口的采样结果与 DDPM 工程自带评测器
`max|a−b| = 0`，即渲染段**不是"差不多的复现"，是同一个函数**。
前四行逐位相同则证明 PINN 段被原样复用、没有改坏。

---

## 结论

1. **PINN 段是干净的**：两端输入统计量逐位相同、光变拟合 R² 0.988，瓶颈不在反演。
2. **瓶颈在渲染端，换渲染器没有解决，只是换了失败模式**：
   U-Net 受条件中位数约束 → 太浅；DDPM 单次采样到饱和 → 够黑但与条件弱相关。
   把抽样平均成条件均值（默认 `--seed-avg 2`）能把面积压下来，却压不动
   `contrast_matched` / `iou_best` —— 说明那是噪声，不是命中。
3. **两者的失败互补，说明要修的是"条件对齐"**：掩膜条件的强度
   （当前被 $/\max$ 归一化压弱）、训练期的位置增广（必须同步移动目标图），
   而不是继续调 PINN，也不是换指标。
4. **比较要公平还得给扩散更多预算**：32 epoch 时它 84 窗只命中 1 个，
   这不是"扩散不行"的证据，只是没收敛。

引用精度时只能用 `contrast_matched` / `iou_best` / `corr_flat − corr_null`。

---

## 复现

```powershell
# U-Net 版
python -m SunspotsReconstruct --dataset report_v2 --split validation `
    --window 20240816_120000 --n-frames 4

# DDPM 版（同样的窗，同样的 PINN token）
python -m SunspotsReconstruct_DDPM --dataset report_v2 --split validation `
    --window 20240816_120000 --n-frames 4

# 逐像素等价性验证
python -m SunspotsReconstruct_DDPM.verify_parity --window 20240816_120000
```

必须在 `F:\project_2026` 下用 `-m`：包内是相对导入，上游模块又是 bare `import config`，
直接跑脚本会让两个工程的 `config` 串在一起。
