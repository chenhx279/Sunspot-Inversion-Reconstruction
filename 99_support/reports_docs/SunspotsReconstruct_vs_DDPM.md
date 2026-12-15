# SunspotsReconstruct 与 SunspotsReconstruct_DDPM 对比报告

> 第 6 节讲原理（公式 + 代码位置 + 关键常数）。更完整的逐步流程与推导见
> [SunspotsReconstruct_原理与步骤.md](./SunspotsReconstruct_原理与步骤.md)。

> 结论先行：两者共用同一条「光变曲线 → PINN 黑子参数 → 渲染器 → 240×240 日面图」链路，
> 唯一区别是第二段渲染器（监督 U-Net vs 像素空间 DDPM）。PINN 段完全一致，
> 差异全部来自渲染器；而两种渲染器的失败模式**互补**：U-Net「太浅」，DDPM「够黑但位置不对」。

---

## 1. 共同部分：光变曲线 → 黑子参数（PINN）

两端输入都是 16 帧 × 12 h 的光变窗口（7.5 天）：

1. **口径换算**：数据集里的 `data` 是 z-score，按各自 `reference`（0 或 1）还原成
   `dF_rel`（亏损为正）。两套 z-score 口径混用会让面积差一个量级。
2. **PINN 反演**（`solar_dataset/pinn_lc`，未改动）：把光变拟合为黑子致暗模型，
   逐源输出 `(CMD, lat, A_u, A_p)`，再经 `to_sora_condition` 转成逐帧 token `T×46`。
3. 同时给出光变拟合 R²、Fisher 1σ、以及 `amplitude_out_of_domain` 等有效性标记。

这一段在两个工程里是**逐位相同**的：30 窗实测 `gt_px` 中位 147.5、`amp` 5.00e-04、
`flux R²` 0.988，两包完全一致。所以后续任何差异都不可能来自反演端。

## 2. SunspotsReconstruct：掩膜条件 + 监督 U-Net

```
tokens → build_spot_mask → (T,240,240) 掩膜 → /max 归一化
       → make_input: (T,5,240,240) = [t-2, t, t+2, disc, flux]
       → Spot U-Net (~0.84 M 参数, 3 通道输出)
       → fix_offdisc: 盘外天空钉到 -1.0
```

- **原理**：
- **特点**：一次前向 ≈ 0.1 s；输出是条件均值，稳定、可复现。
- **结构性弱点**：黑子像素在整盘占比极低（0.2% 量级），SmoothL1 的最优解是条件中位数，
  所以模型倾向「不画」——盘内最深预测只到 −0.40，够不到报告阈值 −0.60。

## 3. SunspotsReconstruct_DDPM：掩膜条件 + 像素空间扩散

```
同一条 PINN 链路（原样复用）
       → spot_raster.raster(area_scale=1.0) 掩膜
       → 像素空间 DDPM: cond = [-2/0/+2 掩膜, disc, 逐帧 flux]（5 通道 concat）
       → v-pred / cosine / T=1000 / DDIM 50 步 / η=0
       → 240×240 重建图（T 帧）
```

- **原理**：在 240×240 像素空间做条件扩散，去噪器就是同一套 4 级 U-Net
  （输入 5→6 通道，多一个 `x_t`），时间步与光变曲线都通过 FiLM `h*(1+γ)+β` 注入。
  条件用 **concat 而非 cross-attention**，避免低分辨率 latent 把稀疏黑子稀释掉。
- **关键点**：扩散采样的是 `p(x|c)` 的**一个样本**而非条件均值，因此黑子可以一次采样到饱和；
  但它不负责修定位。
- **代价**：单窗渲染 ≈ 6.2 s（DDIM 50 步 × 2 次确定性抽样取均值），比 U-Net 慢约 60 倍；
  `--seed-avg 1` 时 3.1 s（约 30×），但重建面积大一个量级，见 §5。
- **等价性**：`verify_parity.py` 证明其采样结果与 DDPM 工程自带评测器**逐像素相等**
  （两窗 `max|a-b| = 0`），84 窗指标也与 `DDPM/RESULTS.md` 主表逐位相同。

## 4. 对比

| 维度         | SunspotsReconstruct（U-Net）     | SunspotsReconstruct_DDPM                           |
| ------------ | -------------------------------- | -------------------------------------------------- |
| 渲染器       | 监督回归 U-Net                   | 像素空间条件 DDPM（DDIM 50 步）                    |
| 学习目标     | 条件均值 `E[x\|c]`              | 条件分布的一个样本 `x ~ p(x\|c)`                  |
| 条件注入     | 5 通道 concat                    | 6 通道 concat + FiLM（时间步、光变）               |
| 单窗耗时     | ≈ 0.1 s                         | ≈ 6.2 s（约 60×；`--seed-avg 1` 时 3.1 s / 30×） |
| 确定性       | 确定性                           | η=0 + 固定 seed，确定性                           |
| 训练收敛     | 已收敛                           | 32 epoch 时 v-mse 0.124→0.034，**远未收敛** |
| 主要失败模式 | **幅度不足**（画不出黑子） | **条件对齐失败**（画了但位置不对）           |

## 5. 效果（同一批 30 个 2024 峰期验证窗）

DDPM 列的采样口径是 `DDIM 50 步、seed 0、eta 0、2 次确定性抽样的均值`（`--seed-avg 2`，
本包默认值）；`pred_px` / `min_inner` 换成单次采样（`--seed-avg 1`）时是中位 53.5（均值 65.6）、
−1.154。两个口径不能混引。

| 指标                           | U-Net            | DDPM                   | 读法                       |
| ------------------------------ | ---------------- | ---------------------- | -------------------------- |
| `gt_px` 中位 / 最大          | 147.5 / 282      | 147.5 / 285            | 输入一致（最大值的 3 px 差是盘口径，见下注） |
| `pred_px` 中位（均值）       | 7.5              | **17.5（25.7）** | DDPM 会画暗像素，U-Net 基本不画 |
| 盘内最深值 `min_inner`       | −0.40（未过阈） | **−0.770**      | 30/30 窗越阈；单次采样时是 −1.154（比天空还暗） |
| 跨过 −0.60 的窗数             | 少数             | **30 / 30**      | 越阈 = 够深，不等于画对     |
| `iou`（rim-free @ −0.60）   | 0.005            | 0.002                  | 都≈0                      |
| **`iou_best`**         | **0.014**  | 0.006                  | 都≈0，DDPM 更差           |
| **`contrast_matched`** | **+0.006** | **−0.003**      | DDPM 为负 = 黑子处反而更亮 |
| `corr_flat − corr_null`     | +0.007           | +0.019（中位 +0.011） | 定位证据都≈0（两个渲染器都是 17/30 窗为正） |

DDPM 在全部 84 个验证窗上的口径：`iou_best` 0.017、`contrast_matched` +0.001、
`pred_px` 60.7、`gt_px` 139.7、PSNR 17.74 dB。**这一行是 `--seed-avg 1`**——上游
`eval_variants.py` 本身就是单次采样，`verify_parity.py` 为了逐像素对齐必须钉住 1，
所以它与上面 30 窗的默认口径（`2`）不是同一把尺子。

> 注意：上游 `frame_metrics` 的 IoU（U-Net 0.193 / DDPM 0.154）含临边环，
> 主要度量「临边环画得像不像」，**不能引用**。只能引用 `contrast_matched`、
> `iou_best` 与 `corr_flat − corr_null`。
>
> `gt_px` 最大值 285 vs 282 与个别窗的代表帧号差异，只来自两边"rim-free 盘"的取法不同
> （本包 `disc_mask` 腐蚀 8 px，U-Net 版用另一套 limb-ring 排除法）。同一份 GT 缓存、
> 同一 `load_gt`，是口径差异而非 bug。

## 6. 数学原理

### 6.1 共同的第一段：PINN 反演（两包完全相同）

**① 欠定程度。** 每个黑子群 $s$ 在每一帧 $t$ 有 4 个参数（经度、纬度、本影面积、半影面积）。
取 $N_{\max}=3$、$T=16$，即 $3\times16\times4=192$ 个未知量，而观测只有 16 个标量 ——
单帧 SNR 仅约 1.4（噪声底 $1.05\times10^{-5}$）。这不是"需要更好的网络"，而是信息论层面的欠定，
所以下面每一层约束都是可解的必要条件。

**② 可微正演器（无学习参数，`forward_lc.py`）。**

$$
\hat{\delta F}(t)=\sum_{s}\alpha_{\text{eff}}\,A_s(t)\,\Phi\!\big(\mu_s(t)\big),\qquad
\mu_s(t)=\sin b_s\sin B_0+\cos b_s\cos B_0\cos(\lambda_s-L_0)
$$

$\mu$ 是黑子相对日心的方向余弦（盘心 $\mu=1$、临边 $\mu\to0$），$\Phi(\mu)$ 是临边昏暗因子
（标定为 $\Phi=1-(1-\mu)^{1.915}$，且固定 $\Phi(1)=1$ 以免与 $\alpha_{\text{eff}}$ 不可分），
$\alpha_{\text{eff}}=0.325$ 把面积换算成相对通量亏损。网络只需要拟合 4 个物理量，
不必自己发现这条定律。

**③ 硬约束（写进参数化，不可能违反；`model_lc.py`）。**

| 约束         | 实现                                                   | 物理含义                                                                    |
| ------------ | ------------------------------------------------------ | --------------------------------------------------------------------------- |
| 面积非负     | `au, ap = softplus(·)*1e-3`                         | 面积是正量                                                                  |
| 活动带       | `lat = 40°·tanh(·)`                               | 黑子只在 ±40° 内出现                                                      |
| 源间最小间隔 | `gap = 20° + softplus(·)`，再 `cumsum`           | 20° 内视为同一群；**结构上**保证升序、不塌缩                         |
| 共转锚定     | `dphi -= dphi[:, :1]`                                | $\phi(t_0)=0$，消掉相位自由度                                             |
| 背面解排除   | `clamp_cmd = ±90°`（窗内 $L_0$ 跨度 < 300° 时） | 黑子在日面背后对通量无贡献                                                  |
| 经度用共转量 | `lon = φ0 + dφ`（`LON_L0_COEF=0`）               | $\Lambda$ 近似常数；写成 $\Lambda-L_0$ 会产生 $2L_0$ 锯齿（历史 bug） |
| 时间光滑     | $q(t)$ 是傅里叶特征 + 3 层 MLP 的连续函数            | 自由度从 192 降到网络参数量级                                               |

**④ 软物理损失（`losses_lc.py`，权重见 `config_lc.py`）。**

$$
\mathcal L=\underbrace{\lambda_d\Big\|\tfrac{\hat{\delta F}-\delta F_{\text{obs}}}{\sigma}\Big\|^2}_{\chi^2,\ \lambda_d=1}
+\underbrace{\lambda_o\mathcal L_{\text{ode}}}_{\lambda_o=1}
+\underbrace{\lambda_s\mathcal L_{\text{smooth}}}_{\lambda_s=0.1}
+\mathcal L_{\text{reg}}
+\lambda_{\text{sep}}\mathcal L_{\text{sep}}
+0.05\,\mathcal L_{\text{area}}
$$

| 项                             | 形式                                                                                                        | 作用                                                  |
| ------------------------------ | ----------------------------------------------------------------------------------------------------------- | ----------------------------------------------------- |
| $\mathcal L_{\text{ode}}$    | $\overline{((\mathrm d\phi/\mathrm dt-1.31)/10)^2}$                                                       | 共转经度守恒；残差 1.31 °/day 是 15 个单群段实测     |
| $\mathcal L_{\text{smooth}}$ | 面积/纬度的二阶时间差分 $/\mathrm dt^4$                                                                   | 黑子演化是慢过程，不该逐帧抖动                        |
| $\mathcal L_{\text{reg}}$    | $\mathrm{softplus}(\lvert b\rvert-40°)$ + $\lvert A_u/(A_u+A_p)-0.3333\rvert$ + 半球一致（仅 $n=1$） | 活动带、本影半影比、同窗同半球                        |
| $\mathcal L_{\text{sep}}$    | $\mathrm{relu}(20°-\theta)^2$                                                                            | 数据项对"两源靠拢"几乎无阻力，实测会塌成一个          |
| $\mathcal L_{\text{area}}$   | $\lvert\log A(t_0)-\log A_{\text{seed}}\rvert^2$，仅 $n>1$                                              | 只在首帧把面积拉向初值，防某源被压到 0 或吃掉全部亏损 |

**⑤ 输出前的两道门与 token 编码。** 可见性 $\mu>0.10$（临边源在图上几乎不可见，且上游条件空间
没有这种样本）、可检出性 SNR $>3.0$（实测 41% 的解放到经度边界且面积低一个量级，那是"没有
可检出黑子"时优化器的退化停靠点）。通过后写成 $T\times46$：
`[n_groups, (λ/90°, b/90°, √(A/A_p99))×15]`，$A_{p99}=1191.4$ MSH。
注意第 0 格 `n_groups` **渲染器从不读取**（`build_spot_mask` 从索引 1 开始、占用判据是 `A>0`），
想"多画一个黑子"必须改面积格。

**⑥ 一个必须承认的边界。** 先验让解**唯一**，不等于让解**正确**：
Fisher 1σ 为经度 $\pm82°$、纬度 $\pm143°$（面积 $\pm22\%$），把 $\Phi\equiv1$ 后 379 个窗口
（共 412 个）**全部奇异**。也就是说 PINN 交出的是**物理可行解**，不是**位置正确的解** ——
这既是下游"定位对不上"的上游来源之一，也是第 5 节里 `flux R²=0.988` 与 `iou_best≈0`
能同时成立的原因。

### 6.2 U-Net 版（SunspotsReconstruct）

**① 掩膜光栅化。** 每个黑子群画成一个二维高斯斑（`spot_raster.py`，与 `build_spot_mask`
数值等价，最大误差 $2.4\times10^{-7}$）：

$$
M(\mathbf p)=\max_s\ a_s\exp\!\left(-\frac{\|\mathbf p-\mathbf c_s\|^2}{2\sigma_s^2}\right),\qquad
\sigma_s=\mathrm{clip}\!\left(R_{\text{disc}}\sqrt{\frac{A_s\,\mu_s}{A^{\text{proj}}_{p99}}},\,0.55,\,60\right)
$$

$$
\mathbf c_s=\big(C-R\cos b_s\sin\lambda_s,\; C-R\sin b_s\big),\qquad R=0.476\cdot240=114.2\ \text{px}
$$

然后归一化 $\hat M=M/(\max M+\epsilon)$，$\max$ 取**整窗**（16 帧共用同一个除数）。
这一步决定了两件事：

- 掩膜是**弱信号**——只有峰值斑≈1，其余像素成比例缩小；
- 整体增益解析地无效：

$$
\frac{g\,M}{\max(g\,M)}\equiv\frac{M}{\max M}
$$

所以 $g$ 在 U-Net 路径上**恒等无效**（实测 $g{=}1$ 与 $g{=}20$ 输出差 $2\times10^{-6}$）。
唯一真正改变掩膜的是 `area_scale`（改 $\sigma_s$），而训练时它就是 1.0。

**② 条件与网络。** 输入为 5 通道：

$$
x_t=\big[\hat M_{t-2},\ \hat M_t,\ \hat M_{t+2},\ D,\ c_t\big]\in\mathbb R^{5\times240\times240}
$$

$D$ 是日面圆盘掩膜（几何量），$c_t$ 是亮度通道 —— 上游 `make_input` 写的是**整窗均值**
`flux.mean()` 铺满全图（已知缺陷 B：16 个值跨度可达 0.25，取均值丢掉曲线的上升/下降/相位，
网络无法区分第 0 帧与第 15 帧；本包按"不改上游"的约束原样保留）。

4 级 U-Net（`base=32`，≈0.84 M 参数）：`Conv3×3–GroupNorm(8)–SiLU` 两层一块，
通道 $5\to32\to64\to128\to128$（bottleneck），`avg_pool2d(2)` 下采样、
`interpolate(nearest,2)` 上采样、跳连拼接，最后 $1\times1$ 卷积并加一个可学习标量基线：

$$
\hat y = b_0 + \mathrm{Conv}_{1\times1}(h_1),\qquad b_0\in\mathbb R
$$

交付 checkpoint 是 3 通道头（当年训练的遗留），`load_any` 取三通道平均成一通道
（实测三通道最大差 0.15，等价）。

**③ 损失。**

$$
\mathcal L_{\text{unet}}=\mathbb E\Big[w(\mathbf p)\,\mathrm{SmoothL1}_{\beta}\big(\hat y-y\big)\Big]
+0.5\,\mathcal L_{\text{grad}}+\lambda_b\big|\overline{\hat y}_D-\overline{y}_D\big|
+\lambda_{\text{depth}}\mathcal L_{\text{depth}}
$$

$$
\mathrm{SmoothL1}_\beta(e)=\begin{cases}e^2/(2\beta),&|e|<\beta\\ |e|-\beta/2,&\text{otherwise}\end{cases}
,\quad \beta=0.1
$$

| 项                           | 默认                          | 作用                                                          |
| ---------------------------- | ----------------------------- | ------------------------------------------------------------- |
| $w$                        | 真值黑子 20 / 盘外 2 / 其余 1 | 把注意力压到稀疏黑子上，同时约束天空                          |
| $\mathcal L_{\text{grad}}$ | 权重 0.5                      | 匹配一阶差分，保临边与黑子边缘                                |
| $\lambda_b$                | 0（可选）                     | 对齐盘内均值，抵消稳健损失的系统偏置                          |
| $\lambda_{\text{depth}}$   | 0（可选）                     | 单向平方 $\mathrm{relu}(\hat y-(y+0.05))^2$，只罚"比真值亮" |

训练：Adam `lr=5e-4`、batch 8、60 epoch（脚本默认）；交付权重训了 150 epoch。

**④ 为什么会「太浅」——这是数学结果，不是调参失误。**
对固定条件 $c$，逐点最小化 $\mathbb E[|y-\hat y|\mid c]$ 的解是**条件中位数**
$m(c)$，而非条件均值。黑子只占盘面约 $0.2\%$，因此

$$
P(y\le-0.6\mid c)\ll\tfrac12\ \Longrightarrow\ m(c)\approx\text{宁静光球值}\ (\approx-0.05)
$$

即"逐点最优"的解天然不会画出深黑子；实测盘内最深仅 $-0.40$，够不到阈值 $-0.60$。
更关键的是 $iou_{\text{best}}$ 对单调变换尺度等变（阈值随预测分位数自适应），
所以事后拉伸 $k=4$（$-0.40\to-1.33$）也不能改善它 —— 证明问题不在阈值，
而在"该暗的地方没暗"。深度损失项能把它救回来一部分（$iou@\text{thr}$ 从 0 到 0.041），
但代价是 `pred_px` 变成真值的 4 倍（压暗整盘），且只在训练窗上有效。

### 6.3 DDPM 版（SunspotsReconstruct_DDPM）

**① 前向扩散。** 训练步数 $T=1000$，cosine 调度（Nichol–Dhariwal，$s=0.008$）：

$$
\bar\alpha_t=\frac{f(t)}{f(0)},\qquad
f(t)=\cos^2\!\left(\frac{t/T+s}{1+s}\cdot\frac{\pi}{2}\right),\qquad
q(x_t\mid x_0)=\mathcal N\!\big(\sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t)\mathbf I\big)
$$

**② v-参数化。** 不预测 $\epsilon$ 也不预测 $x_0$，而预测

$$
v=\sqrt{\bar\alpha_t}\,\epsilon-\sqrt{1-\bar\alpha_t}\,x_0,
\qquad
\mathcal L_{\text{ddpm}}=\mathbb E_{x_0,c,t,\epsilon}\big\|v_\theta(x_t,t,c)-v\big\|^2
$$

逆变换（采样时逐帧解析回代）：

$$
\hat x_0=\sqrt{\bar\alpha_t}\,x_t-\sqrt{1-\bar\alpha_t}\,v_\theta,\qquad
\hat\epsilon=\sqrt{\bar\alpha_t}\,v_\theta+\sqrt{1-\bar\alpha_t}\,x_t
$$

用 $v$ 而不是 $\epsilon$：在 $t\to0$（噪声很小时）$v$ 的尺度有界，不需要重要性采样就能
让低噪声段的损失正常。训练：AdamW `lr=2e-4`、`weight_decay=1e-4`、batch 6、40 epoch
（CosineAnnealing，梯度裁剪）。实测只跑了 32 epoch，`v-mse` 从 0.124 降到 0.034 仍在下降 ——
**这是"未收敛"，不是"扩散不行"**。

**③ 条件注入。** 去噪器就是 6.2 的同一套 4 级 U-Net（**架构相同**，所以"回归 vs 扩散"的对比
不含容量差异），输入改为 6 通道（多一个 $x_t$），参数量 ≈1.19 M：

$$
\text{in}_t=\big[x_t,\ \hat M_{t-2},\ \hat M_t,\ \hat M_{t+2},\ D,\ c_t\big]
$$

$c_t$ 是**该帧自己的**亮度值（不是窗口均值），并且整条 16 点曲线另走 FiLM 通路 ——
这是它相对 6.2 的两处实质差异（逐帧光变、显式曲线通路）。

**条件用 concat，不用 cross-attention**：原项目的 latent 扩散把 240² 压到 30²，
黑子只占 28/900 个 cell，零化它们只带来 1.6× 背景变化 —— 条件在网络看到之前就被稀释了。
全分辨率拼接没有这个问题。

时间步与整条 16 点光变曲线都通过 FiLM 注入每个块（7 个块，宽度 $32/64/128/128/64/32/32$）：

$$
h\leftarrow h\,(1+\gamma)+\beta,\qquad
\gamma=\gamma_{\text{time}}(t)+\gamma_{\text{curve}}(c_{1:16}),\qquad
\gamma=\tfrac12\tanh(\cdot)\in[-0.5,\,0.5]
$$

$\gamma_{\text{time}}$ 走「正弦位置编码(128) → MLP」；$\gamma_{\text{curve}}$ 走「16→64→64→2Σw」。
两路相加后共用同一个 FiLM 公式。$\gamma$ 有界 ±50% 是必需的：无界增益在这个学习率下前几百步
就发散。

**④ DDIM 采样（$\eta=0$，确定性）。**

$$
x_{t-1}=\sqrt{\bar\alpha_{t-1}}\,\hat x_0
+\sqrt{1-\bar\alpha_{t-1}-\sigma_t^2}\;\hat\epsilon+\sigma_t z,
\qquad
\sigma_t=\eta\sqrt{\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}}\sqrt{1-\frac{\bar\alpha_t}{\bar\alpha_{t-1}}}
$$

$\eta=0\Rightarrow\sigma_t=0$，于是每一步都是纯确定性映射 $\hat x_0,\hat\epsilon\mapsto x_{t-1}$；
时刻取自 $\mathrm{linspace}(999,0,51)$ 去重降序（即 50 步、51 个时刻点），
起点的 $x_T\sim\mathcal N(0,I)$ 由固定 seed 生成。
所以同一窗口 + 同一 seed 必然得到同一张图 —— 这是 `verify_parity.py` 能要求
**逐像素相等**而不是容差比较的前提。

**⑤ 为什么它能「画黑」，却不能「画对地方」。**
扩散采样的是 $p(x\mid c)$ 的**一个样本**而不是它的均值/中位数，样本不受中位数约束，所以黑子可以
一次采到饱和（`--seed-avg 1` 实测 30/30 窗越过 $-0.60$，最深 $-1.154$，比天空还暗；
把 2 次确定性抽样取均值后中位仍是 $-0.770$、暗像素中位从 53.5 收到 17.5，`iou_best`
反而从 0.008 掉到 0.006 —— 平均掉的是噪声，不是"命中"）。
但采样结果由整条分布决定：盘面统计先验（临边昏暗、颗粒状纹理）的能量远大于"掩膜指定
位置变暗"这一项，而条件只占输入 6 个通道中的 3 个，且在训练中被整窗 $/\max$ 归一化成弱信号。
于是

$$
p_\theta(x\mid c)\approx p_\theta(x\mid c_t)\ \text{+ 微弱掩膜修正}
\;\Longrightarrow\;
\arg\text{sample}\ \text{位置与掩膜弱相关}
$$

这正是实测的 `contrast_matched = −0.003`（黑子该出现的地方反而更亮）与 `iou_best = 0.006`（单次采样 0.008）。
**所以扩散修的是"幅度"，代价是"定位"** —— 两个失败模式互补，恰好说明瓶颈在
条件对齐（掩膜条件强度、训练期位置增广），而不在生成范式本身。

### 6.4 统一看：两种失败模式是同一个瓶颈的两个侧面

把两个渲染器写成同一个估计问题就清楚了。记真值条件分布为 $p(y\mid c)$，两者分别取它的

|       | 取什么                                                                          | 数学后果                                                                                       |
| ----- | ------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| U-Net | 逐点条件中位数 $m(c)=\arg\min_{\hat y}\mathbb E[\lvert y-\hat y\rvert\mid c]$ | 黑子是 $p(y\mid c)$ 的**左尾**（占比 0.2%），中位数落在宁静值附近 ⇒ 幅度不足          |
| DDPM  | 一个样本 $\hat y\sim p_\theta(y\mid c)$                                       | 左尾能采到 ⇒ 幅度够；但样本位置由 $p_\theta$ 整体形状决定 ⇒ 若条件弱，位置就由盘面先验主导 |

两支的误差都能写成「条件信号 vs 先验能量的竞争」：

$$
\underbrace{\frac{\text{条件项能量}}{\text{盘面先验能量}}}_{\text{两个工程都偏小}}
\;\Longrightarrow\;
\begin{cases}
\text{U-Net: 中位数被 99.8\% 的安静像素拉走}\\[2pt]
\text{DDPM: 采样位置被盘面统计拉走}
\end{cases}
$$

而这个比值偏小有三个具体来源，都在**数据管线**里，不在模型里：

1. **掩膜被整窗 $/\max$ 归一化**。只有峰值斑≈1，面积小的黑子（$A\ll A_{p99}$）峰值远小于 1，
   进网络时已经很弱；`area_scale` 又能改变 $\sigma$ 但不改变这个相对强度。
2. **掩膜只占 6 个输入通道中的 3 个**，其余是盘面、亮度、噪声帧；卷积第一层没有任何机制
   保证"先看掩膜"。
3. **训练期没有位置增广**（`--aug-shift` 默认 0：实测把掩膜平移而真值不动会在同一轮内让
   `iou_best` 从 0.045 单调衰减到 0.008，等于拆掉唯一要学的空间对应），所以模型能记住
   "这组掩膜→这张图"的配对，却学不到可迁移的 `掩膜→变暗` 映射 —— 这正是
   "训练窗 `iou_best` 0.093、未见窗 0.029"的来源。

**因此要修的是这三处**（条件强度、通道配比、位置增广需同步移动目标图），
而不是继续调 PINN、换指标或加大网络。扩散还有一层前提：它现在只训了 32 epoch
（命中 1/84 个窗），在拿到收敛曲线之前不能据此判定扩散范式本身不行。

## 7. 结论

1. **PINN 段是干净的**：两端输入统计量逐位相同、光变拟合 R² 0.988，瓶颈不在反演。
2. **瓶颈在渲染端，且换渲染器没有解决问题**，只是把失败模式从「太浅」换成「错位」。
3. **DDPM 的结构性优势（一次采样到饱和）确实生效**，但代价是丢掉空间对应：
   它生成的是「统计上像日面」的图，而不是「黑子在 PINN 指定位置」的图。
4. **下一步应修条件对齐**（掩膜条件强度、训练时的位置增广需同步移动目标图），
   而不是继续调 PINN 或换指标；同时扩散需更长训练预算才谈得上公平比较
   （32 epoch 时命中率 1/84，尚未收敛）。
