# PINN 开发任务书（方案一：一维光变曲线 → 黑子参数反演）

> **本文件是什么**：一份可直接交给编码 Agent 的任务书。它在 `03_方案一_详细任务设计.md` 的"模型设计"之上，补上**用真实数据实测出来的物理标定值与数据接口细节**——这些是设计文档里没有、但实现时一定会踩坑的部分。
> **前置阅读**：`03_方案一_详细任务设计.md`、`04_数据集处理方案_solar_dataset.md`、`05_数据集管线运行说明.md`
> **更新日期**：2026-10-04
> **对应项目**：`f:\project_2026\solar_dataset\pinn_lc\`（已实现，可作为参考实现）

---

## 🚀 速览：30 秒看懂要做什么

### 一句话任务

> 给一段 **56 帧（@24h）的标量光变曲线** $\Delta F_\text{rel}(t)$，训练一个**连续时间 PINN**，反演出**主导黑子群的时变参数** $\mathbf q(t)=(\lambda,\phi,A_u,A_p)$。
> 训练靠三样东西：① 一个**可微解析正演器**把参数渲染回**一维光变曲线**；② **共转 ODE**；③ **经验正则**。

```
输入: dF_rel(t) ∈ R^56              输出: q(t) = (lon, lat, A_u, A_p) × 56 帧
        │                                      ▲
        │        ① 正演器（可微、无参数）        │
        └────────► 一维光变曲线 ──► L_data ────┤
                                               │
            ② 共转 ODE（dφ/dt ≈ +1.31°/day）─► L_ode
            ③ 经验正则（纬度带/面积比/半球）──► L_reg
```

### ⚠️ 最重要的一条：观测是什么

**观测 = 每帧一个标量。** 没有 $(56,512,512)$ 的场，不要为它写代码。

- 数据集：`processed/08_lightcurve/`
- 每个窗口：**56 个标量** `dF_rel`
- 若你看到任何"渲染 512×512 ΔI 场再比残差"的设计，那是**错的**，直接跳过。

> **负结果预告（必须写进结论）**：一维观测下，**位置在数学上不可辨识**
> （Fisher 1σ：经度 $\pm82.1^\circ$、纬度 $\pm143.1^\circ$，条件数 $1.1\times10^3$）。
> 本任务书的交付标准是**诚实量化**这三个参数的误差，**不是**"把位置调到很小"。

### 要写的文件

| 文件 | 一句话职责 | 难度 |
|---|---|---|
| `config_lc.py` | 所有路径/常数/开关集中在这里 | ⭐ |
| `geometry_lc.py` | $\mu$ 计算、共转经度 $\varphi=\phi-2L_0$、`wrap180` | ⭐⭐ |
| `phi_lc.py` | 读 `phi_calib.json`，$\Phi(\mu)$ 求值 + 消融开关 | ⭐ |
| `forward_lc.py` | **参数 → 一维光变曲线**（核心） | ⭐⭐ |
| `model_lc.py` | PINN 网络（$t$ → 4 个物理量） | ⭐⭐ |
| `losses_lc.py` | 数据 / ODE / 平滑 / 正则 | ⭐⭐ |
| `data_lc.py` | 读 `windows.jsonl`、真值、相位锚点 | ⭐ |
| `train_lc.py` | 逐窗反演主程序 | ⭐⭐⭐ |
| `evaluate_lc.py` | 指标 + 消融对比 | ⭐⭐ |
| `identifiability.py` | Fisher 信息 → 逐参数 1σ 界 | ⭐⭐⭐ |
| `oracle_area.py` | 位置先知诊断 | ⭐⭐ |
| `plot_lc.py` / `selfcheck_lc.py` | 出图 / 自检 | ⭐⭐ |

### 五个最容易踩的坑

| # | 坑 | 正确做法 |
|---|---|---|
| 1 | 用**全盘均值** $\overline{\Delta I}$ 当观测 | 它有 $+8.5\times10^{-4}$ 的 DC 偏置 → 用黑子像素受限积分 |
| 2 | 把 $\Phi(\mu)=\frac{3\mu+2}{3}$ 乘进正演 | 数据裁决 **$\Phi\equiv1$** 略优；为保留位置通道采用 **sat** 形式 $\Phi=1-(1-\mu)^q$ |
| 3 | 面积比正则目标用 0.2 | 实测中位是 **0.3333** |
| 4 | 面积头 bias 取 0 | $\text{softplus}(0)\times10^{-3}=6.9\times10^{-4}$，比真实面积大 30× → 模型会"放大面积+推到边缘"作弊；bias 设为 $\approx-3.91$ |
| 5 | 宁静基线用 `min_periods=60` | **会伪造 26× 的假亏损** → 必须用 170（数据侧已修，勿改回） |

---

## 〇、角色设定与总目标

你是深度学习 / 计算物理工程师。

**总目标**：在已有的数据集产物之上，实现方案一的 PINN 逆问题求解器。

**必须交付的三件东西**

| # | 交付物 | 说明 |
|---|---|---|
| 1 | **可微正演器** `forward_lc.py` | 参数 → 一维光变曲线。解析式、无学习参数、可微、CPU 可跑 |
| 2 | **PINN 反演器** `model_lc.py` + `train_lc.py` | $t\mapsto\mathbf q(t)$，**逐窗独立反演** |
| 3 | **标定/评估** `evaluate_lc.py` + `identifiability.py` + `oracle_area.py` | 输出能写进论文的定量结论 |

---

## 一、硬性约束（违规即视为失败）

| # | 约束 |
|---|---|
| 1 | **只读** `f:\project_2026\solar_dataset\processed\**` 与 `f:\project_2026\recognition\**`。**禁止**修改/删除/重跑 `01_*`~`09_*` 数据管线 |
| 2 | **禁止**重跑 FITS 读取 / 降采样 / ΔI 计算 / 黑子识别 / 光变曲线构建。所有输入从 `.csv`/`.jsonl`/`.json` 读 |
| 3 | 新增代码**全部**放 `f:\project_2026\solar_dataset\pinn_lc\` |
| 4 | **必须**用 `E:\Anaconda\envs\opensora12\python.exe` |
| 5 | 所有脚本必须支持 smoke（少量窗口/迭代、CPU 可跑通），且 **< 60 s** |
| 6 | 用 `sys.stdout.reconfigure(encoding="utf-8", errors="replace")`，支持 `--log <file>` |
| 7 | 张量优先 float32；随机种子固定（`--seed`，默认 0） |
| 8 | **不用 `sunpy` 求 B0/L0/P** —— 直接用 `master_records.csv` / `lightcurve.csv` 已算好的列 |
| 9 | 中文注释；docstring 说明**输入/输出形状与单位** |
| 10 | 遇到不确定的物理/口径选择，**做成 config 开关并打印当前取值**，不要静默拍板 |

---

## 二、环境

```
E:\Anaconda\envs\opensora12\python.exe
```

python 3.10.20 / torch 2.2.2+cu121 / numpy 1.26.4 / scipy 1.15.3 / pandas 2.3.3 / matplotlib 3.10.9 / astropy 6.1.7 / cv2 4.9.0

> ⚠️ 该环境**没有 scikit-learn**（需要就 pip 装或改 numpy 实现）
> **显存**：RTX 4060 Laptop 8 GB。模型很小（9,220 参数），但**逐窗反演 = 412+ 个独立优化问题** → 必须**串行逐窗 + 断点续跑**，禁止把所有窗口张量一次性驻留显存。

---

## 三、数据接口（只读）

### 3.1 主数据集 `processed/08_lightcurve/`

#### `lightcurve.csv`（1410 行，逐帧）

| 列 | 单位 | 说明 |
|---|---|---|
| `T_REC` | str | 时间戳 |
| `date` | str | 日期 |
| `split` | {train,test,buffer} | 划分 |
| `F_raw` | f32 | 全盘积分 |
| `F_bg` | f32 | 宁静基线（181d 居中滚动中位数） |
| **`dF_rel`** | f32 | **相对亏损（观测）** $=(F_\text{raw}-F_\text{bg})/F_\text{bg}$ |
| **`bg_ok`** | bool | **基线可靠；False 的边缘帧禁止入窗** |
| `has_spot` | bool | 有无黑子 |
| `n_groups` | int | 群数 |
| `dom_lon`,`dom_lat` | deg | 主导群经纬度（Stonyhurst） |
| `dom_area_umbra_frac`,`dom_area_penumbra_frac`,`dom_area_spot_frac` | — | 主导群面积占比 |
| `dom_tilt_deg` | deg | 主导群倾角 |
| `B0`,`L0`,`P` | deg | 观测几何 |
| `a_total`,`a_umbra_total` | — | 全盘黑子/本影面积占比 |
| `mu_dom` | — | 主导群投影余弦 |
| `dom_share` | — | $A_\text{dom}/A_\text{total}$ |

#### `windows.jsonl`（444 行，窗口）

每行一个 56 帧窗口：帧的 `T_REC` 列表 + 索引 + 真值序列 + 几何序列 + `clean1`（= `dom_share` 中位 ≥ 0.8）。

#### `phi_calib.json`

$\Phi$ 形式（`sat`）、$q=1.9152$、$\alpha_\text{eff}=0.3251$、train/test $R^2$。

### 3.2 辅助真值

- `processed/06_master_records/master_records.csv`：逐帧真值 + `B0/L0/P`（`lightcurve.csv` 已并进去）
- `processed/05_delta_intensity/dI_metadata.csv`：`T_REC,I0,dI_min,dI_max`（**仅标定用**）

---

## 四、实测标定值（§4 为准，与设计文档冲突时以本节为准）

| 量 | 值 | 来源 |
|---|---|---|
| $\alpha_\text{eff}$ | **0.3251** | 训练块 LS |
| $\Phi(\mu)$ | **sat**：$1-(1-\mu)^{1.9152}$ | 训练块拟合 → 测试块裁决 |
| $d\varphi/dt$ | **$+1.31\ ^\circ/\text{day}$** | 15 个单群连续段（$\pm0.02$） |
| $A_u/(A_u+A_p)$ | **0.3333** | 实测中位 |
| $\sigma_\text{obs}$ | **$1.05\times10^{-5}$** | 宁静帧 $|\Delta F|$ 中位 |
| 噪声底 vs 信号 | 噪声 $1.05\times10^{-5}$；中位黑子信号 $\sim1.5\times10^{-5}$ | 单帧 SNR ≈ **1.4–2.5** |
| `corr(a_total, dF_rel)` | **0.908**（面积线性 $R^2=0.82$） | 面积强可反演 |

**可辨识性（`identifiability.py`，必须先做）**：

| 参数 | 1σ 后验界 |
|---|---|
| 经度 | $\pm82.1^\circ$ |
| 纬度 | $\pm143.1^\circ$ |
| $\log$ 面积 | 0.217（$\pm21.7\%$） |
| 条件数 | $1.11\times10^3$ |

⇒ **位置不可辨识**。若 `--use-phi 0`（$\Phi\equiv1$），379 窗**全部奇异**。

---

## 五、物理模型与实现细节

### 5.1 正演

$$ \Delta\hat F(t) = \alpha_\text{eff}\big(A_u(t)+A_p(t)\big)\Phi\big(\mu(t)\big),\qquad \mu=\sin\lambda\sin B_0+\cos\lambda\cos B_0\cos(\phi-L_0) $$

### 5.2 共转降维

$\phi = (\varphi_0+\Delta\varphi(t)+2L_0)\bmod360$，网络输出**锚定**的 $\Delta\varphi$（$\Delta\varphi(t_0)=0$）。

### 5.3 网络

- 傅里叶时间特征 $K=4$：$[\sin(2^k\tau),\cos(2^k\tau)]_{k=1..4}$
- MLP：隐层 64 × 3 层（tanh）
- 输出头：`lon`（由 $\varphi$ 还原）、`lat`（$40\tanh$）、`au`、`ap`（$\text{softplus}\times10^{-3}$）
- **参数 9,220**；面积头 bias $\approx-3.91$

### 5.4 损失

$$ \mathcal{L}=\mathcal{L}_\text{data}+\lambda_\text{ode}\mathcal{L}_\text{ode}+\lambda_\text{smooth}\mathcal{L}_\text{smooth}+\mathcal{L}_\text{reg} $$

$\lambda_\text{ode}=1,\ \lambda_\text{smooth}=0.1$；正则含纬度带 / 面积比 0.3333 / 单半球。

### 5.5 训练

逐窗独立反演；Adam + CosineAnnealing；默认 500 epoch；`--epochs/--lr/--use-phi/--n/--seed`。

---

## 六、自检要求（`selfcheck_lc.py`，必须全 PASS）

1. $\mu$ 在日面中心 $=1$，东边缘 $=0$，背面 $<0$；
2. $\varphi\leftrightarrow\phi$ 往返一致；`wrap180(180)=-180`；
3. $\Phi(1)=1$；$\Phi$ 非平凡；消融 `use_phi=False` 时 $\Phi\equiv1$；
4. 正演对面积**线性**；对位置**有响应**；面积 ×2 ⇒ $\Delta\hat F$ ×2；
5. 所有梯度有限；
6. 损失有限；完美拟合 ⇒ 损失 ≈ 0。

---

## 七、坑清单（完整）

| # | 坑 | 后果 | 正确做法 |
|---|---|---|---|
| 1 | 全盘均值 $\overline{\Delta I}$ 当观测 | $+8.5\times10^{-4}$ DC 偏置 | 用黑子像素受限积分 |
| 2 | 误以为"必须用 512² 场残差" | 写出无法运行/无意义的代码 | 观测只有一维光变曲线 |
| 3 | $\Phi=\frac{3\mu+2}{3}$ 直接乘 | 数据已去临边昏暗 | 用 sat 形式或 $\Phi\equiv1$ |
| 4 | 面积比正则目标 0.2 | 与数据不符 | 0.3333 |
| 5 | 面积头 bias=0 | 面积初值大 30× → 作弊解 | bias $\approx-3.91$ |
| 6 | 宁静基线 `min_periods` 太小 | **伪造 26× 假亏损 + 假物理结论** | 170 + `bg_ok` 屏蔽 |
| 7 | `F_norm` 当输入 | 按 split z-score → **泄漏** | 用 `F_raw` |
| 8 | 用 `cv2.resize` 直接缩放含 NaN 图 | 日面边缘伪黑子 | 归一化卷积 |
| 9 | `RSUN_OBS` 误换为像素 | 日盘掩膜缩到 67 px | 保持角秒 |
| 10 | `crop_len=3746` 当整除 | 缩放比错误 | $k=7$（$s\approx7.32$） |
| 11 | 硬 0/1 椭圆 mask 渲染 | 梯度恒为 0 | 软指示 $\sigma((1-q)/\varepsilon)$ |
| 12 | 窗口跨 split | 100% 帧级泄漏 | 缓冲带 55 天 |
| 13 | 把"去重帧数"当样本量 | 样本量高估 7.2× | 按物理帧去重 |
| 14 | 用训练集单调性当"发现" | 假阳性 | train-fit → test-eval 模型选择 |
| 15 | 逐窗并行/全驻显存 | OOM | 串行 + 断点续跑 |
| 16 | Windows GBK 控制台中文报错 | UnicodeEncodeError | `reconfigure(utf-8)` |

---

## 八、交付验收标准

| # | 验收项 |
|---|---|
| 1 | `selfcheck_lc.py` 全 PASS |
| 2 | `train_lc.py` 能跑完 412 窗并落盘 `out/pred_phi.json` |
| 3 | `evaluate_lc.py` 输出 train/test 的**拟合 $R^2$ / 面积误差 / 位置误差** |
| 4 | `identifiability.py` 输出**逐参数 1σ 界与条件数** |
| 5 | `oracle_area.py` 输出**位置先知下的面积误差** |
| 6 | `plot_lc.py` 产出样本图与误差图 |
| 7 | 结论中**明确写出**：位置不可辨识、面积弱可辨识、单帧 SNR |

> **禁止**为了"好看"而调参掩盖不可辨识性。诚实报告比指标漂亮更重要。
