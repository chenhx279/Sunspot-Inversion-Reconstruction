# sora_bridge —— 本项目 ↔ sunspot_Sora 的数据格式桥

本项目（PINN_IC：光变曲线 → 黑子参数）负责反演黑子参数，`sunspot_Sora`
（Open-Sora 改造的扩散模型）负责由「光变曲线 + 黑子参数」重建日面图像。
本包把两者的数据格式对齐，使参数可以**直接喂给**对端的条件编码器。

```
本项目  ──flux─┐
                ├─→ PINN 反演 ─→ 黑子参数 ─→ sora_bridge ─→ sunspot_Sora
d1/d2 数据 ─────┘                                          （图像重建）
```

---

## 1. 对端格式规格（从对端源码核对，非猜测）

### 1.1 光变曲线窗口
`sunspot-with-sora/Fine_tune/datasets/construct_dataset.py`

每个窗口一个 npz，文件名 = 窗口首帧时间戳：

```
<ts0>.npz
    data          (16,)  float32   全局 z-score 后的**亮度**（亮为正）
    timestamps    (16,)  str       "YYYYMMDD_HHMMSS"
    window_idx    int
    window_size   int   = 16
    stride        int   = 8
```

窗口长度 L=16、步长 S=8、24h 采样，间隔 >1.5 天视为序列断裂。

### 1.2 黑子参数 token
`sunspot-with-sora/origin_opensora/opensora/datasets/spot_condition.py`

```
condition = [flux_0 ... flux_{T-1},  token_0(46) ... token_{T-1}(46)]

token(T=46) = [n_groups, (lon, lat, A_spot_msh) × 15]
```

归一化（常数必须与训练一致，见 `norm_stats.json`）：

| 字段 | 变换 |
| --- | --- |
| `n_groups` | `log1p(min(x,15)) / log1p(15)`，clip [0,1] |
| `lon` | `x/90`，clip [−1,1]（**Stonyhurst / CMD**，有符号，西为正） |
| `lat` | `x/90`，clip [−1,1]（有符号） |
| `A_spot_msh` | `sqrt(x)/sqrt(1191.4254)`，clip [0,3] |

群按 `A_spot_msh` **降序**；空槽全 0；**有效位标志是 `A_spot_msh > 0`**。

---

## 2. 三个必须换算的地方

### 2.1 时间戳格式
| 本项目 | 对端 |
| --- | --- |
| `2019.11.12_00:00:00.000_TAI`（`T_REC`） | `20191112_000000` |

`format.ts_from_trec()` / `format.ts_to_trec()` 双向转换。

### 2.2 通量符号
- 本项目 `dF_rel` 是**亏损**（黑子使日面变暗 ⇒ 亏损为正）
- 对端 `data` 是**亮度**（亮为正）

故 `brightness = −dF_rel`，再全局 z-score：`z = (−dF_rel − mean)/std`。
z-score 的 mean/std 是**整条序列的全局量**（不是逐窗、不是逐段）。

### 2.3 面积单位（最易错）
| 本项目 | 对端 |
| --- | --- |
| `a_total` = 全群阈值像素计数 / 日面 | `A_spot_msh` = 去投影真实面积，单位 MSH |

对端换算（`recognition/coordinate.py::pixels_to_msh`）：

```
MSH = Σ_i (px_area / μ_i) / (2πR²) × 1e6
```

本项目 `a_total` 是**投影**占日面比，且 `N_px·px_area = a_frac·πR²`，代入得

```
A_spot_msh = a_frac × 500000 / μ
```

单群时 μ 就是该群的 μ；多群时需要用面积加权平均 μ。
用对端两张表反解的 μ_eff 中位 0.727，与该式一致。

---

## 3. 用法

### 3.1 导出窗口数据集
```bash
python -m sora_bridge.export_dataset --out sora_export
```
产出 `sora_export/{training,validation}/brightness/L16-S8/<ts0>.npz` 与 `stats.json`。

### 3.2 导出黑子参数 token
```bash
# (a) 真值口径 —— 用于校验桥接、给对端做「真值条件」对照
python -m sora_bridge.export_spot_params --source truth --out sora_export

# (b) 端到端主路径 —— PINN 反演
python -m sora_bridge.export_spot_params --source pinn --out sora_export \
       --ckpt solar_dataset/pinn_lc/out/amortized_v4.pt
```

`--source pinn` 的流程是真正的桥：读每个 L16 窗口的 z-score 通量 →
还原成本项目亏损口径 → PINN 反演 → 逐帧写 token。

### 3.3 在代码里直接用
```python
import sys; sys.path.insert(0, "solar_dataset/pinn_lc")
from pipeline import SolarSpotInverter

inv = SolarSpotInverter(profile="d1", ckpt=".../amortized_v4.pt")
cond = inv.to_sora_condition(dF_rel, B0, L0, flux_z=(mean, std))
# cond["condition"] 就是喂给 sunspot_Sora 的条件向量 (T + T*46,)
```

---

## 4. 验证

```bash
python -m sora_bridge.verify
```
检查项：
1. 窗口 npz 的键/形状/dtype 与对端 `construct_dataset.py` 一致
2. token CSV 的列数与列名与对端 `spot_params_tokens.csv` **逐字一致**
3. 用对端自己的 `SpotTokenTable` 加载本包产物（最硬的验证）
4. token ↔ 物理量的往返一致性（归一化 → 反归一化）

---

## 5. 已知限制（务必阅读）

1. **32.7% 的窗口 token 全零。** `parametric` 族常把源解到日面**背面**
   （|CMD|>90°、μ<0），这类源在观测上不可见，而 `to_sora_condition`
   默认只写 μ>0.1 的源（`--mu-min`）。这些窗的条件因此是「无黑子」，
   与通量里明显的亏损**自相矛盾**。这是 PINN 侧的模型缺陷，不是桥接问题。

2. **面积 μ 取近似。** 本项目只存 `mu_dom`（主导群 μ），多群窗用它对全部
   面积做换算会有 1/μ 量级的误差（μ∈[0.33,1] ⇒ 误差 ≤3×）。

3. **窗口只有 16 帧 = 16 天。** 本项目 PINN 在 56 帧（55 天、2 个自转周期）
   上标定过；16 帧仅 0.63 个自转周期，黑子数/位置的精度会明显下降。
   若最终要按 L16 喂图，建议先用 56 帧窗口反演、再把参数写进 L16 窗口的
   对应帧（本包的 `--source pinn` 是按窗口逐帧反演，属于较保守的选择）。

4. **`n_groups` 的语义差异。** 本项目的 `n_groups` 是「窗内最大群数」的逐帧
   记录，而对端是逐帧 `recognition` 聚类结果；两者在阈值/连接准则上不同
   （对端 `group_link_factor=3.0`、`min_group_area_msh=20`）。
