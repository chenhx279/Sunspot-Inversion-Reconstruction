# SunspotsReconstruct —— 光变曲线 → 黑子参数 → 日面重建图

**一条光变曲线进去，一张图和一组黑子参数出来。**

``` 
光变曲线窗口 (16×12h)
      │
      ├─ z-score 亮度 ──────────────────────────────► UNet 的 flux 通道
      │
      └─ 换算成 dF_rel (亏损为正)
              │
              ▼
      PINN (solar_dataset/pinn_lc)           ← 未修改，仅调用
              │  逐源 (CMD, lat, A_u, A_p) + 逐帧 token (T×46)
              ▼
      黑子掩膜 build_spot_mask
              │
              ▼
      Spot U-Net (unet_delivery)             ← 未修改，仅调用
              │
              ▼
      240×240 重建图 (T 帧) + 参数表 + 有效性标记
```

两个上游项目**一行代码都没有改**。本包只做三件事：调用、数据传输、封装。

---

## 1. 装了什么

```
SunspotsReconstruct/
├── sr_paths.py      路径引导（把 pinn_lc / spot_count / unet_delivery 加进 sys.path）
├── sr_config.py     格式预设（两种 z-score 口径）、阈值、域外判据
├── sr_window.py     光变曲线窗口：npz / json / csv / 命令行数值 → 统一对象
├── sr_pinn.py       第一段：PINN 反演 → token
├── sr_unet.py       第二段：token → 图像
├── sr_cache.py      只读回退：原始数据集缺失时读 DDPM 工程的 report_v2 缓存
├── sr_pipeline.py   串联、落盘、批量统计
├── sr_report.py     有效性门 + 控制台报告 + JSON
├── sr_plot.py       面板图
├── sr_cli.py        命令行入口
├── oracle_check.py  消融：用真值 token 替换 PINN token，隔离两段各自的误差
├── sens_sweep.py    敏感性扫描：mask_scale / 归一化 / 阈值 / 事后拉伸，全文见 §4.6
├── gallery.py       把 out/ 下所有图集拼成一页 HTML（out/gallery.html）
└── out/             默认输出目录
```

## 2. 跑起来

在项目根目录下（本机为 `E:\project_2026`；**必须用 `-m`**，否则包内相对导入和
bare `import config` 会串）：

```powershell
# 验证集里的某个窗口（按目录名或索引）；--n-frames 只控制画几帧进 panel
# 原始数据集缺失时自动改读 DDPM 缓存，见 §10
python -m SunspotsReconstruct --dataset report_v2 --split validation `
    --window 20240214_120000 --n-frames 4

# 训练集（缓存在同级 DDPM 工程里）
python -m SunspotsReconstruct --dataset report_v2 --split training --window 0

# 任意 npz
python -m SunspotsReconstruct --npz "E:\project_2026\sunspot_Sora\...\20240103_000000.npz"

# 手写数值（不需要数据集）
python -m SunspotsReconstruct --values "0.41,0.37,0.28,0.16,0.02,0.13,0.11,0.08,-0.04,-0.08,-0.12,-0.20,-0.19,-0.09,-0.11,-0.26" `
    --unit z --start 20240711_120000

# 批量（默认全 split，--limit 截断）
python -m SunspotsReconstruct --dataset report_v2 --split validation --batch --limit 10
```

`SR_*` 环境变量不需要设置；路径全部由 `sr_paths.py` 从项目根推导。真正的上游代码会读
`SUNSPOT_DATA_ROOT` / `SUNSPOT_SPOT_CSV`，但只有跑上游自带脚本时才需要。

**解释器**：`E:\Anaconda\envs\opensora12\python.exe`（torch 2.2.2+cu121，Py3.10）。PINN
首次构造约 0.3 s，之后每窗推理 3–8 s（GPU）；U-Net 渲染约 0.1 s。

## 3. 输入格式

| 方式 | 说明 |
| --- | --- |
| `--npz` | 窗口 npz，读 `data` 键（16 个 z-score 亮度）。若有 `timestamps` 键则直接用；否则从**同级** `figure/.../<stem>/` 的 PNG 文件名里解析；再不行按 `--step-hours`（默认 12）从文件名合成 |
| `--json` | `{"z"|"brightness"|"values": [...16], "timestamps"|"start": ...}`，可带 `preset` |
| `--csv` | `timestamp,value` 两列，或单列数值 |
| `--values` | 逗号分隔的 16 个数，需配 `--unit z|brightness|deficit` 与 `--start` |

**采样间隔是 12 小时，不是 24 小时。** 16 帧 = 7.5 天。这条已用 PNG 文件名核对过：
`20240711_120000 → 20240712_000000 → 20240712_120000 → ...`。写 24 会得到错误的 L0，
经度全线漂移。

## 4. 最关键的一件事：两种 z-score 口径不同

两个上游项目的 `npz['data']` **不是同一个物理量**：

| 数据集 | `data` 是什么 | 换算 dF_rel（亏损为正） |
| --- | --- | --- |
| `sora_export`（PINN 自己的域，2017–2020） | 零基**亮度异常** `brightness = −dF` | `dF = −(z·std + mean)` |
| `dataset_report_v2`（UNet 的域，2021–2024） | **绝对**日面平均亮度，宁静期 = 1.0<br>（`brightness_v3_meta.json`: `method=disk_mean_DATAMEAN`, `mean≈0.99971`） | `dF = 1 − (z·std + mean)` |

两种都归一到 `deficit = reference − (z·std + mean)`，`reference` 分别是 0 和 1。常数是
从上游自己写的文件里**读**的，不是猜的（`sr_config.get_preset` 会优先读
`brightness_v3_meta.json` / `stats.json`）。

**这一步搞错，所有面积会偏一个量级。** 用错口径时 `−(z·std+mean)` 会给出约 −1.0 的
"亏损"，PINN 会把面积开到荒谬的大。

## 4.5 指标口径与真实结论（**先读这一节**）

同一个 run 会算出**三套** IoU 和**两套** contrast，数字差一个量级。只有一套能引用。

| 名字（代码） | 掩膜 | 实测（2024 峰期 30 窗） | 能不能引用 |
| --- | --- | --- | --- |
| `iou_upstream` / `contrast` | `frame_metrics`，`disk = fill_holes(gt > -0.98)` | 0.193 / +0.444 | **不能**。这个 disk 含临边环，而临边环是 U-Net 唯一会走到 `SPOT_THR` 以下的地方，所以它量的是"临边环画得像不像" |
| `iou`（本包 rim-free） | `disc_mask` 腐蚀 8 px | 0.005 | 能引用，但恒为 0 |
| `contrast_inner` | rim-free，安静参考取整盘 | +0.003 | 能引用，但带中心-临边偏置 |
| **`contrast_matched`** | **rim-free + 同环带安静参考** | **+0.006** | **主指标**：既没有临边环，也没有中心-临边梯度 |
| **`iou_best`** | 同上，阈值逐帧从预测自身分位数取 | **0.014** | 能引用：把"没采到"和"采到但太浅"分开 |
| `corr_flat` | 逐帧减掉各自的径向廓线后的 Pearson r | +0.278 | **要配 `corr_null` 一起读** |

`corr_flat` 的坑：太阳盘本身中心-临边变暗，减掉径向廓线后**每一帧之间**仍共享一个残余的方位向
图案，所以任意一帧预测与**别的日期**的真值也能相关到 +0.27。因此 `viz_30` 和
`oracle_check` 都同时算 `corr_null`（留一共轭：预测 vs 其它窗口的真值）。
**只有 `corr_flat − corr_null` 才是定位证据**，而它在三组数据上都是 +0.00 ± 0.01。

### 结论（三组数据 + 一个控制实验，全部可复现）

| 图组 / 实验 | n | 真值黑子 px 中位 | `contrast_matched` | `iou_best` | `corr_flat` / `corr_null` | 上游 IoU（勿引用） |
| --- | --- | --- | --- | --- | --- | --- |
| `figures15_trough` 2020 极小期 | 15 | 1（最大 8） | 无真值 | 0.000 | +0.291 / +0.294 | 0.156 |
| `figures15_rising` 2021-11~2022-12 | 15 | 61（最大 141） | **+0.000** | 0.002 | +0.378 / +0.374 | 0.328 |
| `figures30` 2024 峰期 | 30 | 148（最大 282） | **+0.006** | 0.014 | +0.278 / +0.271 | 0.193 |
| `oracle_check`（**喂真值 tokens**） | 10 | 同上 | **+0.011** | 0.018 | +0.429 / +0.425 | 0.293 |
| `oracle_check`（喂 PINN tokens） | 10 | 同上 | **+0.031** | 0.018 | +0.419 / +0.410 | 0.250 |

把真值 spot tokens 直接喂给 U-Net，所有 rim-free 指标**与喂 PINN tokens 没有区别**
（`contrast*` 0.011 vs 0.031、`iou_best` 0.018 vs 0.018、`corr*` 超出 null 的量 +0.003 vs +0.009），
上游数字也一样（0.293 vs 0.250）。**注意这一组是在 validation 窗上做的，而 validation 窗的真值黑子只有
0–8 px ——"两者都找不到"只证明了没有东西可找。** 换到真有黑子、且属于 training split 的 15 个上升段窗上
重做（见 §4.6），结论就反过来了：真值 tokens 能拿到 `iou_best` 0.093（单窗最高 0.371、`IoU*` 0.541），
而 PINN tokens 仍是 0.002。所以：

1. **瓶颈不在 PINN 的"反演精度"**（光变拟合 R² 0.99、spot mask 非空、源参数合理）。
2. **瓶颈在渲染端，而且性质是泛化而非灵敏度。** 在未见的 validation 窗上，即使给定真值 tokens，
   这个 checkpoint 的 `iou_best` 也只有 0.029；同一份权重在训练窗上能到 0.093（单窗 0.371）。
   盘面内预测最深 −0.40，阈值 −0.60。详见 §4.6 的实测。
3. **因此"光变曲线 → 一张重建图"这条链路目前只完成了一半**：参数那一半成立，图那一半不成立。
   要修的是 U-Net 的条件通道 / 训练增广，不是继续调 PINN，也不是换指标。
4. 谁要引用本项目的精度，只能引用 `contrast_matched` / `iou_best` / `corr_flat − corr_null`。
   上游 `frame_metrics` 的 IoU/contrast 已被上面两行控制实验证伪为临边环指标。

## 4.6 想让 U-Net 更敏感：能调的和不能调的（全部实测）

`pred_px == 0` 的窗口占多数，于是自然想问"哪个参数能把 U-Net 调敏感一点"。
`sens_sweep.py` 把四个推理期旋钮逐一扫了一遍：**只有 `mask_scale` 真的动得了灵敏度，
而它换来的是"更多暗像素"而不是"更准的黑子"。** 唯一在两组数据上都不变差的取值是 `2`，
它在峰期把 `iou_best` 从 0.014 抬到 0.017、`contrast_matched` 从 +0.006 抬到 +0.009，
代价是 `corr_flat` 从 +0.278 掉到 +0.248。

```powershell
python -m SunspotsReconstruct.sens_sweep --set figures15_rising --device cpu `
    --scales 1,2,4,7,10 --stretch 2,4 --out out/sens_sweep_rising.json
python -m SunspotsReconstruct.sens_sweep --set figures30 --device cpu `
    --scales 1,2,4,7,10 --out out/sens_sweep_peak.json
python -m SunspotsReconstruct.sens_sweep --set figures30 --device cpu `
    --scales 1 --norms window,frame,none --out out/sens_norm_peak.json
```

### 四个推理期旋钮

| 旋钮 | 位置 | 它真正改变的东西 | 实测（pinn tokens，`thr=-0.60`） |
| --- | --- | --- | --- |
| `mask_scale`（=`area_scale`） | `build_spot_mask` | 高斯斑 σ ∝ √scale，输入变大 | 见下两表。灵敏度确实上升，定位精度基本不动 |
| `gain` | `build_spot_mask` | **无。** 调用方紧接着 `maps/=maps.max()`，乘 gain 与除 max 严格相消 | 无需测：`out*g/max(out*g) ≡ out/max(out)` |
| `thr` | `sr_config.SPOT_THR` | 只改标签 | `iou_best` 已经在预测自身 0.5/1/2/5/10/20 分位数上搜过阈值，它仍 ≈0，说明不是阈值问题 |
| 事后拉伸 `m + k·(p−m)` | `sens_sweep._stretch` | 残差乘 k，深度线性放大 | k=2/4 时 `pred_px` 0→4→141，`min_inner` −0.71→−1.33，但 `IoU*` 恒 0.000、`iou_best` 恒 0.002、`corr*` 完全不变。**`iou_best` 是尺度等变的，所以拉伸只把噪声拉深** |

#### `mask_scale` 在 2024 峰期（validation，30 窗）—— 唯一有点用的区间

| scale | `pred_px` | `win>0` | `contrast_matched` | `IoU*` | `iou_best` | `corr_flat` | PSNR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **1**（训练值） | 17.5 | 17/30 | +0.006 | 0.005 | 0.014 | **+0.278** | 18.52 |
| **2** | 39.0 | 17/30 | **+0.009** | 0.004 | **0.017** | +0.248 | **18.72** |
| 4 | 67.7 | 23/30 | +0.003 | 0.003 | 0.011 | +0.204 | 18.52 |
| 7 | 103.9 | 22/30 | −0.005 | 0.000 | 0.010 | +0.171 | 18.55 |
| 10 | 121.9 | 25/30 | −0.009 | 0.000 | 0.008 | +0.145 | 18.37 |

**2 是拐点**：再往上 `pred_px` 还涨，但 `contrast_matched` 转负、`IoU*` 归零 ——
暗像素已经不在黑子上，只是在盘面上撒斑点。

#### `mask_scale` 在上阶段（training，15 窗）—— 连这点好处都没有

| scale | `pred_px` | `win>0` | `contrast_matched` | `IoU*` | `iou_best` | `gt<-.15` |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.9 | 1/15 | +0.000 | 0.000 | 0.002 | 27.4 |
| 2 | 10.1 | 4/15 | −0.002 | 0.000 | 0.003 | 7.8 |
| 4 | 8.2 | 7/15 | −0.008 | 0.000 | 0.002 | 8.9 |

`gt<-.15` 是"真值黑子像素里有多少被**哪怕**压暗 0.15"，从 27 掉到 8 ——
说明多出来的暗像素主要落在黑子外面。

#### `mask_scale` 在 2020 极小期（15 窗）—— 三个 scale 全是 0

| scale | `pred_px` | `win>0` | `min_inner` | `iou_best` |
| --- | --- | --- | --- | --- |
| 1 | **0.0** | **0/15** | −0.286 | 0.000 |
| 2 | **0.0** | **0/15** | −0.312 | 0.000 |
| 4 | **0.0** | **0/15** | −0.308 | 0.000 |

这一行是整套扫描里最有说服力的对照：**同一操作在峰期把 `pred_px` 从中位 0 抬到 18.5，
在 2020 却一个像素都没多出来。** 所以 `mask_scale` 抬起来的不是"无差别的噪声"，
而是"有掩膜才有的响应"。它的问题只是响应落在哪儿、够不够深，不是会不会乱画。

掩膜归一化口径也扫了（`--norms window|frame|none`，2024 峰期 30 窗）：
`iou_best` 0.029 / 0.033 / 0.029，统计上无差别 —— 换成逐帧归一化或干脆不归一化都不解决问题。

### 两个真正有信息量的实测结论

**A. 有可测的"探测下限"≈ 85–90 px。** 上升段 15 窗喂真值 tokens（`mask_scale=1`）时，
真值黑子面积与成败几乎完全分开：

| 真值 rim-free 黑子 px | 窗数 | 喂真值 tokens 的 `iou_best` |
| --- | --- | --- |
| ≥ 90（90/93/93/97/108/141） | 6 | 0.084 … 0.371 ✅ |
| ≤ 72（51…72） | 9 | 0.000 … 0.030 ❌（唯一例外：51 px 那窗 0.121） |

也就是说 U-Net 只对"盘面约 0.9% 面积以上、单团"的黑子有响应；更小的直接输出 0。
这是损失函数的必然结果（99.5% 像素是安静光球 + `SmoothL1(beta=0.1)` 偏向中位数），
**不是任何推理期参数能移动的**。

**B. 更大的问题是泛化，不是灵敏度。** 同一套指标、同一份权重、同一个 `mask_scale`：

| 窗口来源 | 真值黑子 px 中位 | 真值 tokens `iou_best` / `contrast*` | PINN tokens `iou_best` / `contrast*` |
| --- | --- | --- | --- |
| `figures15_rising`（**training** split，训练时见过） | 61 | **0.093 / +0.093** | 0.002 / +0.000 |
| `figures30`（**validation** split，未见） | 148 | **0.029 / +0.006** | 0.014 / +0.006 |

validation 窗的黑子**更大**（148 px vs 61 px）、本该更容易，真值 tokens 的效果却只有训练窗的 1/3。
所以这个 checkpoint 学到的是"这一组掩膜 → 这一张图"的配对记忆，而不是一个可迁移的 `掩膜 → 变暗` 映射。
**任何推理期参数都改不了这件事**，只有重训能改。

### 如果一定要动手，按性价比排序

| 改动 | 层 | 预期 | 依据 |
| --- | --- | --- | --- |
| 掩膜增广（位置抖动 ±1–2 格 + 面积乘 0.5–2 + 随机丢弃 1 个 group） | 训练，`build_split` / `flatten` | **最值得做**：直接打掉上面 B 的配对记忆 | B：同权重在未见窗上掉到 1/3 |
| 4 通道 flux 改成逐帧，而不是 `flux.mean()` 广播常量 | 训练 + 推理，`make_input` | 让光变真正参与调节 | 上游 README §6.5 已把它列为已知缺陷 |
| 损失里的深度项（对 GT 黑子像素显式约束"暗多少"） | 训练 | 抬高探测下限 A | `iou_best ≈ iou` ⇒ 错的是深度标定，不是位置 |
| `SmoothL1` 的 `beta` 0.1 → 0.5~1.0 | 训练 | 轻度、低风险 | beta 越大越接近 L2，越不肯放弃稀有的暗像素 |
| `--spot-weight` 20 → 60 | 训练 | **不要**：v3 实测过拟合 | `unet_delivery/README.md` §6.2 |
| `--mask-scale 10` | 训练 | **不要**：v4 实测更差 | 同上；本次推理期扫描复现了同一方向 |
| 推理期 `--mask-scale 2` | 推理 | 可接受的小改进，但不是解药 | 见上文峰期表：`iou_best` 0.014→0.017，`corr_flat` +0.278→+0.248 |

一句话：**U-Net 现在缺的不是"敏感度设定"，而是"在没见过的窗上读懂掩膜"的能力。**
增大 `mask_scale` 或事后拉伸可以让图上"看起来有黑子"，但 `iou_best`/`corr*` 几乎不动，
那是画上去的，不是重建出来的。唯一值得一试的例外是 `--mask-scale 2`，代价与收益都在上表。

## 4.7 面向前景的指标（`sr_metric2.py` + `eval_fg.py`）

上面所有指标（包括 `contrast_matched`）都还在整个盘面上取平均，而黑子只占盘面约 1.3%
（rim-free 盘面 ~11 200 px，2024 峰期真值黑子中位 147.5 px）。结果是 **PSNR 在这条链路上会给出
反向名次**：把每帧自身的径向**中值**廓线当作预测（"零模型"，不需要任何黑子位置信息），
内盘 PSNR 为 **18.83 dB**（逐帧中位），高于 U-Net 的 18.49 dB 与 DDPM 的 17.10 dB。
所以"18.5 dB"这个数只能证明日面整体像，不能证明黑子画对了，也不要拿去和别的数据集比。

`sr_metric2` 把评分区域换成"真值黑子 ∪ 预测黑子，再膨胀 2 px"，并与同一帧的零模型逐项对照：

| 指标 | 定义 | 30 窗中位（U-Net / DDPM） | 零点含义 |
| --- | --- | --- | --- |
| `skill_spot` | 1 − MSE_model / MSE_null，只在带上算 | **−0.645 / −0.314** | 0 = 与"不画黑子"等价；负 = 更差 |
| `crr` | 预测深度 / 真值深度（同环带安静参考） | −0.012 / −0.004 | 0 = 深度没复现 |
| `leak` | 真值黑子之外的暗能量占比 | 1.000 / 0.998 | 1 = 暗像素全部错位 |
| `mae_spot` | 带上平均绝对误差 | 0.840 / 0.623 | 只量振幅，会奖励"整条带压暗" |
| 命中率 | 预测暗像素质心 ≤ 0.15 R_disc 的帧占比 | 1.9% / 6.3% | 允许"大致画对位置" |
| `psnr_gap` | PSNR_disc − PSNR_spot | 6.32 / 3.47 dB | 只说明误差集中在带上，不说明方向 |

逐帧 `skill_spot` 的正值只有 128/475（U-Net）与 79/475（DDPM），且多数贴着 0，
即"偶尔画到"而非"系统性对齐"。三项带符号指标的好处是 IoU 归零后仍然有定义：
`leak` 能区分"画在紧邻位置"（略小于 1）与"画在别处"（≈1）。

```bash
# 与 out/figures30_s2 完全同一批 30 窗；约 290 s（PINN + 两个渲染器，16 帧/窗）
$PY -m SunspotsReconstruct.eval_fg --n 30 --mask-scale 2 --out SunspotsReconstruct/out/metrics_fg
```

输出 `out/metrics_fg/summary.json`（`summary` / `frames` / `meta` 三块）、`summary.csv`
与 `windows/<stem>.npz`（gt / deficit / 两个渲染器各自的 pred 与 mask）。
`final_report/build/fig_metric2.py` 直接读这份 JSON 出图（图 4-5）。
`--limit N` 可先跑少量窗口自检；`--renderers unet` 可只跑一条链路。

## 5. 输出

`out/<窗口名>/`：

| 文件 | 内容 |
| --- | --- |
| `panel.png` | 上：光变曲线 + PINN 前向拟合 + 标定带；下：4 帧 ×（输入掩膜 / 重建 / 真值 / 轮廓叠加） |
| `result.json` | 完整报告：窗口、PINN 段、UNet 段、GT 对比、有效性标记、耗时、artifact 路径 |
| `reconstruction.npz` | `images`（已修天空）、`images_raw`、`masks`、`disc`、`z`、`deficit`、`tokens`、`timestamps`、`gt`（有则存） |

`reconstruction.npz` 的字段名和扩散工程的
`sunspot_Sora/transfer_unpacked/evaluation/collect_samples.py` 产出一致，方便两个模型
的样本并排比较。

### 5.1 30 窗图集（`viz_30.py`）

单窗 `panel.png` 回答"这一条曲线发生了什么"；30 条曲线要回答的是"链路在不同活动水平下
是否一致"。30 个 panel 竖着堆起来不可读，所以另有一套图：

```powershell
python -m SunspotsReconstruct.viz_30 --n 30
```

| 文件 | 内容 |
| --- | --- |
| `fig1_light_curves.png` | 30 条输入曲线（6×5）：灰带 = PINN 标定 p90，红色 = 幅度超识别限，虚线 = fig2 里展示的帧 |
| `fig2_lightcurve_to_image.png` | **主图**，30 行 × 4 列，见下 |
| `fig3_recovered_parameters.png` | PINN 反演结果随时间的分布：N / CMD / 纬度 / 面积 |
| `fig4_diagnostics.png` | (a) `contrast_matched` 对幅度（灰点 = 上游指标，同图对比可见量级差）(b) 上游 IoU 对 rim-free 预测黑子像素——证明那个 IoU 量的是临边环 (c) `corr_flat` 对它自己的跨窗 null，对角线以上才算定位 (d) 有效性标记直方图 |
| `summary<N>.csv` / `.json` | 逐窗数字，图上每个点都能回溯（`N` = 实际窗口数） |

**fig2 的布局**（与 `unet_delivery/evaluation/figures/fig_spot_unet_samples15.png` 同源，
参考 `evaluation/viz_spot_unet_samples.py`）：

```
light curve window (input) | original image (ground truth) | reconstruction | input: spot map to the U-Net
```

列宽比、表头、左侧 `窗口名 / fNN` 两行标签、预测图上的 IoU 文本框、两行 suptitle 都沿用
参考图；行高从 2.45 in 压到 1.78 in，因为行数从 15 变成 30。两处是有意的改动：第一列换成
驱动整行的光变曲线，第 4 列（真值/预测叠加）换成实际喂进 U-Net 的 spot map。

**一行 = 一个窗口，不是一帧。** 第 2–4 列显示的是该窗内**真实黑子像素最多**的那一帧（帧号
写在行标签里），因为那才是答案可观测的帧。`fig2` 因此不能当成"逐帧都有保证"的证据。

不存 `fig2` 的 PDF：30 行 × 190 dpi 的位图 PDF 只会比 PNG 更大。

### 5.2 低谷期 15 窗（负对照）

```powershell
python -m SunspotsReconstruct.viz_30 --preset sora_export --split validation --n 15 `
    --out SunspotsReconstruct\out\figures15_trough --label "solar-cycle trough (2020)"
```

预设换成 PINN 自己的数据集（2020 验证集，24 h 采样、共 32 窗），窗口在全年均匀取 15 个，
输出与 §5.1 完全相同的四张图 + `summary15.csv`。取窗是确定性的：同样的 `--n 15` 一定
选出 `20200104 … 20200920` 这 15 个；要复现更严格的集合可以用 `--windows` 显式列 stems。

**这一组是负对照，不是第二组精度考核。** 2020 年的太阳在 240² 上几乎没有可分辨的本影
（正样本见 §5.3，那里同时要求低活动**和**真实黑子）：

| 观测 | 值 |
| --- | --- |
| 可评分窗口（`gt_px_all >= 10`） | **0 / 15** |
| 展示帧的真实黑子像素 | 中位 **1**，最大 8（32 窗全扫也一样） |
| 预测黑子像素 | 中位 **0** |
| `contrast_matched` | 无真值可算（预测黑子像素中位 0） |
| `corr_flat` / `corr_null` | +0.291 / **+0.294**（超出量 −0.003） |
| 空 spot mask | 5 窗 |
| N>0 但被 μ/SNR 门限挡掉 | 4 窗 |
| 光变拟合 R² | 0.686 |

因此：

* `iou = 0` 与 `iou = n/a` **都不是失败**，而是没有东西可找——真值只有个位数像素，
  `MIN_BLOB = 10` 的连通域根本形不成。
* `contrast` 在这一组同样**不能**当定位分读：0–8 个真值像素下的"预测在真值处有多暗"
  基本是噪声；改口径后的 `+0.238`（rim-free）≈ 0 也一样是噪声。这一组唯一有意义的
  相关量是 `corr_flat` 与它的 null 相等，即**没有任何超出偶然的定位信息**。
* 上游 `frame_metrics` 的 `0.156` 依旧全部来自临边环（见 §4.5），不要引用。

这组图真正能说的只有两件事：**模型不会在无黑子的太阳上凭光变曲线捏造黑子**
（预测像素中位 0，5 窗直接为空掩膜）；**但光变仍然被拟合到 R² 0.69**——低于活动峰期的
0.99，因为低谷期振幅中位只有 2.6e-5，已经贴着噪声底。

### 5.3 低活动、但真的有黑子的 15 窗（第 25 周上升段）

§5.2 证明了一件事：**只按"活动低"取窗会得到一张没法评分的图**，因为项目里最安静的那一段
（2020）恰好没有黑子。要让低活动图集有意义，两个条件必须同时成立：

```powershell
python -m SunspotsReconstruct.viz_30 --n 15 --split training `
    --date-from 20211101 --date-to 20221231 --max-amp 3e-4 --min-gt-px 50 `
    --out SunspotsReconstruct\out\figures15_rising `
    --label "cycle-25 rising limb, low activity (2021-11 ~ 2022-12)"
```

| 参数 | 含义 | 为什么是它 |
| --- | --- | --- |
| `--max-amp 3e-4` | 光变幅度（p99−p1）≤ 3.0e-4 | 低于 `report_v2` 训练集中位 3.07e-4，即"相对低活动" |
| `--min-gt-px 50` | 该窗最优帧的 rim-free 真实黑子 ≥ 50 px | 240² 下 50 px 才够成一个可看的本影，且远高于 `MIN_BLOB = 10` |

两者在 date 过滤之后、均匀取窗之前生效，所以选窗是一条**可重放的查询**，不是手抄的 stem
列表——`list_windows` 按文件名排序输出，同样的参数必然选出同样的 15 个。

2021-11 → 2022-12 是第 25 周从第 24 周极小期往上爬的一段：活动水平仍低，但日面已经有
成型的黑子群。该区间 100 窗中 21 窗满足条件，按时间均匀取 15：

| 窗口 | 幅度 | 真值黑子 px |
| --- | --- | --- |
| 20211215_000000 | 2.1e-04 | 72 |
| 20211223_000000 | 2.8e-04 | 108 |
| 20220108_000000 | 2.3e-04 | 61 |
| 20220112_000000 | 1.5e-04 | 56 |
| 20220129_000000 | 2.5e-04 | 97 |
| 20220202_000000 | 2.7e-04 | 90 |
| 20220228_120000 | 2.4e-04 | 53 |
| 20220304_120000 | 8.9e-05 | 53 |
| 20220308_120000 | 2.4e-04 | 52 |
| 20220822_120000 | 2.3e-04 | 51 |
| 20220826_120000 | 1.4e-04 | 51 |
| 20220919_120000 | 2.0e-04 | 54 |
| 20221106_120000 | 2.5e-04 | 93 |
| 20221220_000000 | 7.2e-05 | 90 |
| 20221224_000000 | 2.9e-04 | 141 |

| 汇总 | 值 |
| --- | --- |
| 幅度 | 7.2e-5 … 2.9e-4（中位 2.3e-4） |
| 真值黑子 | **51 … 141 px（中位 61）** |
| 与 2020 对比 | 真值黑子中位 **61 vs 1** |

实测（15 窗，全部可评分，阈值 −0.60）：

| 指标 | 值 | 怎么读 |
| --- | --- | --- |
| **`contrast_matched`** | **+0.000** | 主指标：同环带对照下预测在真值黑子处一点都没更暗 |
| **`iou_best`** | **0.002** | 换成逐帧最优阈值也还是 0，不是"阈值没调好" |
| `corr_flat` / `corr_null` | +0.378 / **+0.374** | 超出 null 0.004，无定位信息 |
| rim-free IoU | 0.000 | 一次都没采到 |
| **预测黑子像素** | **中位 0**（仅 1 窗 14 px） | 盘面内没有任何像素到 −0.60 |
| 上游 `frame_metrics` IoU | 0.328 | **14/15 窗在"预测黑子像素 = 0"时仍得 0.32–0.45** |
| 上游 `contrast` | +0.617 | 纯临边环，见 §4.5 |
| 光变拟合 R² | 0.985 | 反演端几乎完美 |
| 空 spot mask | 0 窗 | mask 本身非空（1769–5566 px） |

**这张表里最有用的是第 6 行。** 14 个窗口的 rim-free 预测黑子像素是 0，却都拿到
0.32–0.45 的上游 IoU —— 这直接在**本组数据**上复现了 §4.5 的结论：那个 IoU 量的是临边环，
不是黑子。`fig4(b)` 标出的就是这 14 个点。

更关键的是：这组"有黑子、但采不到"的表现与 §4.5 的 oracle 控制实验一致 —— 把真值 tokens
直接喂给 U-Net 也只有 `contrast_matched` +0.011、`iou_best` 0.018。**所以不是 PINN 采不到，
是渲染端画不出来。**

**这一组的取舍必须和数字一起读：它落在 U-Net 的 `training` split 里。** 也就是说 U-Net
训练时见过这些窗，其 spot 质量偏乐观，不能当 held-out 精度引用。PINN 的标定域是
2017–2020，对它而言这段属于样本外。三组的关系正好互补：

| 图组 | 有黑子可找 | 预测采到没有 | 对 U-Net | 对 PINN |
| --- | --- | --- | --- | --- |
| `figures15_trough`（2020 极小期） | ✗ 0–8 px | — | 样本外 | 样本外 |
| `figures15_rising`（2021-11~2022-12） | ✓ 51–141 px | ✗ 中位 0 | **样本内** | 样本外 |
| `figures30`（2024 峰期） | ✓ 43–282 px | 部分，中位 8 | 样本外 | 样本外，且多数窗幅度超标定域 |

三组都用 §4.5 的口径（`contrast_matched` / `iou_best` / `corr_flat − corr_null`）；
逐窗数字随图一起写入 `summary15.json`。

**注意本组"样本内"这一点特别有信息量**：U-Net 在训练时见过这 15 个窗，仍然
`contrast_matched = +0.000`。样本内都采不到，说明失败不是泛化问题，而是这个 checkpoint
在 240² 上就没有画出可过阈值的黑子（与 §4.5 的 oracle 控制实验一致）。

### 5.4 敏感性对照图集（`--mask-scale 2`）

§4.6 的结论是 `mask_scale=2` 是唯一不亏的灵敏度设置，所以把**同样的四张图**在 2 下重画了一遍，
用来直接目视"多出来的暗像素在哪"。文件与 §5.1/§5.3 完全同名同版式，只是换了 `--out`：

```powershell
python -m SunspotsReconstruct.viz_30 --n 30 --split validation `
    --date-from 20240101 --date-to 20241231 --mask-scale 2 `
    --label "solar maximum (2024), mask_scale=2 (sensitivity variant)" `
    --out SunspotsReconstruct\out\figures30_s2

python -m SunspotsReconstruct.viz_30 --n 15 --split training `
    --date-from 20211101 --date-to 20221231 --max-amp 3e-4 --min-gt-px 50 `
    --mask-scale 2 --label "cycle-25 rising limb, mask_scale=2 (sensitivity variant)" `
    --out SunspotsReconstruct\out\figures15_rising_s2

python -m SunspotsReconstruct.viz_30 --preset sora_export --split validation --n 15 `
    --mask-scale 2 --label "solar-cycle trough (2020), mask_scale=2 (sensitivity variant)" `
    --out SunspotsReconstruct\out\figures15_trough_s2
```

| 目录 | 内容 |
| --- | --- |
| `out/figures30_s2/` | 峰期 30 窗，`mask_scale=2`：fig1–fig4 + `fig5_scale_ablation.png` + `summary30.*` |
| `out/figures15_rising_s2/` | 上升段 15 窗，`mask_scale=2`：fig1–fig4 + `fig5_scale_ablation.png` + `summary15.*` |
| `out/figures15_trough_s2/` | 2020 极小期 15 窗，`mask_scale=2`：fig1–fig4 + `fig5_scale_ablation.png` + `summary15.*` |
| `out/sens_sweep_peak.json` / `sens_sweep_rising.json` / `sens_sweep_trough.json` | 三个 regime 的完整扫描表 |
| `out/gallery.html` | **一页看全**：把六个图集并排、附指标表，`python -m SunspotsReconstruct.gallery` 可重建 |

`fig5_scale_ablation.png` 是新增的第五张图：每行一个窗，列为
真值 / `mask_scale` 1 / 2 / 4，标题直接印 `pred_px`、`IoU*`、`iou_best`。
它就是 §4.6 那句"暗像素多了，但没搬到黑子上"的视觉版本。

三组在 `mask_scale=1` 与 `2` 下的口径对照（同 §4.5）：

| 版本 | `contrast_matched` | `iou_best` | `corr_flat` / null | 上游 IoU（勿引用） | `pred_px` 中位 |
| --- | --- | --- | --- | --- | --- |
| `figures30`（scale 1） | +0.006 | 0.014 | +0.278 / +0.271 | 0.193 | 0 |
| `figures30_s2`（scale 2） | **+0.009** | **0.017** | +0.248 / +0.234 | 0.211 | **18.5** |
| `figures15_rising`（scale 1） | +0.000 | 0.002 | +0.378 / +0.374 | 0.328 | 0 |
| `figures15_rising_s2`（scale 2） | −0.002 | 0.003 | +0.356 / +0.355 | 0.299 | 0 |
| `figures15_trough`（scale 1） | 无真值 | 0.000 | +0.291 / +0.294 | 0.156 | 0 |
| `figures15_trough_s2`（scale 2） | 无真值 | 0.000 | +0.293 / +0.295 | 0.123 | 0 |

峰期三项诚实指标全部小幅变好，上升段基本不动且 `contrast_matched` 转负 ——
与 §4.6 的表一致：**2 是拐点，不是解药**。要不要用，取决于是否愿意拿
`corr_flat` 的 0.03 换 `iou_best` 的 0.003。

**2020 极小期那一行是这一轮最有价值的负结果**：`pred_px` 在 scale 1/2/4 下**全是 0**
（`sens_sweep` 的 trough 表三行 `win>0` 均为 0/15）。放大掩膜不会让模型在空白的太阳上
凭空捏造黑子，这正是 §5.2 想要的性质；而同一操作在峰期会让 `pred_px` 从中位 0 涨到 18.5。
两件事同时成立，说明"敏感度"确实被抬起来了，只是抬起来的部分落在黑子上还是落空，
取决于那儿到底有没有黑子。上游 IoU 反而从 0.156 降到 0.123，再次印证它量的是临边环。

## 6. 实测结果（验证集前 10 窗）

```
python -m SunspotsReconstruct --dataset report_v2 --split validation --batch --limit 10 `
    --out SunspotsReconstruct\out\batch10
```

汇总落在 `<out>\batch_summary.json`（含 `windows` 逐窗数组），每窗一个子目录。

| 指标 | 值 |
| --- | --- |
| IoU（上游 `frame_metrics`，**临边环主导，勿引用**） | 均值 **0.254**，中位 0.258 |
| contrast（上游，**同上**） | +0.805 |
| **IoU\*（rim-free，本包）** | **0.007** |
| **contrast\*（rim-free + 同环带对照）** | **+0.031** |
| **corr\* / 跨窗 null** | **+0.419 / +0.410** |
| 盘面 PSNR | 15.42 dB |
| PINN 光变拟合 R² | 0.976 |
| 判定的黑子数 | N=1 共 8 窗，N=2 共 2 窗 |
| 空掩膜 | 0 窗 |

前两行是上游口径（同一批窗口由 `oracle_check` 复算得 0.250 / +0.802），**只能用来和
`unet_delivery` 的历史数字对齐**；判断"黑子画得像不像"必须看第 3–5 行，而它们说明
**基本没画出来**。控制实验（同一批窗口喂真值 tokens）分别是 0.003 / +0.011 / +0.429，
与喂 PINN tokens 没有区别 —— 详见 §4.5。

逐窗（同一次运行，`batch_summary.json` 的 `windows` 字段）：

| 窗口 | N | IoU | PSNR | PINN 给出的 A_msh |
| --- | --- | --- | --- | --- |
| 20240103_000000 | 1 | 0.287 | 16.75 | 563 |
| 20240113_120000 | 2 | 0.211 | 12.78 | 135, 1051 |
| 20240117_120000 | 2 | 0.217 | 14.58 | 1484, 1405 |
| 20240121_120000 | 1 | 0.166 | 12.56 | 1646 |
| 20240125_120000 | 1 | 0.267 | 16.13 | 291 |
| 20240129_120000 | 1 | 0.267 | 16.56 | 434 |
| 20240202_120000 | 1 | 0.204 | 13.92 | 1359 |
| 20240206_120000 | 1 | 0.249 | 15.50 | 1953 |
| 20240210_120000 | 1 | 0.301 | 16.56 | 1237 |
| 20240214_120000 | 1 | 0.369 | 18.84 | 726 |

**均值会骗人，请务必看逐窗。** 上面这批里最好 0.369、最差 0.166，还没有灾难窗；但换一批
窗口就能塌到 **IoU 0.002**（`20240711_120000`：PINN 给出 CMD 13.9°、lat −4.8°、
A=1524 MSH，而该窗实际振幅 4.5e-4 已超 PINN 标定域，面积被高估近一个量级）。逐窗数字
才是这个链路真实的稳定性 —— 但这里的"IoU"是上游临边环口径，见 §4.5。

**消融（`oracle_check.py`）——同一批窗，把 PINN token 换成数据集真值 token：**

| 指标 | 真值 token（oracle） | 光变反演（pinn） | 差 |
| --- | --- | --- | --- |
| IoU（上游，临边环） | 0.293 | 0.250 | −0.043 |
| contrast（上游，临边环） | 0.798 | 0.802 | +0.004 |
| **IoU\*（rim-free）** | **0.003** | **0.007** | +0.004 |
| **contrast\*（rim-free + 同环带）** | **0.011** | **0.031** | +0.020 |
| **IoU\* best-threshold** | **0.018** | **0.018** | 0.000 |
| **corr\* / 跨窗 null** | +0.429 / +0.425 | +0.419 / +0.410 | — |
| 盘面 MAE | 0.3087 | 0.3143 | +0.006 |
| 盘面 PSNR | 15.67 dB | 15.48 dB | −0.19 dB |

> **结论：瓶颈在渲染器（U-Net），不在反演。** 给 U-Net 完美的黑子参数，`iou_best` 仍然
> 只有 0.018、`corr*` 只比跨窗 null 高 0.003；喂 PINN tokens 的数字在每一项上都不比它差
> （`iou_best` 完全相等）。想提升端到端精度，应该先改 U-Net，而不是继续改 PINN。
>
> 更关键的一点：**这个 checkpoint 在 240² 上就没有画出可过 −0.60 阈值的黑子**——盘面内
> 预测最深只到 −0.40。所以"换阈值"也不是解法：逐帧取最优阈值（`iou_best`）同样只有 0.018。
>
> 上游口径下"这 10 窗里有 4 窗，光变反演反而打赢真值 token"这个现象，在 rim-free 口径下
> 依然存在（0.007 vs 0.003），但它说明的是**两次渲染的差别全在噪声里**，不是"反演没有上
> 限"——因为两者的绝对值都≈0。

## 7. 必须一起读的有效性标记

报告里会直接列出实际触发的问题。这不是免责声明，是判读数字的前置条件：

| 标记 | 含义 |
| --- | --- |
| `amplitude_out_of_domain` | 窗口活动度 `p99−p1` 超过 `2.5e-4`（`spot_count/config.AMP_IDENTIFIABLE`）。N 和面积只是**下界** |
| `deficit_beyond_calibration` | `max|dF_rel|` 超过 PINN 标定数据里的最大值 `1.15e-3`（p90 只有 `5.4e-5`），属于外推 |
| `short_window` | 窗口只有 7.5 天，PINN 标定时是 55 天。它依赖的"窗内时间冗余"基本不存在 |
| `latitude_not_determined` | 纬度未定（落在搜索网格点上，或 Fisher 1σ > 15°） |
| `latitude_on_grid_point` | 纬度正好是 ±30/±15/0，那是 5 点网格边界，不是拟合值 |
| `source_near_limb` | μ < 0.2，几乎侧视，面积/位置对严重简并 |
| `tokens_empty_despite_sources` | **错误级**：PINN 找到了源，但全被 μ/SNR 门滤掉，渲染器收到空掩膜 → 出一张没有黑子的盘。光变曲线明明有亏损，图像却干净，自相矛盾 |
| `mask_empty` | 掩膜为空，重建是宁静日面 |
| `sky_repaired` | 盘外天空原值不是 −1.000，已被 `fix_offdisc` 钉到 −1.000 |
| `poor_flux_fit` / `n_not_identifiable` / `source_collapsed` | 拟合 R² < 0.5 / N 只是下界 / 两源间距小于最小间隔 |

**域错配是结构性的，不是 bug**：PINN 只在 2017–2021（活动极小期）标定过，UNet 的数据集
是 2021–2024（极大期），两者日期**完全不重叠**。实测 `dF_rel` 上 2024 的 p90 约为 PINN
标定 p90 的 **15–20 倍**。所以 U-Net 域（`report_v2`）的窗几乎必然触发前三个标记。

## 8. 已知的、故意保留的行为

* **指标一律在 `images_raw` 上算**。`fix_offdisc` 只改盘外像素，改不了 IoU / contrast，
  但会把全图 MAE 和天空值改掉。
* **阈值默认 −0.60**，且预测与真值必须同阈值。−0.98 只匹配最深的 73 个本影像素。
  但注意：**−0.60 这个阈值在这个 checkpoint 上就够不到**（盘面内预测最深 −0.40），
  所以"调阈值"救不了 `iou`；`iou_best`（逐帧取预测自身分位数）已经把这件事量化了，
  它同样≈0。真问题是渲染端没有画出黑子，见 §4.5。
* **N 只在"参数计数精确"的族之间比较**（baseline / parametric）。这是上游 `pipeline.py`
  的既有逻辑：PINN 族的自由度是 `4·K·T`，按 `4n+3` 计罚会系统性压低 BIC。本包没改。
* **`oracle_check.py` 里的 `area_scale` 必须与 checkpoint 训练时一致**（默认 1.0）。

## 9. 别做的事

* 不要 `cd SunspotsReconstruct; python sr_cli.py`。`spot_count/api.py` 里有 bare
  `import config`，包目录一旦进 `sys.path`，本包的 `sr_config` 不会冲突（已加前缀），但
  仍建议统一用 `python -m SunspotsReconstruct`。
* 不要用 `--profile d2`。那是无物理标定的 z-score 口径，面积不是 MSH。
* **不要引用上游 `frame_metrics` 的 IoU / contrast 作为"黑子精度"。** 它们量的是临边环：
  在 14/15 个"盘面内预测黑子像素 = 0"的窗口上仍给出 0.32–0.45。详见 §4.5。
* 不要拿 `20240711_120000` 当演示窗。它在 `unet_delivery` 用真值 token 时最好看
  （IoU 0.69–0.74），但走本链路（PINN 反演）只有 **0.002**——正是这个对比说明"好看的
  单帧 demo"多半来自真值参数，不是来自反演。演示请用 `20240214_120000`。
* 不要把 `oracle_check.py` 的 oracle 列当成"模型能达到的上限"对外声称——那只是这 10 个
  窗、这个阈值下的数字；而且按 §4.5 的口径，oracle 列本身就≈0，说明这个 checkpoint
  的条件通道在 240² 上没起作用。

## 10. 迁移后的路径与数据（2026-12）

原工程写死 `F:\project_2026`。迁移后整条链路自定位，不依赖盘符：

- `sr_paths.py` 从文件位置上推项目根；数据目录可用 `SUNSPOT_DATA_ROOT`（report_v2）、
  `SUNSPOT_SORA_EXPORT`、`SUNSPOT_FLAT_FIGURE` 覆盖；
- 上游 `pinn_lc/config_lc.py` 改为按自身位置上溯定位 `solar_dataset`（见
  `/SunspotsReconstruct_DDPM/README.md` §8）；
- **`sora_bridge/` 在迁移时被并进了 `SunspotsReconstruct_DDPM/`**。它是代码依赖不是数据，
  `sr_paths.py` 现在会依次找 `./sora_bridge`、`./SunspotsReconstruct_DDPM/sora_bridge`，
  或用 `SUNSPOT_SORA_BRIDGE` 指定，因此不必再复制一份。

**数据依赖与缺失情况（实测）：**

| 数据目录 | 用途 | 现在是否需要 |
| --- | --- | --- |
| `dataset_report_v2` | `--dataset report_v2` 的 npz（2021–2024） | **是**，除非走缓存回退（下） |
| `data_report_v2/figure-360p` | 真值 PNG，仅用于算指标 | 仅当要 GT 指标时需要；预测本身不受影响 |
| `sora_export` | 只有 `--dataset sora_export`（2017–2020）才读 | 不用该 preset 就不需要 |

`sr_cache.py` 在 npz 不存在时只读回退到 DDPM 工程的
`DDPM/evaluation/out/cache/`：`validation` 84 窗、`training` 186 窗（两处缓存合起来覆盖
`report_v2` 的全部分割）。`flux.npy` 就是 npz 的 `data`，`gt.npy` 就是
`get_transforms_video("center",240)` 对真值 PNG 的输出，因此走缓存与走原始数据集等价
（30 窗 `figures30` 复跑数字见 §5.1）。缓存**只服务 `report_v2`**，`sora_export` 会如实报缺。

要恢复完整功能（2020 窗口、任意 npz、重新训练），把这三个目录放回默认位置或设置上面的
环境变量即可，不需要改代码。

**项目内确实有可替代的数据源，但只"能跑通"、不等价**：`solar_dataset` 的
`04_lowres_images`（512×512 绝对连续谱，宁静 = 1.0，2014–2022 共 3198 帧）与 report_v2 是同一个
物理量（2021-11-01 盘面中位数 0.999814 vs report_v2 `mean` 0.999714，差 0.3σ）。用
`tools/build_report_v2_substitute.py` 可以把它导出成 report_v2 的目录布局，再把
`SUNSPOT_DATA_ROOT` 指过去。但实测导出后同一窗口盘面均值 +0.146 vs 缓存真值 −0.200
（差 0.35，相关 0.16），因为它**每天一帧（24 h）**、裁剪/重采样路径也不同 —— 所以它能用来
跑通和重训，**不能**复现已发表指标；评测请继续用缓存。2023–2024 的 `.npy` 缺失，但 4096 FITS
仍在 `03_preprocessed_fits/validate`，脚本会走 FITS 分支。详见
`SunspotsReconstruct_DDPM/README.md` §8.1。
