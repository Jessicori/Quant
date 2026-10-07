# OOS — 模型层样本外验证

`mresearch/` 只做 2024–2025 样本内选模型。选定后把模型逻辑导出成 `{Name}.py`，文件名不变地放到本目录 `scripts/`，在 **2026-01-01～2026-08-31** 上按同一套滚动协议再训、再回测。

**能不能上实盘，只看 `OOS/results/`。** 不读 `mresearch/results`，不做 IS vs OOS 对照。

## 目录

```text
OOS/
├── README.md              本说明
├── scripts/
│   ├── spec.py            盘位与样本外窗（本目录自己的，不随模型变）
│   ├── {Name}.py          从 mresearch 迁入的配方，文件名与模型名相同
│   ├── run.py             2026 滚动训练 + 推理 → OOS/model
│   └── backtest.py        官方口径回测，窗切到 2026-08-31 → OOS/results
├── model/                 2026 的 ckpt 与 score pkl（不要写入 mresearch/model）
├── results/               2026 回测（50w top10）
├── logs/
└── cache/                 标准化缓存，与 mresearch/cache 分开
```

字段、因子库、原始行情、`label_2` 仍走仓库原路径。特征宽表放在 `factors/features/`，不进 `OOS/`。

## 与 mresearch 的交接

```text
mresearch/          2024–2025 样本内：比较多套模型，选出一个
        │
        │  写出配方 py（不是 2024–2025 权重）
        ▼
mresearch/model/{Name}/{Name}.py     归档，和该模型 IS 产物放一起
        │
        │  复制，文件名不变
        ▼
OOS/scripts/{Name}.py                run.py / backtest.py 按文件名加载
        │
        ▼
OOS/model + OOS/results              2026 重训与官方回测；上盘只看这里
```

1. 在 `mresearch/` 用 2024–2025 官方回测选出模型。
2. 把该模型的特征、结构、超参、融合配方（若有）写成 `{Name}.py`，放到 `mresearch/model/{Name}/{Name}.py`。
3. 复制到 `OOS/scripts/{Name}.py`（不要改名成 `model.py`），设 `MODEL_READY = True`，且 `MODEL_NAME` 与文件名一致。
4. `run.py {Name}.py`，再 `backtest.py {Name}.py`。
5. 上盘与否只看第 4 步的 `OOS/results/`。不过关就回 `mresearch` 重选，再迁入新的 `{Name}.py`。

换模型 = 再拷一份 `{Name}.py` 进来，训练时把文件名传给 `run.py`。`spec.py` 不要随模型改。

这份 py 是配方，不是 IS 权重。OOS 仍按回看 8 季、4 折等权，在 2026 重新训练；不要把 `mresearch/model/{Name}/*.pkl` 拷进 `OOS/model` 当 2026 分数。

### `{Name}.py` 须提供的符号

| 符号 | 含义 |
|------|------|
| `MODEL_READY` | 导入完成后为 `True` |
| `MODEL_NAME` | 须与文件名（去 `.py`）相同，如 `ResNet_314` |
| `ARCH` | `mlp` / `resnet` / `xgb`；融合则留空 |
| `FEATURES` | `factors/features/` 下 stem，须覆盖到 2026-08-31 |
| `FUSE_PARENTS` | `None`，或两个 `{"name", "arch"}` |
| `train_jobs()` | 要滚动训练的模型列表 |
| `apply_to_config(cfg, model_name=..., arch=...)` | 写入超参 |

超参须与该次样本内训练一致。融合用 2026 父模型分数按原配方现融（截面 z-score、0.5/0.5），不用 IS 的融合 pkl。

### 特征宽表（Layer 2，不是本目录产物）

不要覆盖 `factors/features/sz_314_20220101_20251231.fea`。另导：

```text
factors/features/sz_314_20240101_20260831.fea
```

配方里 `FEATURES = "sz_314_20240101_20260831"`。列仍是 `date, code, F001…`，`date` 为执行日。2026Q1 训练窗实际从 2024Q1 起。

## 样本外窗与训练协议

| 项 | 约定 |
|----|------|
| 回测 / 推理裁剪 | `20260101`～`20260831`（`spec.py`） |
| 测试季 | `2026Q1`、`2026Q2`、`2026Q3` |
| 2026Q3 | 7–8 月不是完整季，不影响。训练仍回看 8 季、4 折；**推理不预测 9 月** |
| 滚动 | 与正式盘相同：测试季前 8 季训练，4 折等权推理 |
| 标签 / 可买 | `label_2`；可买 mask 读 `label/tradable_mask.fea`（已到 20260831） |
| 资金档 | 只跑 **50 万、等权 top 10**。正式盘仍是 10w/5、20w/10、100w/50 |

2026Q3 训练窗是 2024Q3–2026Q2。分数 pkl 与官方回测都截到 `20260831`。

`mresearch` 默认测试窗仍是 2024–2025。不要改正式盘源码、不要在正式盘 `run.py` 上追加 2026。推理裁到 8 月底由 `OOS/scripts/run.py` 在调用引擎时完成。

## 命令

```bash
# 训练（文件名可带或不带 .py；XGB 会自动单卡）
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/OOS/scripts/run.py ResNet_314.py

# 融合已训模型（截面 z-score + 1/N 等权），输入输出都在 OOS/model
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/OOS/scripts/fuse.py --models ResNet_328 XGB_328 --name ResXGB_328

# 只回测 50 万等权 top 10（传 OOS/model 下的模型目录名，含融合模型）
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/OOS/scripts/backtest.py ResXGB_328
```

`fuse.py` 移植自 `mresearch/fuse.py`，融合逻辑不变：每交易日对各套分数分别做截面 z-score（skipna，std ddof=1），再 `1/N` 等权；任一侧为 NaN 则融合为 NaN。读 `OOS/model/{base}/{base}.pkl`，写 `OOS/model/{name}/{name}.pkl` 与 `fuse_meta.json`。`--models` 至少两套，`--force` 覆盖已存在的融合 pkl。

`backtest.py` 的入参是 `OOS/model` 下的**模型目录名**（如 `ResNet_328`，或融合模型 `ResXGB_328`），不再要求 `OOS/scripts/{Name}.py` 配方；读 `OOS/model/{name}/{name}.pkl`，写 `OOS/results/{name}/`。重复运行更新同目录回测文件，可追加 `--out-dir /absolute/path/results`指定其他目录；不生成协议子目录和holding/coverage文件。模型目录不存在或缺打分 pkl 时会退出。`run.py` 训练仍传配方文件名。回测既有分数需要相应窗口的日历、v4盘口金额表、tick、5分钟价格及复权数据；不重新读取训练特征。`label_2` 的标签仅为事后诊断所需，文件缺失也能进行价格账户回测；标签覆盖缺失不裁剪预测日或持仓。

公共研究回测已接入步骤4、5的先选股后评价及执行状态。`label_2` 按逐日价格账户处理次日无法退出的持仓，真实跌停价、空买一及未知状态也会阻止卖出；期间占用资金和仓位，有报价仍按当前价估值，缺报价才暂估。状态来自13:00及此前60秒内的tick，不使用后续下午数据；标签仅用于事后评价。还需覆盖窗口末日之后一个交易日的tick、5分钟价格、复权及日历，以计算末期收益。完整性及顺延记录保存在原有结果文件中，详见 `mresearch/README.md`。`trade`已接共享状态，IS/OOS窗口和输出绑定有合成验收；全面OOS历史联合验收仍待步骤7，归因与中性化未同步。
