# label

与字段批次解耦的统一收益标签（y）。`date` 一律是**执行日 D**：当天 13:00 可以下单的那一天，不是信号日。

信号日是 `D-1`（上一交易日）。因子值、模型分数、回测都按同一执行日 `date` 与这里的 y 对齐。

```text
D-1 收盘 / D 日 11:30 早盘   →  因子可用
                D 日 13:00  →  买入（执行日）
           D+1  09:30 或 13:00 →  卖出（见 label_1 / label_2）
```

---

## 标签定义

买入时点两者相同；差别只在卖出。

价格全部来自 5 分钟 K，用 bar **open** 当代理：

| 策略时点 | 数据代理 |
| --- | --- |
| 13:00 买 / 卖 | 当天 `13:05` 那根 5m 的 open（`p_entry`） |
| 09:30 卖 | 当天早盘第一根 5m 的 open（约 `09:35` bar，记为 `open_day`） |

缺 `13:05` 时，退化为当日 `hhmm >= 13:00` 的第一根。入场价或出场价缺失、非有限、或入场价 ≤ 0 时，`y` 为 NaN（停牌等不可交易）。

### label_1 — 隔夜（主研究 / 因子库）

```text
买：D 日 13:00
卖：D+1 日 09:30
y(D) = open(D+1) / p_entry(D) - 1
```

持有约半个交易日 + 隔夜。正式名 `ret_1300_buy_d1_open`。

因子库验证、AlphaGen / GP、`factor_filter` 都读 `label_1.fea`。

### label_2 — 持有一整日

```text
买：D 日 13:00
卖：D+1 日 13:00
y(D) = p_entry(D+1) / p_entry(D) - 1
```

持有一个完整交易日。正式名 `ret_1300_buy_d1_1300`。

`mresearch/run.py`、`mresearch/backtest.py` 默认读 `label_2.fea`。

### 对照

| | label_1 | label_2 |
| --- | --- | --- |
| 买 | D 13:05 open | 同左 |
| 卖 | D+1 早盘 open | D+1 13:05 open |
| 公式 | `open(D+1) / p_entry(D) - 1` | `p_entry(D+1) / p_entry(D) - 1` |
| 日文件 | `label_1/{YYYYMMDD}.fea` | `label_2/{YYYYMMDD}.fea` |
| 长表 | `label_1.fea` | `label_2.fea` |
| 规格 | `meta/label_spec.json` | `meta/label_2_spec.json` |

两套标签**不要混用**：用 A 的 y 训练、用 B 的窗口回测，结论无效。

当前落盘（`bs5m_v2`，见各自 spec）：执行日 `20210105`–`20251230`，约 1210 日 × 2882 只，有效 y 约 92%。复权跟批次：`baostock foreAdjustFactor`，锚点 `2021-01-01`。收益是价格比，锚点主要影响水平、对 y 影响很小。

---

## 目录

```text
label/
├── README.md                 # 本说明
├── compute_label.py          # 从 5m 算 y，按日写 fea
├── merge_label_feature.py    # 按日 fea → 一张长表
├── label_1/                  # 按日：{YYYYMMDD}.fea，列 code, y
├── label_2/
├── label_1.fea               # 长表 date, code, y（模型/筛选主输入）
├── label_2.fea
├── tradable_mask.fea         # 回测可买集合（backtest.py 生成）
├── tradable_mask_meta.json
└── meta/
    ├── label_spec.json       # label_1 定义 + 最近一次全量统计
    ├── label_2_spec.json
    └── trade_calendar.json   # 交易日缓存（Baostock）
```

`.fea` 是数据产物，不进 git。脚本和 `meta/*.json`、`tradable_mask_meta.json` 进 git。

---

## 各文件

### `compute_label.py`

算 `label_1` 或 `label_2`。复权方式、区间来自 `--batch` 对应的 `field_defs.py`（须与 daily 字段批次一致）。价格源：优先 `data/BS_5m/*.parquet`；没有则用 `data/raw_data/5m/fea/sz_daily_*.fea` + 已缓存的 `adjust_factors`。

写出 `label/{name}/{YYYYMMDD}.fea`（列 `code, y`），并刷新对应 spec。`label_2` 写 `label_2/` 和 `meta/label_2_spec.json`，**不会覆盖** `label_spec.json`。

```bash
cd /home/wzw/Quant

# label_1（默认）
python3 label/compute_label.py --batch bs5m_v2

# label_2
python3 label/compute_label.py --batch bs5m_v2 --name label_2

# 只重算某信号年
python3 label/compute_label.py --batch bs5m_v2 --name label_1 --year 2025
```

`--source auto|parquet|5m_fea`；`--skip-adjust` 跳过复权。

### `merge_label_feature.py`

把按日文件拼成一张长表，列 `date, code, y`。`date` 来自文件名（执行日 `YYYYMMDD`）。

```bash
# 默认：label_1/ → label_1.fea
python3 label/merge_label_feature.py

python3 label/merge_label_feature.py \
  --in_dir /home/wzw/Quant/label/label_2 \
  --out /home/wzw/Quant/label/label_2.fea
```

下游（训练、筛选、因子验证）读的是这张长表，不是按日目录。

### `label_1/`、`label_2/`

按执行日一片。单日文件只有 `code, y`，没有 `date` 列（日期在文件名里）。

### `label_1.fea`、`label_2.fea`

合并后的长表。`factor_library`、GP、RL 默认 `label_1.fea`；`mresearch` 默认 `label_2.fea`。

### `meta/label_spec.json`、`meta/label_2_spec.json`

公式、买卖时点、所用批次、区间、股票数、有效率。每次 `compute_label.py` 全量跑完会重写。

### `meta/trade_calendar.json`

`compute_label.py` 向 Baostock 拉交易日后的缓存。键：`start`、`end`、`dates`。覆盖请求区间则不再请求。

### `tradable_mask.fea`、`tradable_mask_meta.json`

回测用的可买集合，由 `mresearch/backtest.py` 生成，不是 `compute_label.py` 产物。长表列：

```text
date, code, can_buy, has_label, not_limit_up, not_st, empty_ask
```

`can_buy = has_label & not_limit_up & not_st`。当前 **v3**：

| 列 | 规则 |
| --- | --- |
| `has_label` | 构建 mask 时所用 label 的 y 为有限值（缺 D 日买价或次日卖价 ≈ 停牌/不可交易） |
| `not_limit_up` | 不是「价格涨停 ∪ 早盘空卖盘」 |
| 价格涨停 | D 日 13:05 **未复权**开盘 ≥ 主板 10% / 创业板 20% 涨停价 |
| 空卖盘 | 早盘最后一张 tick（`created_at` 本地时 ≤ 11:30:00）五档卖价、卖量全为 0；**缺 tick 不当成涨停** |
| `not_st` | 占位 True；ST 5% 封板由空卖盘覆盖，无独立 ST 名单 |

强制重算 mask：删掉上述两个文件后再跑 `backtest.py`，或使用其 `--rebuild-mask`。

---

## 时序（防泄漏）

执行日 `D` 的 y 是 **D 日 13:00 之后** 才实现的收益。配因子时：

- `daily` 因子：只用 `D-1` 全日数据（15:00 截止），入库时已把源日移到执行日 `D`
- `morning` 因子：只用 `D` 日早盘到 11:30

详见 `factor_library/README.md`。

---

## 测试

```bash
python3 -m pytest tests/test_label_2.py tests/test_limit_up.py
```
