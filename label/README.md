# label

与字段批次解耦的统一收益标签（y）。`date` 一律是**执行日 D**：当天 13:00 可以下单的那一天，不是信号日。

信号日是 `D-1`（上一交易日）。因子值、模型分数、回测都按同一执行日 `date` 与这里的 y 对齐。

```text
D-1 收盘 / D 日 11:30 早盘   →  因子可用
                D 日 13:00  →  买入（执行日；5m 13:05 open）
           D+1  09:30 或 13:00 →  卖出（见 label_1 / label_2）
           D+21 13:00         →  卖出（见 label_3；停牌顺延）
```

---

## 标签定义

### label_1 — 隔夜（主研究 / 因子库）

买入仍用 5 分钟 K 的 13:05 bar **open** 代理 13:00：

```text
买：D 日 13:00（5m 13:05 open）
卖：D+1 日 09:30（早盘第一根 5m open）
y(D) = open(D+1) / p_entry(D) - 1
```

缺 `13:05` 时退化为当日 `hhmm >= 13:00` 的第一根。入场价或出场价缺失、非有限、或入场价 ≤ 0 时，`y` 为 NaN。正式名 `ret_1300_buy_d1_open`。

因子库验证、AlphaGen / GP、`factor_filter` 都读 `label_1.fea`。

### label_2 — 持有一整日（含退市）

公式与旧 `label_2` 相同，差别只在股票池：用当前 5m 全市场（含已退市），不再沿用旧矩形。

```text
买：D 日 13:00（5m 13:05 open）
卖：D+1 日 13:00（5m 13:05 open）
y(D) = p_entry(D+1) / p_entry(D) - 1
```

5m 没有 `13:00` 这根 K，13:00 价就是 `13:05` 那根的 open。缺 `13:05` 时退化为 `hhmm >= 13:00` 第一根。买卖价默认再乘各自日期的 `adj_factor_bwd_acc`。入场或出场缺失 / ≤ 0 → `y` 为 NaN。

股票池 = **当日 5m ∪ 次日 5m**。正式名 `ret_1300_buy_d1_1300`。

`mresearch/run.py`、`mresearch/backtest.py` 默认读合并后的 `label_2.fea`。日文件由 `compute_label_2.py` 写到 `label/label_2/`。

### label_3 — 持有 21 个交易日（价比）

不是 `label_2_h21`。`label_2_h21` 是一日 `label_2` 连乘；中间停牌会被当成 0 收益，且 T→T+1 卖不出时整段 y 为 NaN。`label_3` 直接比 T 与实际卖出日的 13:00 价。

```text
买：T 日 13:00（5m 13:05 open）
卖：T+21 日 13:00（5m 13:05 open）
y(T) = p_sell / p_buy - 1
```

买卖价默认再乘各自日期的 `adj_factor_bwd_acc`。T+21 当天该股停牌 / 没有有效 13:00 卖价 → 卖出日往后顺延（T+22, T+23, …）；一直卖不出 → y 为 NaN。持有期内中间停牌不影响（已经持仓）。T 当天没有有效买价 → y 为 NaN。

股票池 = **T 日 5m ∪ 计划卖出日 T+21 日 5m**。正式名 `ret_1300_buy_d21_1300`。不覆盖 `label_2` / `label_2_h21` / `label_2_h63`。

### 对照

| | label_1 | label_2 | label_3 |
| --- | --- | --- | --- |
| 买 | D 13:05 open | 同左 | 同左 |
| 卖 | D+1 早盘 open | D+1 13:05 open | T+21 13:05 open（停牌顺延） |
| 公式 | `open(D+1) / p_entry(D) - 1` | `p_entry(D+1) / p_entry(D) - 1` | `p_sell / p_buy - 1` |
| 股票池 | 5m 面板 | 当日∪次日 5m（含退市） | T∪T+21 5m（含退市） |
| 日文件 | `label_1/{YYYYMMDD}.fea` | `label_2/{YYYYMMDD}.fea` | `label_3/{YYYYMMDD}.fea` |
| 长表 | `label_1.fea` | `label_2.fea` | `label_3.fea` |
| 规格 | `meta/label_spec.json` | `meta/label_2_spec.json` | `meta/label_3_spec.json` |
| 脚本 | `compute_label.py` | `compute_label_2.py` | `compute_label_3.py` |

各套标签**不要混用**：用 A 的 y 训练、用 B 的窗口回测，结论无效。

---

## 目录

```text
label/
├── README.md                 # 本说明
├── compute_label.py          # label_1：从 5m 算 y，按日写 fea
├── compute_label_2.py        # label_2：D/D+1 5m 13:00 open，含退市
├── compute_label_3.py        # label_3：T / T+21 5m 13:00 价比，停牌顺延
├── compute_tradable_mask.py  # 早盘末买一/卖一挂单金额，按日写 fea
├── merge_label_feature.py    # 按日 fea → 一张长表
├── label_1/                  # 按日：{YYYYMMDD}.fea，列 code, y
├── label_2/
├── label_3/
├── tradable_mask/            # 按日：{YYYYMMDD}.fea，列 code, can_buy, can_sell（金额，元）
├── label_1.fea               # 长表 date, code, y（模型/筛选主输入）
├── label_2.fea
├── label_3.fea
├── tradable_mask.fea         # 长表 date, code, can_buy, can_sell（卖一/买一金额，元）
├── tradable_mask_meta.json
└── meta/
    ├── label_spec.json       # label_1 定义 + 最近一次全量统计
    ├── label_2_spec.json
    ├── label_3_spec.json
    └── trade_calendar.json   # 交易日缓存（Baostock）
```

`.fea` 是数据产物，不进 git。脚本和 `meta/*.json`、`tradable_mask_meta.json` 进 git。

---

## 各文件

### `compute_label.py`

算 `label_1`。复权方式、区间来自 `--batch` 对应的 `field_defs.py`（须与 daily 字段批次一致）。价格源：优先 `data/BS_5m/*.parquet`；没有则用 `data/raw_data/5m/fea/sz_daily_*.fea` + 已缓存的 `adjust_factors`。

写出 `label/label_1/{YYYYMMDD}.fea`（列 `code, y`），并刷新 `meta/label_spec.json`。**不会覆盖** `label_2`。`python3 compute_label.py --name label_2` 会退出并指向 `compute_label_2.py`。

```bash
cd /home/wzw/Quant

python3 label/compute_label.py --batch bs5m_v2
python3 label/compute_label.py --batch bs5m_v2 --name label_1 --year 2025
```

`--source auto|parquet|5m_fea`；`--skip-adjust` 跳过复权。

### `compute_label_2.py`

按执行日写 `label_2/`。买、卖都是 5m `13:05` open（代理 13:00）。池子是当日与次日 5m 的并集（含退市）。默认 `raw * adj_factor_bwd_acc`。

```bash
python3 /home/wzw/Quant/label/compute_label_2.py --smoke

python3 /home/wzw/Quant/label/compute_label_2.py --date 20240102

python3 /home/wzw/Quant/label/compute_label_2.py \
  --start 2021-01-04 --end 2026-09-10 --workers 2

# 全量后再拼长表（会覆盖 label_2.fea）
python3 /home/wzw/Quant/label/compute_label_2.py \
  --start 2021-01-04 --end 2026-09-10 --merge
```

`--skip-existing` 跳过已有日文件；`--skip-adjust` 用未复权价。测试：`python3 -m pytest tests/test_label_2.py`

### `compute_label_2_h.py`

从 `label_2.fea` 乘算 H 日标签（只做 21 / 63）。不读 5m，不覆盖 `label_2`。

```text
y_H(D) = ∏(1+y) − 1，窗口 [D, D+H)
y(D) 非有限 → NaN
窗口内 NaN 跳过（当 0 收益），窗口不延长
y(D+H-1) 非有限 → 往后推到下一个有限 y；没有则 NaN
日历不够 H 天 → NaN
```

```bash
python3 /home/wzw/Quant/label/compute_label_2_h.py --horizon 21,63
```

写出 `label/label_2_h21/`、`label/label_2_h63/` 日文件，长表 `label/label_2_h21.fea`、`label_2_h63.fea`，规格 `meta/label_2_h{H}_spec.json`。

21 日正式价比请用 `compute_label_3.py`，不要把 h21 当评价标签。

### `compute_label_3.py`

按执行日写 `label_3/`。买、卖都是 5m `13:05` open（代理 13:00）。计划卖出日是 T+21；当天该股停牌则卖出日往后顺延。池子是 T 与计划 T+21 的 5m 并集（含退市）。默认 `raw * adj_factor_bwd_acc`。不覆盖 `label_2` / `label_2_h21`。

```bash
python3 /home/wzw/Quant/label/compute_label_3.py --smoke

python3 /home/wzw/Quant/label/compute_label_3.py --date 20240102

python3 /home/wzw/Quant/label/compute_label_3.py \
  --start 2021-01-04 --end 2026-08-20 --workers 2

# 全量后再拼长表（会覆盖 label_3.fea）
python3 /home/wzw/Quant/label/compute_label_3.py \
  --start 2021-01-04 --end 2026-08-20 --merge
```

`--skip-existing` 跳过已有日文件；`--skip-adjust` 用未复权价。测试：`python3 -m pytest tests/test_label_3.py`

### `compute_tradable_mask.py`

执行日 D 的早盘最后一张 tick（本地时 ≤ 11:30:00，含 11:30 快照）：

| 列 | 含义 |
| --- | --- |
| `can_buy` | 卖一挂单金额 `a1 * a1_v`，无滑点可买上限（元，不是布尔） |
| `can_sell` | 买一挂单金额 `b1 * b1_v`，无滑点可卖上限（元，不是布尔） |

无挂单（价/量缺失或 ≤ 0）记 0。优先 `sz_daily_*`，没有则用 `sz_morning_*`。单日文件列 `code, can_buy, can_sell`，日期在文件名。

与长表 `tradable_mask.fea` 同名同义：都是一档挂单金额，不是旧版布尔 `can_buy`。

拼长表（会覆盖 `tradable_mask.fea`；旧布尔 v3 在 `label/_stash/tradable_mask_bool_20240102_20260831.fea`）：

```bash
python3 /home/wzw/Quant/label/compute_tradable_mask.py --merge
```

规格写 `meta/tradable_mask_book_spec.json`。

```bash
python3 /home/wzw/Quant/label/compute_tradable_mask.py --date 20240102

python3 /home/wzw/Quant/label/compute_tradable_mask.py \
  --start 2024-01-01 --end 2025-12-31 --skip-existing
```

测试：`python3 -m pytest tests/test_compute_tradable_mask.py`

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

### `label_1/`、`label_2/`、`label_3/`

按执行日一片。单日文件只有 `code, y`，没有 `date` 列（日期在文件名里）。

### `label_1.fea`、`label_2.fea`、`label_3.fea`

合并后的长表。`factor_library`、GP、RL 默认 `label_1.fea`；`mresearch` 默认 `label_2.fea`。`label_3` 是 21 日价比评价标签，不替换生产 `label_2`。

### `meta/label_spec.json`、`meta/label_2_spec.json`、`meta/label_3_spec.json`

公式、买卖时点、区间、股票数、有效率。`label_spec.json` 由 `compute_label.py` 刷新；`label_2_spec.json` 由 `compute_label_2.py` 刷新；`label_3_spec.json` 由 `compute_label_3.py` 刷新。

### `meta/trade_calendar.json`

`compute_label.py` 向 Baostock 拉交易日后的缓存。键：`start`、`end`、`dates`。覆盖请求区间则不再请求。

### `tradable_mask.fea`、`tradable_mask_meta.json`

由日频 `tradable_mask/{YYYYMMDD}.fea` 拼成的长表，列：

```text
date, code, can_buy, can_sell
```

`can_buy` / `can_sell` 是早盘末卖一 / 买一挂单金额（元）。旧布尔 v3（`has_label, not_limit_up, empty_ask`）已挪到 `label/_stash/tradable_mask_bool_20240102_20260831.fea`。`mresearch` / `OOS` / `trade` 若仍按布尔 `can_buy` 过滤，需要改读金额或改回 stash。

当前覆盖 20240102–20260831。重拼：`python3 label/compute_tradable_mask.py --merge`。

---

## 时序（防泄漏）

执行日 `D` 的 y：`label_1` 在 D+1 开盘后才实现；`label_2` 在 **D+1 日 13:00** 才实现；`label_3` 在 **T+21 日 13:00**（停牌则更晚）才实现。配因子时：

- `daily` 因子：只用 `D-1` 全日数据（15:00 截止），入库时已把源日移到执行日 `D`
- `morning` 因子：只用 `D` 日早盘到 11:30

详见 `factor_library/README.md`。

---

## 测试

```bash
python3 -m pytest tests/test_label_2.py tests/test_label_3.py tests/test_limit_up.py tests/test_compute_tradable_mask.py

python3 /home/wzw/Quant/label/compute_label_2.py --smoke
python3 /home/wzw/Quant/label/compute_label_3.py --smoke
```

---

## 标签时间信息（2026-10-06，步骤 1）

`timing.py` 单独生成时间附表，不修改正式标签日文件、长表或 `meta/*_spec.json`。
目前只处理 `label_2`、`label_3`；`label_1` 的因子研究调用方保持原接口，本轮不改变其训练协议。

- `label_2_schedule(dates, calendar)` 按交易日历推导一日标签的正常计划日期，不要求逐股存储。
- `TimingBuilder.build(date, label, reference=...)` 在需要检查异常取价或长标签顺延时重建时间信息。
- `compute_label_3.find_sell_prices(..., return_dates=True)` 返回 `p_sell, actual_exit_date`；默认仍只返回价格 Series，兼容原调用。
- `read_timing(path, require_available=False)` 校验附表结构、键唯一和时间先后。`require_available=True` 还要求有限标签通过原值对账、具有可靠时间及非空可用时刻；此接口尚未接入训练。

附表采用 Arrow IPC `.fea`，键为 `label_version, date, code`，包含入场、计划退出、实际采用的退出时间、选中 bar 的时间、状态、复权缺失/取价回退标记，以及 `y_reconstructed, y_reference, value_match`。
`label_version` 标识公式；具体源数据与实现版本由同目录 `manifest.json` 的 SHA-256 记录绑定。
`--reference` 必须是原 `date, code, y` 长表，有限数值按 `atol=rtol=1e-12` 核对。重建值与原值不符的行不可标为时间可靠。

时间语义：标准 `13:05 open` 仍按原定义代理 13:00；回退到其他 bar 时保留所选 bar 的结束时刻作为保守时间上界，不冒称精确成交时刻。所有时间带 `Asia/Shanghai` 时区。

收益实现不证明供应商数据已经到达。默认 `label_available_at=NaT`、`availability_basis=unknown`；只有显式指定 `--availability-delay` 时，才按“所选退出 bar 结束时间 + 指定延迟”填入研究假设，并标记 `assumed_bar_end_plus_delay`。该假设需要覆盖价格、复权等全部依赖的延迟，并非实测到达时间。本次验收没有采用这个假设，也未决定步骤 3 的训练截止规则。

状态区分：

- `realized / realized_extended`：正常或顺延后取得退出价。
- `pending`：计划退出日在明确观察截止之后。
- `calendar_exhausted`：日历不够，不能据此推断收益尚未兑现。
- `invalid_entry_price / no_exit_price`：无有效入场价，或观察窗口内未找到退出价；不宣称真实停牌或永不复牌。
- `missing_entry_source / missing_exit_source / source_gap`：源文件缺失。
- `realized_with_source_gap / realized_with_adjustment_fallback`：可重建数值，但时序或复权证据不足，不标为可靠。

`--observation-end` 是明确的、已观察到的最后交易日；程序不读取其后的行情。尾端尚未知计划退出日股票池时，只能记录入场日及参考标签中可识别的代码；这不是推理候选池。完全无法识别代码的缺文件日显式报错并记入不完整 manifest，不伪造证券行。

示例（输出目录必须不存在；必须显式指定日期，不默认启动全历史任务）：

```bash
python3 label/timing.py \
  --label label_3 --dates 20240102 --observation-end 20240208 \
  --reference label/label_3.fea \
  --out-dir mresearch/results/my_timing_check
```

原标签生成脚本保持只写原 `code,y` 日文件的行为。附表通过以上独立入口生成，避免因生成附表而刷新正式值表或规格。历史全量附表尚未生成。
