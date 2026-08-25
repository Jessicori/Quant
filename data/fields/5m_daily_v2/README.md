# 5m_daily_v2 — 全日 5 分钟字段（不复权）

在 `bs5m_v2` 的刻画思路上，筛选 **尚未进入 factorZoo、也不与 `5m_daily_v1` 重复** 的全日 5m 路径信号，聚成每日每票一行，供 `availability=daily` 因子使用。

工程格式与 `5m_daily_v1` 对齐：源日语义、仅 `sz_daily_*`、未复权、字段层不移位。

## 日期语义

`daily/{T}.fea` 的 **T 是源交易日**（T 日全日 5m）。执行日对齐由因子库 `availability=daily` 完成（源日 T-1 → 执行日 T）。

## 相对 `bs5m_v2` 的取舍

`bs5m_v2` 共 40 字段。本批 **不搬入**：

| 原因 | 示例 |
| --- | --- |
| 已在 factorZoo（多为 `raw_data=1d`） | `ret_5d/10d/20d`、`vol_5d/10d/20d`、`amihud_1d`、`gap_open`≈`alpha191_015` 等 |
| 纯日线 OHLCV / 多日滚动 | `parkinson_1d`、K 线结构、`win_rate_5d`、各类 rank |
| 与 `5m_daily_v1` / morning 同义 | `corr_pv_intra`、`realized_vol_intra`、`am_ret/pm_ret/am_vol_share/am_pm_ret_diff` |
| 需 T-1（本批 lookback=0） | `gap_overnight_share`、`price_vol_div` |

保留并扩展的是 `bs5m_v2` 的 **E 日内量价方向** 与 **J 日内极值/分布**（如 `vol_up_ratio`、`max_bar_ret`、`ret_skew_intra`、`bar_up_cnt`），用 `d2_` 前缀避免与旧字段名冲突。

## 输入

| 来源 | 路径 |
| --- | --- |
| 5m | `data/raw_data/5m/fea/sz_daily_{YYYYMMDD}.fea`（48 根；不用 `sz_morning_*`） |

## 输出

```text
data/fields/5m_daily_v2/
├── README.md
├── scripts/
│   ├── field_defs.py
│   └── compute_daily_fields.py
├── meta/
│   ├── field_catalog.json
│   └── feature_list.json
└── daily/{YYYYMMDD}.fea
```

## 字段一览（16）

### 量价方向（源自 `vol_up_ratio`）

| 字段 | 含义 |
| --- | --- |
| `d2_vol_up_ratio` | 上涨 bar 成交量占全日 |
| `d2_amt_up_ratio` | 上涨 bar 成交额占全日 |
| `d2_vol_imbalance` | (上涨量−下跌量)/全日量 |
| `d2_large_move_vol_share` | \|ret\|≥中位数 的 bar 量占比 |

### 极值（源自 `max_bar_ret`）

| 字段 | 含义 |
| --- | --- |
| `d2_max_abs_bar_ret` | max\|bar_ret\| |
| `d2_max_up_bar_ret` | 最大上涨 bar 收益 |
| `d2_min_bar_ret` | 最小（最负）bar 收益 |
| `d2_signed_shock` | 最大冲击 bar 的带符号收益 |
| `d2_median_abs_bar_ret` | \|bar_ret\| 中位数 |
| `d2_tail_abs_bar_ret` | 最大 3 根 \|bar_ret\| 均值 |

### 分布（源自 `ret_skew_intra` / `bar_up_cnt`）

| 字段 | 含义 |
| --- | --- |
| `d2_ret_skew_intra` | bar 收益偏度 |
| `d2_ret_kurt_intra` | bar 收益超额峰度 |
| `d2_bar_up_share` | 上涨 bar 占比 |
| `d2_pos_ret_mass` | 正收益幅度 / 绝对收益幅度 |
| `d2_bar_ret_iqr` | bar 收益四分位距 |
| `d2_ret_autocorr1` | 相邻 bar 收益一阶自相关 |

完整公式见 `meta/field_catalog.json`。

## 计算

```bash
# 历史回补
python3 /home/wzw/Quant/data/fields/5m_daily_v2/scripts/compute_daily_fields.py \
  --skip-existing

# 单日
python3 /home/wzw/Quant/data/fields/5m_daily_v2/scripts/compute_daily_fields.py \
  --date 2026-08-20 \
  --overwrite
```

测试：

```bash
python3 -m pytest tests/test_5m_daily_v2_fields.py
```
