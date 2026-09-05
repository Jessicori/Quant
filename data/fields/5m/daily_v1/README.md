# 5m/daily_v1 — 全日 5 分钟字段（不复权）

把当天 09:35–15:00 的 48 根 5 分钟 K（上午 24 + 下午 24）聚成每日每票一行，供 `availability=daily` 的因子使用。当前全部用未复权行情计算。

26 列一次写出：12 个路径字段 + 14 个 `d2_*`。不落盘：`d_high_low_order`、`d_close30_vs_prior`、`d_ret_lunch`、`d_pm_reversal`、`d2_max_abs_bar_ret`、`d2_signed_shock`。`5m/daily_v2/` 是空目录，留给以后整版更新，不是本批的 `d2_*`。

本批次**只保留依赖全日 5m 路径**的刻画；已与 `raw_data=1d` daily 因子或 `5m/morning_v1` morning 因子同义/近义的字段已剔除。Rolling / `Mean` 不占新列。

## 日期语义（重要）

文件名中的日期 **T 是源日**：`daily/T.fea` 用的是 **T 日全日** 5m。**本批次不做执行日移位**。

因子入库时，`availability=daily` 才会把源日 T 对齐到下一交易日（执行日）。

## 输入


| 来源  | 路径                                             | 用途                                    |
| --- | ---------------------------------------------- | ------------------------------------- |
| 5m  | `data/raw_data/5m/fea/sz_daily_{YYYYMMDD}.fea` | 当天全日 OHLCV（必须完整日面板；不用 `sz_morning_*`） |


5m 的 `volume` / `amount` 是该 5 分钟区间量，不是累计。

## 输出

```text
data/fields/5m/daily_v1/
├── README.md
├── field_defs.py
├── compute_daily_fields.py
├── meta/
│   ├── field_catalog.json
│   └── feature_list.json
└── daily/{YYYYMMDD}.fea
```

每个输出文件一列 `code`（`szse.000001`）加下面 26 个字段。因子元数据 `field_batch` 写 `5m/daily_v1`。

## 已剔除的重复项 / 筛掉字段


| 类别          | 剔除字段                                                                     | 原因                                               |
| ----------- | ------------------------------------------------------------------------ | ------------------------------------------------ |
| vs 1d daily | `d_kmid/klen/kup/klow/ksft2`、`d_gap_*`、`d_overnight_vs_day`、`d_vwap_dev` | 日线 OHLCV（+昨收）即可构造                                |
| vs morning  | `d_ret_open30`、`d_vol_open30_share`、`d_open30_vs_rest`                   | 与 `m_ret_open30` / `m_vol_open30_share` 等同窗口或强重叠 |
| 本版不要 | `d_high_low_order`、`d_close30_vs_prior`、`d_ret_lunch`、`d_pm_reversal`、`d2_max_abs_bar_ret`、`d2_signed_shock` | 尾盘改写 `d_ret_close30`；去掉高低点差、午休跳空、最大绝对收益、带符号最大冲击 |


## 字段一览



### 路径时点


| 字段                 | 公式                                  | 含义            |
| ------------------ | ----------------------------------- | ------------- |
| `d_high_time`      | 全日 `high` 首次最大值下标 `/ 47`   | 最高价首次出现时刻     |
| `d_low_time`       | 全日 `low` 首次最小值下标 `/ 47`    | 最低价首次出现时刻     |
| `d_vol_peak_time`  | 全日 `volume` 首次最大值下标 `/ 47` | 成交量峰值时刻       |



### 时段收益结构


| 字段                   | 公式                                     | 含义         |
| -------------------- | -------------------------------------- | ---------- |
| `d_ret_close30`      | `d_close / close_14:30 - 1`            | 尾盘 30 分钟收益 |
| `d_pm_ret`           | `d_close / open_13:05 - 1`             | 下午盘收益      |
| `d_am_pm_ret_diff`   | `(close_11:30 / d_open - 1) - d_pm_ret` | 上午减下午      |


`am_ret = close_11:30 / d_open - 1` 不单独落盘。

### 量能 / 波动结构


| 字段                    | 公式                                  | 含义                                    |
| --------------------- | ----------------------------------- | ------------------------------------- |
| `d_vol_close30_share` | `sum(volume[14:35–15:00]) / d_volume` | 尾盘量占全日                                |
| `d_vol_am_share`      | `sum(volume[09:35–11:30]) / d_volume` | 上午量占全日                                |
| `d_range_am_pm_ratio` | `(am_high-am_low) / (pm_high-pm_low)` | 上下午振幅比                                |
| `d_realized_vol`      | `Std(bar_ret, ddof=1) * sqrt(48)`   | 全日已实现波动                               |
| `d_rv_am_pm_ratio`    | `RV_am / RV_pm`                     | 上下午已实现波动比                             |
| `d_corr_pv`           | `Corr(bar_ret[1:], Δvolume[1:])`    | 全日价量相关                                |



### `d2_*`


| 字段 | 公式 | 含义 |
| --- | --- | --- |
| `d2_vol_up_ratio` | `sum(volume[r>0]) / sum(volume)` | 上涨 bar 成交量占全日 |
| `d2_amt_up_ratio` | `sum(amount[r>0]) / sum(amount)` | 上涨 bar 成交额占全日 |
| `d2_vol_imbalance` | `(上涨量−下跌量) / 全日量` | 净失衡 |
| `d2_large_move_vol_share` | `sum(volume[\|r\|≥中位数]) / sum(volume)` | 大波动 bar 量占比 |
| `d2_max_up_bar_ret` | `max(r \| r>0)` | 最大单根上涨 |
| `d2_min_bar_ret` | `min(r)` | 最负一根 |
| `d2_median_abs_bar_ret` | `quantile(\|r\|, 0.5)` | 典型冲击 |
| `d2_tail_abs_bar_ret` | 最大 3 个 `\|r\|` 均值 | 尾部冲击 |
| `d2_bar_ret_iqr` | `Q75(r)-Q25(r)` | 四分位距 |
| `d2_ret_skew_intra` | `m3 / m2^{1.5}` | 偏度 |
| `d2_ret_kurt_intra` | `m4 / m2^2 - 3` | 超额峰度 |
| `d2_bar_up_share` | 上涨根数 / 有效根数 | 上涨 K 占比 |
| `d2_pos_ret_mass` | `sum(max(r,0)) / sum(\|r\|)` | 正收益幅度占比 |
| `d2_ret_autocorr1` | `Corr(r[:-1], r[1:])` | 一阶自相关 |

## 复权：本版全部不复权

字段均为当日 5m 路径内的比值、时点或相关；同一交易日复权乘数会约掉或只涉及成交量，未乘因子不影响结果。本批次不再使用跨日 `prev_close`。

## 计算

日更（所有已有 5m 面板，含本批）：

```bash
python3 /home/wzw/Quant/data/fields/5m/scripts/update_fields.py \
  --date 2026-09-04 \
  --overwrite
```

只跑本批：

```bash
# 历史回补（已存在则跳过）
python3 /home/wzw/Quant/data/fields/5m/daily_v1/compute_daily_fields.py \
  --skip-existing

# 单日更新
python3 /home/wzw/Quant/data/fields/5m/daily_v1/compute_daily_fields.py \
  --date 2026-09-01 \
  --overwrite
```

字段算完后，因子侧再按执行日更新（会做 daily 的源日 → 下一交易日对齐）：

```bash
python3 -m factor_library.update_daily_values --date 2026-08-21
```

测试：

```bash
python3 -m pytest tests/test_5m_daily_fields.py
```
