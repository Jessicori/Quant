# 5m_daily_v1 — 全日 5 分钟字段（不复权）

把当天 09:35–15:00 的 48 根 5 分钟 K（上午 24 + 下午 24）聚成每日每票一行，供 `availability=daily` 的因子使用。当前全部用未复权行情计算。

本批次**只保留依赖全日 5m 路径**的刻画；已与 `raw_data=1d` daily 因子或 `5m_morning_v1` morning 因子同义/近义的字段已剔除。

## 日期语义（重要）

文件名中的日期 **T 是源交易日**：`daily/T.fea` 用的是 **T 日全日** 5m。**本批次不做执行日移位**。

因子入库时，`availability=daily` 才会把源日 T-1 的字段值对齐到执行日 T。

## 输入


| 来源  | 路径                                             | 用途                                    |
| --- | ---------------------------------------------- | ------------------------------------- |
| 5m  | `data/raw_data/5m/fea/sz_daily_{YYYYMMDD}.fea` | 当天全日 OHLCV（必须完整日面板；不用 `sz_morning_*`） |


5m 的 `volume` / `amount` 是该 5 分钟区间量，不是累计。

## 输出

```text
data/fields/5m_daily_v1/
├── README.md
├── scripts/
│   ├── field_defs.py
│   └── compute_daily_fields.py
├── meta/
│   ├── field_catalog.json
│   └── feature_list.json
└── daily/{YYYYMMDD}.fea
```

每个输出文件一列 `code`（`szse.000001`）加下面 16 个字段。

## 已剔除的重复项


| 类别          | 剔除字段                                                                     | 原因                                               |
| ----------- | ------------------------------------------------------------------------ | ------------------------------------------------ |
| vs 1d daily | `d_kmid/klen/kup/klow/ksft2`、`d_gap_*`、`d_overnight_vs_day`、`d_vwap_dev` | 日线 OHLCV（+昨收）即可构造                                |
| vs morning  | `d_ret_open30`、`d_vol_open30_share`、`d_open30_vs_rest`                   | 与 `m_ret_open30` / `m_vol_open30_share` 等同窗口或强重叠 |




## 字段一览



### 路径时点


| 字段                 | 公式                                  | 含义            |
| ------------------ | ----------------------------------- | ------------- |
| `d_high_time`      | `first_index_of_max(bar_high)/47`   | 最高价首次出现时刻     |
| `d_low_time`       | `first_index_of_min(bar_low)/47`    | 最低价首次出现时刻     |
| `d_high_low_order` | `d_high_time-d_low_time`            | 高低点先后（正=先低后高） |
| `d_vol_peak_time`  | `first_index_of_max(bar_volume)/47` | 成交量峰值时刻       |




### 时段收益结构


| 字段                   | 公式                                     | 含义         |
| -------------------- | -------------------------------------- | ---------- |
| `d_ret_close30`      | `d_close/close_14:30-1`                | 尾盘 30 分钟收益 |
| `d_close30_vs_prior` | `d_ret_close30-(close_14:30/d_open-1)` | 尾盘相对此前全日   |
| `d_ret_lunch`        | `open_13:05/close_11:30-1`             | 午休跳空       |
| `d_pm_ret`           | `d_close/open_13:05-1`                 | 下午盘收益      |
| `d_am_pm_ret_diff`   | `am_ret-d_pm_ret`                      | 上午减下午      |
| `d_pm_reversal`      | `am_ret*d_pm_ret`                      | 负值=日内反转    |


说明：`am_ret=(close_11:30/d_open-1)`  alone 等于 morning 的 `m_kmid`，故不单独落盘，只出现在差分/乘积字段中。

### 量能 / 波动结构


| 字段                    | 公式                                  | 含义                                    |
| --------------------- | ----------------------------------- | ------------------------------------- |
| `d_vol_close30_share` | `sum(volume[14:35–15:00])/d_volume` | 尾盘量占全日                                |
| `d_vol_am_share`      | `sum(volume[09:35–11:30])/d_volume` | 上午量占全日（分母是全日，不同于 morning 的开盘 30 分占早盘） |
| `d_range_am_pm_ratio` | `am_range/pm_range`                 | 上下午振幅比                                |
| `d_realized_vol`      | `Std(bar_ret)*sqrt(48)`             | 全日已实现波动                               |
| `d_rv_am_pm_ratio`    | `RV_am/RV_pm`                       | 上下午已实现波动比                             |
| `d_corr_pv`           | `Corr(bar_ret[1:],Δvolume[1:])`     | 全日价量相关                                |




## 复权：本版全部不复权

字段均为当日 5m 路径内的比值、时点或相关；同一交易日复权乘数会约掉或只涉及成交量，未乘因子不影响结果。本批次不再使用跨日 `prev_close`。

## 计算

```bash
# 历史回补（已存在则跳过）
python3 /home/wzw/Quant/data/fields/5m_daily_v1/scripts/compute_daily_fields.py \
  --skip-existing

# 单日更新
python3 /home/wzw/Quant/data/fields/5m_daily_v1/scripts/compute_daily_fields.py \
  --date 2026-09-01 \
  --overwrite
```

字段算完后，因子侧再按执行日更新（会做 daily 的 T-1 对齐）：

```bash
python3 -m factor_library.update_daily_values --date 2026-08-21
```

测试：

```bash
python3 -m pytest tests/test_5m_daily_fields.py
```

