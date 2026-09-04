# 5m_morning_v1 — 早盘 5 分钟字段（不复权）

第一版 morning 字段批次：把当天 09:30–11:30 的 24 根 5 分钟 K 聚成每日每票一行，供 `availability=morning` 的因子在 11:30–13:00 使用。当前全部用未复权行情计算。

文件名中的日期 **T 就是执行日**：`morning/T.fea` 用的是 T 日早盘（截止 11:30），外加 T-1 未复权收盘做缺口。与 `1d/daily/` 不同：`1d/daily/T.fea` 用的是 T 日全日 K（15:00 后才齐）；daily 因子入库时才会把 T-1 的字段值对齐到执行日 T。本批次不移位。

## 输入


| 来源  | 路径                                                                                            | 用途                   |
| --- | --------------------------------------------------------------------------------------------- | -------------------- |
| 5m  | `data/raw_data/5m/fea/sz_morning_{YYYYMMDD}.fea`（优先）或 `sz_daily_{YYYYMMDD}.fea` 切 09:35–11:30 | 当天早盘 OHLCV           |
| 1d  | `data/raw_data/1d/fea/sz_daily_{YYYYMMDD}.fea` 的上一交易日                                         | `prev_close`，仅缺口三项使用 |


5m 的 `volume` / `amount` 是该 5 分钟区间量，不是累计。早盘成交量、成交额对 24 根求和；VWAP 用 `sum(amount)/sum(volume)`。

早盘 K 的定义：`m_open` = 09:35 bar 的 open；`m_close` = 11:30 bar 的 close；`m_high` / `m_low` 取 24 根极值。

## 输出

```text
data/fields/5m_morning_v1/
├── README.md
├── scripts/
│   ├── field_defs.py
│   └── compute_morning_fields.py
├── meta/
│   ├── field_catalog.json
│   └── feature_list.json
└── morning/{YYYYMMDD}.fea
```

每个输出文件一列 `code`（`szse.000001`）加下面 16 个字段。当前已落盘区间见 `meta/feature_list.json`。

## 字段一览



### K 线几何（当天早盘，复权因子会约掉）


| 字段        | 公式                                        | 含义                                |
| --------- | ----------------------------------------- | --------------------------------- |
| `m_kmid`  | `(m_close-m_open)/m_open`                 | 早盘实体收益                            |
| `m_klen`  | `(m_high-m_low)/m_open`                   | 早盘振幅                              |
| `m_kup`   | `(m_high-max(m_open,m_close))/m_open`     | 上影线                               |
| `m_klow`  | `(min(m_open,m_close)-m_low)/m_open`      | 下影线                               |
| `m_ksft2` | `(2*m_close-m_high-m_low)/(m_high-m_low)` | 11:30 在早盘高低区间的位置；`high=low` 为 NaN |




### 时段结构（当天 5m，复权因子会约掉）


| 字段                 | 公式                                     | 含义                          |
| ------------------ | -------------------------------------- | --------------------------- |
| `m_ret_open30`     | `close_10:00/m_open-1`                 | 开盘 30 分钟收益（09:30–10:00）     |
| `m_ret_close30`    | `m_close/close_11:00-1`                | 午休前 30 分钟收益（11:00–11:30）    |
| `m_open30_vs_rest` | `m_ret_open30-(m_close/close_10:00-1)` | 开盘 30 分钟与其后早盘的收益差           |
| `m_high_time`      | `first_index_of_max(bar_high)/23`      | 最高价首次出现时刻，0 靠近开盘，1 靠近 11:30 |




### 微观结构 / 量能（当天 5m，复权因子会约掉或只用成交量）


| 字段                   | 公式                                  | 含义                    |
| -------------------- | ----------------------------------- | --------------------- |
| `m_vwap_dev`         | `m_close/(m_amount/m_volume)-1`     | 11:30 相对早盘 VWAP       |
| `m_realized_vol`     | `Std(bar_ret,ddof=1)*sqrt(24)`      | 早盘已实现波动               |
| `m_corr_pv`          | `Corr(bar_ret[1:],Δvolume[1:])`     | 价变与量变相关；样本不足或零波动为 NaN |
| `m_vol_open30_share` | `sum(volume[09:35–10:00])/m_volume` | 开盘 30 分钟成交量占早盘比重      |




### 隔夜缺口（跨日，除权日未处理）


| 字段                  | 公式                                     | 含义                               |
| ------------------- | -------------------------------------- | -------------------------------- |
| `m_gap_open`        | `m_open/prev_close-1`                  | 当日隔夜跳空                           |
| `m_gap_fill`        | `(m_open-m_close)/(m_open-prev_close)` | 截至 11:30 的缺口回补；相对缺口 < 0.1% 为 NaN |
| `m_overnight_vs_am` | `m_gap_open-m_kmid`                    | 隔夜收益减早盘收益                        |


`prev_close` 为 T-1 **全日**未复权收盘，不是昨天 11:30。

## 复权：本版全部不复权

价格、成交额都不乘 `adj_factor_bwd_acc`；成交量本来就不复权。

真正还没处理、会在除权日算错的只有下面 **3 个缺口字段**：

- `m_gap_open`
- `m_gap_fill`
- `m_overnight_vs_am`

它们比较的是当天 `m_open` 和 T-1 `prev_close`。非除权日两者口径相同，未复权结果正确；除权日开盘已是除权价、昨收还是登记日收盘，未复权缺口会混进分红/送股的机械跳空。Baostock 的当天后复权因子要到 T 日 18:00 才入库，11:30 用不了官方 `f_T`，所以 v1 先不复权。

其余 13 个字段分子分母都是当天早盘价或只使用成交量，同一个后复权乘数会约掉，未乘因子不影响结果。

后续若要修缺口三项，应在 11:30 用已公告的除权方案自行构造因果 `f_T`，不要等 18:00 的 `sz_daily_{T}` 复权面板，也不要回测用官方 `f_T`、实盘用 `f_{T-1}`。

## 计算

```bash
python3 /home/wzw/Quant/data/fields/5m_morning_v1/scripts/compute_morning_fields.py \
  --skip-existing

先更新字段
python3 /home/wzw/Quant/data/fields/5m_morning_v1/scripts/compute_morning_fields.py \
  --date 2026-09-01 \
  --overwrite

再更新因子库
python3 -m factor_library.update_daily_values \
  --date 2026-08-18
```

测试：

```bash
python3 -m pytest tests/test_5m_morning_fields.py
```

