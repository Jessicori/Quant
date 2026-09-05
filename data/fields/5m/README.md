# 5m 字段

未复权 5 分钟聚合字段，按批次放在 `morning_v*` / `daily_v*` 下。因子元数据 `field_batch` 写 `5m/morning_v1` 或 `5m/daily_v1`；求值器读 `fields/<field_batch>/<availability>/{源日}.fea`。

字段层日期一律是**源日**，不做执行日移位。因子库：morning 源日 T → 执行日 T；daily 源日 T → 下一交易日。

```text
data/fields/5m/
├── README.md                 # 本文件：日更入口
├── scripts/
│   └── update_fields.py      # 统一更新/回补所有已有面板
├── morning_v1/               # 14 列；09:35–11:30 共 24 根
│   ├── field_defs.py
│   ├── compute_morning_fields.py
│   ├── meta/
│   └── morning/{YYYYMMDD}.fea
├── daily_v1/                 # 26 列；全日 48 根
│   ├── field_defs.py
│   ├── compute_daily_fields.py
│   ├── meta/
│   └── daily/{YYYYMMDD}.fea
└── daily_v2/                 # 空目录，留给以后整版更新（不是 d2_*）
```

不落盘：`m_gap_fill`、`m_overnight_vs_am`、`m_high_time`、`d_high_low_order`、`d_close30_vs_prior`、`d_ret_lunch`、`d_pm_reversal`、`d2_max_abs_bar_ret`、`d2_signed_shock`。Rolling / `Mean` 不占新列。

## 日更（morning + daily）

收盘后（或中午只更 morning）一条命令更新所有已有面板。`--date` 是**源日**。

```bash
cd /home/wzw/Quant

# 中午：只更 morning（11:30 后，优先 sz_morning_*，没有则切 sz_daily_*）
python3 /home/wzw/Quant/data/fields/5m/scripts/update_fields.py \
  --panel morning_v1 \
  --date 20260903 \
  --overwrite

# 收盘后：morning + daily 一起更
python3 /home/wzw/Quant/data/fields/5m/scripts/update_fields.py \
  --date 20260902 \
  --overwrite
```

`update_fields.py` 扫描 `morning_v*`、`daily_v*` 批次根目录下的 `compute_*_fields.py`；没有计算脚本的空批次（如 `daily_v2`）会跳过。


| 参数                  | 含义                            |
| ------------------- | ----------------------------- |
| `--date`            | 单源日 `YYYYMMDD` 或 `YYYY-MM-DD` |
| `--start` / `--end` | 区间回补                          |
| `--skip-existing`   | 已有 fea 则跳过                    |
| `--overwrite`       | 覆盖已有 fea                      |
| `--panel morning_v1 | daily_v1`                     |


历史回补：

```bash
python3 /home/wzw/Quant/data/fields/5m/scripts/update_fields.py --skip-existing
```

单批也可直接调计算脚本：

```bash
python3 /home/wzw/Quant/data/fields/5m/morning_v1/compute_morning_fields.py --date 2026-09-04 --overwrite
python3 /home/wzw/Quant/data/fields/5m/daily_v1/compute_daily_fields.py --date 2026-09-04 --overwrite
```

字段算完后再更新因子库（daily 会在因子侧做源日 → 下一交易日对齐）：

```bash
python3 -m factor_library.update_daily_values --date 2026-09-04
```



## 输入


| 面板      | 5m 原始                                                                            | 其它                                                 |
| ------- | -------------------------------------------------------------------------------- | -------------------------------------------------- |
| morning | `data/raw_data/5m/fea/sz_daily_{T}.fea` 优先，否则 `sz_morning_{T}.fea`，切 09:35–11:30 | `prev_close` 用于 `m_kmid` / `m_gap_open` |
| daily   | 仅 `sz_daily_{T}.fea`（全日 48 根；不用 `sz_morning_*`）                                  | 无                                                  |




## 列集合

**morning_v1（14）**

`m_kmid` `m_klen` `m_kup` `m_klow` `m_ksft2`
`m_gap_open`
`m_ret_open30` `m_ret_close30` `m_open30_vs_rest`
`m_vwap_dev` `m_realized_vol` `m_corr_pv` `m_vol_open30_share` `m_vol_close15_share`

**daily_v1（26）** = 12 个路径字段 + 14 个 `d2`_*

`d_high_time` `d_low_time` `d_vol_peak_time`
`d_ret_close30` `d_pm_ret` `d_am_pm_ret_diff`
`d_vol_close30_share` `d_vol_am_share` `d_range_am_pm_ratio` `d_realized_vol` `d_rv_am_pm_ratio` `d_corr_pv`
`d2_vol_up_ratio` `d2_amt_up_ratio` `d2_vol_imbalance` `d2_large_move_vol_share`
`d2_max_up_bar_ret` `d2_min_bar_ret` `d2_median_abs_bar_ret` `d2_tail_abs_bar_ret` `d2_bar_ret_iqr`
`d2_ret_skew_intra` `d2_ret_kurt_intra` `d2_bar_up_share` `d2_pos_ret_mass` `d2_ret_autocorr1`

公式见各批次 `README.md` 与 `meta/field_catalog.json`。除权日未处理：`m_kmid`、`m_gap_open`（11:30 无当日复权因子）。

## 测试

```bash
python3 -m pytest tests/test_5m_morning_fields.py tests/test_5m_daily_fields.py
```

