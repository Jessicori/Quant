# tick/morning_v1 — 早盘 Tick 字段（不复权）

把深市 tick 聚成每日每票一行，供 `availability=morning` 因子在 11:30 后使用。T 日文件使用 T 日数据，不做执行日移位。

本批次两块写进**同一个** fea：

- 连续竞价 `09:30:00–11:30:00`：3 秒虚拟网格，26 个 `ob_*`
- 开盘集合竞价 `09:15:00–09:25:00`：只用已发布 tick，7 个 `auc_*`（旧库入过的 raw）

`auc_open_vol_share_am` 的分母用 11:30 前最后一张 `cum_volume`，必须等到 11:30。

## 输入

| 优先级 | 路径 | 用途 |
|--------|------|------|
| 1 | `data/raw_data/tick/fea/sz_morning_{YYYYMMDD}.fea` | 11:30 后实时早盘面板（须含 09:15） |
| 2 | `data/raw_data/tick/fea/sz_daily_{YYYYMMDD}.fea` | 历史回填 |

schema：`symbol`、`created_at`、`open/high/low/price`、`cum_volume/cum_amount`、`last_volume/last_amount` 及五档价量。不用 `trade_type`。日面板 15:00 才完整，不能据此声称实盘 11:30 可用。

## 连续竞价网格

缺失 3 秒快照视为状态未变：价格/累计量/五档前值填充；`last_volume` / `last_amount` 补 0。原始 `NaN` 不以前值掩盖。首个有效快照之前不回填。实现不把扩展网格落盘。

成交方向 `ŝ_k` 相对前一有效盘口自推断，不用 `trade_type`。无法判定则为 0，不进方向失衡的分子分母。

`Mean` / `Std` / `P90` 有效格 < 10 → NaN。窗内均值各自独立计数。

买入/卖出冲击：按金额沿对手五档吃单得到 VWAP，买方相对卖一、卖方相对买一。不在 3 秒网格上逐格平均，只取 `09:30:30` 至 `11:29:30` 每分钟第 30 秒的盘口（无该时刻 tick 则用此前最后一张有效快照），120 点再平均。五档金额不够时剩余按第五档价格成交；第五档价格无效则该点为 NaN。

## 集合竞价

不做 3 秒前填。09:25 前 `a1=b1` 为虚拟价，`M=a1_v`。lock = 第一张 `≥09:20`；open = 第一张 `[09:25, 09:30)`。主板/中小板用 `price`+`last_volume`；创业板常仍为指示盘口，用 `a1`/`a1_v`。**禁止回落到 09:30。**

## 输出

```text
data/fields/tick/morning_v1/
├── README.md
├── field_defs.py
├── compute_morning_fields.py
├── meta/
└── morning/{YYYYMMDD}.fea
```

每个文件：`code` + 33 列。公式见 `meta/field_catalog.json`。因子 `field_batch` 写 `tick/morning_v1`。两组窗口不同，只在 README/catalog 分组，不拆批次。

**不落盘：** `ob_depth_slope_asym_tw`、`ob_microprice_dev_last`、`ob_flow_impact_corr`，以及旧库未入的 19 个竞价字段。

## 列集合（33）

**26 个 `ob_*`：** `ob_bbo_imb_tw` `ob_book5_imb_tw` `ob_book5_imb_last`（11:25–11:30 均值） `ob_book5_imb_chg`（11:15–11:30 均值 − 09:30–10:00 均值） `ob_book5_imb_std` `ob_book5_amt_imb_tw` `ob_book5_imb_slope_tw` `ob_book5_amt_log_tw` `ob_book5_amt_log_ratio_tw` `ob_spread_x_depth_tw` `ob_rel_spread_tw` `ob_rel_spread_p90` `ob_top1_depth_share_tw` `ob_bid_avg_price_lvl_tw` `ob_ask_avg_price_lvl_tw` `ob_buy_slip_10w_tw` `ob_buy_slip_50w_tw` `ob_sell_slip_10w_tw` `ob_sell_slip_50w_tw` `ob_microprice_dev_tw` `ob_wmid15_dev_tw` `ob_microprice_tilt_tw` `ob_quote_churn` `ob_trade_imb_vol` `ob_trade_imb_amount` `ob_trade_dir_vol_share`

**7 个 `auc_*`：** `auc_px_ret_pre20` `auc_px_range_pre20` `auc_px_rev_up` `auc_px_ret_2025` `auc_px_rev_up_2025` `auc_unmatch_imb_2025` `auc_open_vol_share_am`

## 计算

```bash
python3 /home/wzw/Quant/data/fields/tick/morning_v1/compute_morning_fields.py \
  --start 2021-01-01 \
  --skip-existing

python3 /home/wzw/Quant/data/fields/tick/morning_v1/compute_morning_fields.py \
  --date 2026-09-04 \
  --overwrite
```

测试：

```bash
python3 -m pytest tests/test_tick_morning_v1_fields.py
```
