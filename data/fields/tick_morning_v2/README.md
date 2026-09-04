# tick_morning_v2 — 早盘集合竞价字段（不复权）

将深市 tick 的开盘集合竞价 `09:15:00–09:25:00` 聚成每日每票一行，并用 11:30 前最后一张 `cum_volume` 做开盘撮合占比。供 `availability=morning` 因子在 11:30 后使用。T 日文件使用 T 日数据，不做 T-1 移位。

与 `tick_morning_v1` 的差别：v1 是 09:30–11:30 连续竞价五档网格；本批是集合竞价指示盘口，**不做 3 秒前值填充**，只用已发布 tick。

## 输入


| 优先级 | 路径                                                 | 用途                        |
| --- | -------------------------------------------------- | ------------------------- |
| 1   | `data/raw_data/tick/fea/sz_morning_{YYYYMMDD}.fea` | 11:30 后实时早盘面板（须含 09:15 起） |
| 2   | `data/raw_data/tick/fea/sz_daily_{YYYYMMDD}.fea`   | 历史回填                      |


输入 schema 与 v1 相同：`symbol`、`created_at`、`open/high/low/price`、`cum_volume/cum_amount`、`last_volume/last_amount` 及五档 `a1..a5`、`b1..b5`、相应 `*_v`。不使用 `trade_type`。

历史只有 `sz_daily_*.fea` 时可因果重建；日面板 15:00 才完整，不能据此声称实盘 11:30 可用。`auc_open_vol_share_am` 必须等到 11:30。

## 竞价编码

09:25 前：`a1=b1` 为虚拟开盘价，`a1_v=b1_v` 为虚拟撮合量 `M`，未匹配买/卖在 `b2_v`/`a2_v`（互斥）。`price` 与 `last_volume` 在 09:25 前为 0。

主板 / 中小板 09:25 是真实开盘成交：`price` + `last_volume`，盘口变成价差。创业板 09:25 往往仍是指示盘口：`price=0`、`last_volume=0`、`a1=b1`、`a1_v` 为虚拟撮合量。开盘字段只取 `09:25:00 ≤ created_at < 09:30:00` 的第一张，**不用 09:30 连续竞价成交价**。


| 时点     | 定义                                                                                                                                                                            |
| ------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| lock   | 第一张 `created_at ≥ 09:20:00`，`M_lock=a1_v`，`P_lock=a1`                                                                                                                         |
| open   | 第一张 `09:25:00 ≤ created_at < 09:30:00`。若 `price>0` 且 `last_volume>0`：`P_open=price`，`M_open=last_volume`（主板/中小板）。否则若仍为指示盘口：`P_open=a1`，`M_open=a1_v`，未匹配仍用 `b2_v`/`a2_v`（创业板） |
| `V_am` | `created_at ≤ 11:30:00` 最后一张 `cum_volume`                                                                                                                                     |


09:20 前可撤：`ΔM<0` 记撤单，价变用于区分撤买/撤卖。09:20 后不可撤：`ΔM≤0` 丢掉。加单/撤单归属见 `meta/field_catalog.json`。09:15–09:20 的 rate 分母为 `M_lock`；09:20–09:25 为 `M_open`。卡秒/开盘前字段为倒数第二张与最后一张两跳之和。有效相邻对少于 3（卡秒两跳少于 2）或分母非正则 `NaN`。

## 输出

```text
data/fields/tick_morning_v2/
├── README.md
├── scripts/
│   ├── field_defs.py
│   └── compute_tick_morning_fields.py
├── meta/
│   ├── field_catalog.json
│   └── feature_list.json
└── morning/{YYYYMMDD}.fea
```

每个输出文件包含 `code`（如 `szse.000001`）和 26 个字段。


| 类别             | 字段                                                                                                                |
| -------------- | ----------------------------------------------------------------------------------------------------------------- |
| 09:15–09:20 价格 | `auc_px_ret_pre20`, `auc_px_range_pre20`, `auc_px_rev_up`, `auc_px_rev_dn`, `auc_px_jump_std`, `auc_px_jump_lock` |
| 09:15–09:20 买  | `auc_bid_add_rate_pre20`, `auc_bid_cnl_rate_pre20`, `auc_bid_net_rate_pre20`                                      |
| 09:15–09:20 卖  | `auc_ask_add_rate_pre20`, `auc_ask_cnl_rate_pre20`, `auc_ask_net_rate_pre20`                                      |
| 锁定前两跳撤单        | `auc_bid_cnl_rate_lock`, `auc_ask_cnl_rate_lock`                                                                  |
| 09:20–09:25 价格 | `auc_px_ret_2025`, `auc_px_rev_up_2025`, `auc_px_rev_dn_2025`, `auc_px_jump_open`                                 |
| 09:20–09:25 加单 | `auc_bid_add_rate_2025`, `auc_ask_add_rate_2025`, `auc_add_imb_2025`                                              |
| 未匹配            | `auc_unmatch_imb_2025`                                                                                            |
| 开盘前两跳加单        | `auc_bid_add_rate_open`, `auc_ask_add_rate_open`, `auc_add_imb_open`                                              |
| 开盘占上午          | `auc_open_vol_share_am`                                                                                           |


字段不使用跨日价格，全部未复权。这不是交易所官方撤单；同一间隔先挂后撤会对冲。

## 计算

```bash
python3 /home/wzw/Quant/data/fields/tick_morning_v2/scripts/compute_tick_morning_fields.py \
  --start 2021-01-01 \
  --overwrite

python3 /home/wzw/Quant/data/fields/tick_morning_v2/scripts/compute_tick_morning_fields.py \
  --date 2026-09-01 \
  --overwrite
```

测试：

```bash
python3 -m pytest tests/test_tick_morning_v2_fields.py
```

