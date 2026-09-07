# tick/daily_v1 — 全日 Tick 字段（不复权）

把深市 tick 聚成每日每票一行，供 `availability=daily` 因子使用。T 日文件使用 T 日数据，不做执行日移位；因子入库时 `availability=daily` 再把源日 T 对齐到下一交易日。

本批次两块写进**同一个** fea：

- 连续竞价 `09:30:00–11:30:00 ∪ 13:00:00–14:57:00`（闭区间，含 14:57:00）：3 秒虚拟网格，13 个 `obd_*`
- 收盘集合竞价 `14:57:00–15:00:00`：只用已发布 tick，3 个 `cac_*`

`14:57` 之后的集合竞价指示盘口不进任何全天 `obd_*`。必须用 `sz_daily_*`，不用 `sz_morning_*`。

## 输入

| 路径 | 用途 |
|------|------|
| `data/raw_data/tick/fea/sz_daily_{YYYYMMDD}.fea` | 完整日面板 |

schema：`symbol`、`created_at`、`open/high/low/price`、`cum_volume/cum_amount`、`last_volume/last_amount` 及五档价量。不用 `trade_type`。日面板 15:00 才完整。

## 连续竞价网格

缺失 3 秒快照视为状态未变：价格/累计量/五档前值填充；`last_volume` / `last_amount` 补 0。原始 `NaN` 不以前值掩盖。首个有效快照之前不回填。**不跨午休填充。** 成交方向 13:00 重置。实现不把扩展网格落盘。

成交方向 `ŝ_k` 相对前一有效盘口自推断，不用 `trade_type`。无法判定则为 0。

`Mean` / `Std` 有效格 < 10 → NaN。挂撤仅在相邻两格十档价格都不变时估计；有效对 < 30 或分母过小 → NaN。

## 收盘集合竞价

不做 3 秒前填。指示盘口：`[14:57:00, 15:00:00)` 里第一张 `a1=b1>0` 且 `last_volume=0`。14:57:00 上「有成交、盘口为 0」的连续竞价尾笔不当作竞价起点。收盘成交：`[15:00:00, 15:01:00)` 第一张；`price` 与 `last_volume` 都 >0 则用成交，否则用指示 `a1`/`a1_v`。**禁止回落到 14:59。** 深市收盘竞价全程可撤，不做开盘那种锁定后丢 `ΔM≤0`。`V_day` = 15:00 的 `cum_volume`。

## 输出

```text
data/fields/tick/daily_v1/
├── README.md
├── field_defs.py
├── compute_daily_fields.py
├── meta/
└── daily/{YYYYMMDD}.fea
```

每个文件：`code` + 16 列。公式见 `meta/field_catalog.json`。因子 `field_batch` 写 `tick/daily_v1`。

**不落盘：** 旧全日窗到 15:00 的上下午差、午休、托压占比、时刻、成交流，以及未选用的竞价振幅/回落列。见 catalog `dropped`。

## 列集合（16）

**13 个 `obd_*`：** `obd_bbo_imb_tw` `obd_book5_imb_tw` `obd_book5_imb_std` `obd_book5_amt_imb_tw` `obd_bid_add_rate` `obd_ask_add_rate` `obd_bid_cancel_rate` `obd_ask_cancel_rate` `obd_rel_spread_close30`（14:30–14:57） `obd_quote_churn_close30`（14:30–14:57） `obd_ret_1445_1457` `obd_rv_1445_1457` `obd_vol_share_1445_1457`

**3 个 `cac_*`：** `cac_px_ret` `cac_unmatch_imb` `cac_vol_share`

## 计算

```bash
python3 /home/wzw/Quant/data/fields/tick/daily_v1/compute_daily_fields.py \
  --start 2021-01-01 \
  --skip-existing

python3 /home/wzw/Quant/data/fields/tick/scripts/update_fields.py \
  --panel daily_v1 --date 2026-09-04 --overwrite
```

测试：

```bash
python3 -m pytest tests/test_tick_daily_fields.py
```
