# tick 字段

未复权 tick 聚合字段，按批次放在 `morning_v*` / `daily_v*` 下。因子元数据 `field_batch` 写 `tick/morning_v1` 或 `tick/daily_v1`；求值器读 `fields/<field_batch>/<availability>/{源日}.fea`。

字段层日期一律是**源日**，不做执行日移位。因子库：morning 源日 T → 执行日 T；daily 源日 T → 下一交易日。

```text
data/fields/tick/
├── README.md
├── scripts/
│   └── update_fields.py
├── morning_v1/               # 26 个 ob_* + 7 个 auc_*，同一 fea
│   ├── field_defs.py
│   ├── compute_morning_fields.py
│   ├── meta/
│   └── morning/{YYYYMMDD}.fea
└── daily_v1/                 # 13 个 obd_* + 3 个 cac_*，同一 fea
    ├── field_defs.py
    ├── compute_daily_fields.py
    ├── meta/
    └── daily/{YYYYMMDD}.fea
```

早盘连续竞价与开盘集合竞价在 `morning_v1` 同一文件（都是 11:30 后可用）；全日盘口仍单独 `daily_v1`，不与 morning 合并。

## 日更

`--date` 是**源日**。实时 11:30 优先 `sz_morning_*`；历史回补用 `sz_daily_*`。

```bash
cd /home/wzw/Quant

# 中午：只更 morning
python3 /home/wzw/Quant/data/fields/tick/scripts/update_fields.py \
  --panel morning_v1 \
  --date 20260903 \
  --overwrite

# 收盘后：已有面板一起更
python3 /home/wzw/Quant/data/fields/tick/scripts/update_fields.py \
  --date 20260904 \
  --overwrite

# 只更 daily
python3 /home/wzw/Quant/data/fields/tick/scripts/update_fields.py \
  --panel daily_v1 \
  --date 20260904 \
  --overwrite
```

`update_fields.py` 扫描 `morning_v*`、`daily_v*` 批次根目录下的 `compute_*_fields.py`；没有计算脚本的空批次会跳过。

历史回补：

```bash
python3 /home/wzw/Quant/data/fields/tick/scripts/update_fields.py --skip-existing
```

单批也可直接调计算脚本：

```bash
python3 /home/wzw/Quant/data/fields/tick/morning_v1/compute_morning_fields.py \
  --date 2026-09-04 --overwrite
```

字段算完后再更新因子库（daily 会在因子侧做源日 → 下一交易日对齐）：

```bash
python3 -m factor_library.update_daily_values --date 2026-09-04
```

## 输入

| 面板 | tick 原始 | 说明 |
|------|-----------|------|
| morning | 优先 `sz_morning_{T}.fea`，否则 `sz_daily_{T}.fea` 切 09:15–11:30 | 竞价须含 09:15；连续竞价 09:30–11:30 |
| daily | 仅 `sz_daily_{T}.fea` | 连续竞价到 14:57；收盘集合 14:57–15:00 |

## 测试

```bash
python3 -m pytest tests/test_tick_morning_v1_fields.py tests/test_tick_daily_fields.py
```
