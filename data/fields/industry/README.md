# industry 字段

深市 A 股行业日频字段，按批次放在 `daily_v*` 下。因子元数据 `field_batch` 写 `industry/daily_v1`；求值器读 `fields/<field_batch>/<availability>/{源日}.fea`。

字段层日期一律是**源日**，不做执行日移位。因子库 `daily`：源日 T → 下一交易日。先在 31 个申万 2021 一级指数上算完（含回看），再用当天权重映射到深市个股。

```text
data/fields/industry/
├── README.md
├── scripts/
│   └── update_fields.py
└── daily_v1/                 # 21 列；31 个 L1 映射 + 1 个行业内字段
    ├── field_defs.py
    ├── compute_daily_fields.py
    ├── meta/
    └── daily/{YYYYMMDD}.fea
```

## 日更

`--date` 是**源日**。须先有当天行业 `daily` / `weight` parquet 和 `1d/fea/sz_daily_{T}.fea`。

```bash
cd /home/wzw/Quant

python3 /home/wzw/Quant/data/fields/industry/scripts/update_fields.py \
  --date 2026-09-18 \
  --overwrite
```

`update_fields.py` 扫描 `daily_v*` 下的 `compute_*_fields.py`。没有 `--date` / `--start` 会直接退出，避免误跑全历史。

| 参数 | 含义 |
| --- | --- |
| `--date` | 单源日 `YYYYMMDD` 或 `YYYY-MM-DD` |
| `--start` / `--end` | 区间回补（与 1d、行业 daily、weight 交集） |
| `--skip-existing` | 已有 fea 则跳过 |
| `--overwrite` | 覆盖已有 fea |
| `--panel daily_v1` | 只跑一批 |
| `--symbols` | 冒烟：`000001.SZ,000333.SZ` |

单批也可直接调计算脚本：

```bash
python3 /home/wzw/Quant/data/fields/industry/daily_v1/compute_daily_fields.py \
  --date 2026-09-18 --overwrite
```

历史回补：

```bash
python3 /home/wzw/Quant/data/fields/industry/scripts/update_fields.py \
  --start 2020-01-02 --skip-existing
```

字段算完后再更新因子库（daily 会在因子侧做源日 → 下一交易日对齐）：

```bash
python3 -m factor_library.update_daily_values --date 2026-09-18
```

## 输入

| 来源 | 路径 | 用途 |
| --- | --- | --- |
| 行业日 K | `raw_data/industry/fea/daily/{T}.parquet` | 31 个 L1 的 OHLCV / 成交额 / 流通市值 |
| 成分权重 | `raw_data/industry/fea/weight/{T}.parquet` | 个股归属；双行业取 max WEIGHT |
| 1d | `raw_data/1d/fea/sz_daily_{T}.fea` | 深市截面 + 个股成交额（`ind_amt_vs_w`） |

## 列集合

**daily_v1（21）**

动量：`ind_ret_1d` `ind_ret_5d` `ind_ret_20d` `ind_ret_60d`

相对强弱：`ind_rs_1d` `ind_rs_5d` `ind_rs_20d`

K 线：`ind_kmid` `ind_klen` `ind_gap`

量能：`ind_turn` `ind_amt_ratio_3` `ind_amt_ratio_5` `ind_amt_ratio_20`

波动：`ind_range` `ind_ret_std_3` `ind_ret_std_5` `ind_ret_std_20`

价量：`ind_pv` `ind_corr_pv_20`

行业内：`ind_amt_vs_w`（同行业各股不同）

公式见 `daily_v1/README.md` 与 `meta/field_catalog.json`。

## 测试

```bash
python3 -m pytest tests/test_industry_daily_fields.py
```
