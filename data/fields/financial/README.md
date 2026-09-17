# financial 字段

深市 A 股财务日频字段，按批次放在 `daily_v*` 下。因子元数据 `field_batch` 写 `financial/daily_v1`；求值器读 `fields/<field_batch>/<availability>/{源日}.fea`。

字段层日期一律是**源日**，不做执行日移位。因子库 `daily`：源日 T → 下一交易日。T 日字段可以使用 T 日已公告的财报（收盘后入库）。

```text
data/fields/financial/
├── README.md
├── scripts/
│   └── update_fields.py
└── daily_v1/                 # 39 列；三表 type=1/2 + 股本 + 1d 收盘
    ├── field_defs.py
    ├── compute_daily_fields.py
    ├── meta/
    └── daily/{YYYYMMDD}.fea
```

## 日更

`--date` 是**源日**。须先有当天 `1d/fea/sz_daily_{T}.fea` 和 Layer 0 财务 parquet。

```bash
cd /home/wzw/Quant

python3 /home/wzw/Quant/data/fields/financial/scripts/update_fields.py \
  --date 2026-04-30 \
  --overwrite
```

`update_fields.py` 扫描 `daily_v*` 下的 `compute_*_fields.py`。没有 `--date` / `--start` 会直接退出，避免误跑全历史。

| 参数 | 含义 |
| --- | --- |
| `--date` | 单源日 `YYYYMMDD` 或 `YYYY-MM-DD` |
| `--start` / `--end` | 区间回补（交易日，对齐全 1d 文件） |
| `--skip-existing` | 已有 fea 则跳过 |
| `--overwrite` | 覆盖已有 fea |
| `--panel daily_v1` | 只跑一批 |
| `--symbols` | 冒烟：`000001.SZ,000333.SZ` |

单批也可直接调计算脚本：

```bash
python3 /home/wzw/Quant/data/fields/financial/daily_v1/compute_daily_fields.py \
  --date 2026-04-30 --overwrite
```

字段算完后再更新因子库（daily 会在因子侧做源日 → 下一交易日对齐）：

```bash
python3 -m factor_library.update_daily_values --date 2026-04-30
```

## 输入

| 来源 | 路径 | 用途 |
| --- | --- | --- |
| 利润表 / 资产负债 / 现金流 | `raw_data/financial/fea/{income,balance_sheet,cash_flow}/*.parquet` | type=1 YTD、type=2 单季 |
| 股本 | `raw_data/financial/fea/equity_structure/*.parquet` | `TOT_SHARE` 万股，按 `CHANGE_DATE` |
| 1d | `raw_data/1d/fea/sz_daily_{T}.fea` | 未复权 `close`，股票集合 |

## 列集合

**daily_v1（39）**

盈利水平：`f_rev_sq` `f_rev_ttm` `f_np_parent_sq` `f_np_parent_ttm` `f_np_deducted_sq` `f_np_deducted_ttm` `f_eps_sq` `f_eps_ttm` `f_ebit_sq` `f_ebit_ttm`

增速：`f_*_ttm_yoy`（5）`f_*_sq_yoy`（5）`f_*_sq_qoq`（5）

估值：`f_mkt_cap` `f_pe_ttm` `f_pb` `f_roe_ttm`

现金流：`f_cfo_sq` `f_cfo_ttm` `f_fcf_sq` `f_fcf_ttm` 及对应 yoy/qoq

公式见 `daily_v1/README.md` 与 `meta/field_catalog.json`。

## 测试

```bash
python3 -m pytest tests/test_financial_daily_fields.py
```
