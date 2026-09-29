# financial 字段

深市 A 股财务日频字段，按批次放在 `daily_v*` 下。因子元数据 `field_batch` 写 `financial/daily_v1`；求值器读 `fields/<field_batch>/<availability>/{源日}.fea`。

字段层日期一律是**源日**，不做执行日移位。因子库 `daily`：源日 T → 下一交易日。T 日字段可以使用 T 日已公告的财报（收盘后入库）。

```text
data/fields/financial/
├── README.md
├── scripts/
│   └── update_fields.py
├── daily_v1/                 # 36 列；三表 type=1/2 + 股本 + 1d 收盘
│   ├── field_defs.py
│   ├── compute_daily_fields.py
│   ├── meta/
│   └── daily/{YYYYMMDD}.fea
└── daily_v2/                 # 14 列扩展比率，不改 v1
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
  --date 2026-09-30 \
  --overwrite
```

`update_fields.py` 扫描 `daily_v*` 下的 `compute_*_fields.py`。没有 `--date` / `--start` 会直接退出，避免误跑全历史。


| 参数                  | 含义                            |
| ------------------- | ----------------------------- |
| `--date`            | 单源日 `YYYYMMDD` 或 `YYYY-MM-DD` |
| `--start` / `--end` | 区间回补（交易日，对齐全 1d 文件）           |
| `--skip-existing`   | 已有 fea 则跳过                    |
| `--overwrite`       | 覆盖已有 fea                      |
| `--panel daily_v1`  | 只跑一批                          |
| `--symbols`         | 冒烟：`000001.SZ,000333.SZ`      |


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


| 来源               | 路径                                                                  | 用途                             |
| ---------------- | ------------------------------------------------------------------- | ------------------------------ |
| 利润表 / 资产负债 / 现金流 | `raw_data/financial/fea/{income,balance_sheet,cash_flow}/*.parquet` | type=1 YTD、type=2 单季           |
| 股本               | `raw_data/financial/fea/equity_structure/*.parquet`                 | `TOT_SHARE` 万股，按 `CHANGE_DATE` |
| 1d               | `raw_data/1d/fea/sz_daily_{T}.fea`                                  | 未复权 `close`，股票集合               |
| 行业               | `raw_data/industry/fea/{weight,daily}/{T}.parquet`                  | 申万一级成分权重 + 指数 `PE`/`PB`        |




## 列集合

**daily_v1（36，比率 + 行业）** —— 货币原值只进除法，不落盘。回补默认从 2019-01-01 起。

估值收益率：`f_mkt_cap` `f_ep` `f_bp` `f_sp` `f_cfp` `f_fcfp`

盈利能力：`f_roe` `f_roa` `f_gpm` `f_gpoa` `f_ato`

盈余质量：`f_acc`

成长：`f_{rev,np,np_ded,cfo}_yoy`（TTM 同比 4）`f_{rev,np,np_ded,cfo}_sq_yoy`（4）`f_{rev,np,np_ded,cfo}_sq_qoq`（4）

业绩超预期：`f_sue`

杠杆：`f_da` `f_blev` `f_mlev`

投资 / 股本：`f_asset_yoy` `f_capex_yoy` `f_share_yoy`

公告时钟：`f_days_since_ann` `f_days_since_report`

行业（申万一级）：`f_ind_code`（归属，分组键）`f_ind_ep`（1/行业PE）`f_ind_bp`（1/行业PB）

TTM 用年报恒等式，不用代理 TTM。行业列取自 `raw_data/industry`（个股映射一级、双行业取权重大者），支持因子层做相对行业 / 行业中性化。公式见 `daily_v1/README.md` 与 `meta/field_catalog.json`。

**daily_v2（14）** —— 销售净利率、ROE / 毛利率 / 资产周转的变化、毛利润同比、权益同比、资产负债率变化、有息负债率、扣非占比、单季同比加速度、营收 SUE、扣非 SUE、总资产增长波动。原始比率，不做市值中性。不重复 v1 的 `f_ato`、`f_fcfp`。公式见 `daily_v2/README.md`。

只更新 v2 时加上 `--panel daily_v2`。不带 `--panel` 会连 v1 一起跑。

## 测试

```bash
python3 -m pytest tests/test_financial_daily_fields.py tests/test_financial_daily_v2.py
```

