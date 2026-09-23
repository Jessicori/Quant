# financial/daily_v1 — 财务日频比率字段

把 Layer 0 事件表（利润表 / 资产负债表 / 现金流 / 股本）按**实际公告日**落到每个源日每股一行，再配当天未复权收盘，做成无量纲比率，供 `availability=daily` 的因子使用。

36 列一次写出：比率 + 市值分母 + 2 个公告时钟 + 3 个行业列（申万一级归属 + 行业指数 EP/BP）。货币原值只进除法，不落盘。预告、快报不用。回补默认从 2019-01-01 起（`DEFAULT_START`）。

## 日期语义（重要）

文件名中的日期 **T 是源日**：`daily/T.fea` 用 **`ACTUAL_ANN_DATE ≤ T`** 已公告的报表 + T 日 1d 收盘。

- 公告日 D 之前（不含 D）的每一天，字段持上一份已公告报告的值（前值填充）。
- 同一 `(code, 报告期)` 有多行（更正/补充）时，取 `actual ≤ T` 里 `actual` 最大的一行；晚公告的更正只在其自身公告日后生效，不回改历史。
- 三表各按各自公告日 as-of；TTM / 同比的每个历史分量也逐一 as-of。
- **本批次不做执行日移位**。因子入库 `availability=daily` 把源日 T 对齐到下一交易日。

## 输入

| 来源 | 路径 | 用途 |
| --- | --- | --- |
| 三表 | `data/raw_data/financial/fea/{income,balance_sheet,cash_flow}/{code}.parquet` | type=1 累计、type=2 单季 |
| 股本 | `data/raw_data/financial/fea/equity_structure/{code}.parquet` | `TOT_SHARE` 万股 |
| 1d | `data/raw_data/1d/fea/sz_daily_{YYYYMMDD}.fea` | 未复权 close、当日股票集合 |
| 行业 | `data/raw_data/industry/fea/weight/{YYYYMMDD}.parquet` | 申万一级成分权重，个股→一级归属（双行业取权重大者） |
| 行业 | `data/raw_data/industry/fea/daily/{YYYYMMDD}.parquet` | 一级指数 `PE`/`PB`，取倒数得行业 EP/BP |

代码：财务 `000001.SZ` → 字段 `szse.000001`（与 5m/tick 一致）。

## 输出

```text
data/fields/financial/daily_v1/
├── README.md
├── field_defs.py
├── compute_daily_fields.py
├── meta/
│   ├── field_catalog.json      # 每个字段公式
│   └── feature_list.json
└── daily/{YYYYMMDD}.fea
```

每个输出文件一列 `code` 加 36 个字段。因子元数据 `field_batch` 写 `financial/daily_v1`。

## 口径

- type=1：当年 1 月 1 日 → 报告期末累计（YTD）；资产负债表为时点。
- 单季 `sq`：Q1 = YTD；其余季 = 本期 YTD − 上一季 YTD，有 type=2 单季则覆盖；扣非无 type=2，只用差分。
- **真 TTM（年报恒等式）**：
  - 报告期 = 1231：`TTM = YTD(P)`（年报累计即四季之和，中间单季可缺）。
  - 其余季：`TTM = YTD(P) + YTD(上年1231) − YTD(上年同期)`；三项都有则用。
  - 上式缺失再退回连续四个单季之和；仍缺为 NaN。
  - **不用**半年报×2 / 代理 TTM。
- `g(a,b) = (a − b) / |b|`；基期为负照常，例 −10→−5 得 +50%。
- 市值 `M = 未复权 close × 股本万股 × 10000`，股本按 `CHANGE_DATE ≤ T`；`M ≤ 0` 时所有除以市值的字段 NaN。
- 有息负债 `IBD = nansum(短期借款, 应付短债, 长期借款, 应付债券, 一年内到期非流动负债)`，全空为 NaN，只在 `COMP_TYPE_CODE=1` 一般工商业用。

## 字段一览（36）

| 类 | 字段 |
| --- | --- |
| 估值收益率 | `f_mkt_cap` `f_ep` `f_bp` `f_sp` `f_cfp` `f_fcfp` |
| 盈利能力 | `f_roe` `f_roa` `f_gpm` `f_gpoa` `f_ato` |
| 盈余质量 | `f_acc` |
| 成长 TTM 同比 | `f_rev_yoy` `f_np_yoy` `f_np_ded_yoy` `f_cfo_yoy` |
| 成长 单季同比 | `f_rev_sq_yoy` `f_np_sq_yoy` `f_np_ded_sq_yoy` `f_cfo_sq_yoy` |
| 成长 单季环比 | `f_rev_sq_qoq` `f_np_sq_qoq` `f_np_ded_sq_qoq` `f_cfo_sq_qoq` |
| 业绩超预期 | `f_sue` |
| 杠杆 | `f_da` `f_blev` `f_mlev` |
| 投资 / 股本 | `f_asset_yoy` `f_capex_yoy` `f_share_yoy` |
| 公告时钟 | `f_days_since_ann` `f_days_since_report` |
| 行业（申万一级） | `f_ind_code` `f_ind_ep` `f_ind_bp` |

行业三列：`f_ind_code` 是一级归属（分组键，不参与数值运算），`f_ind_ep=1/行业PE`、`f_ind_bp=1/行业PB` 为指数聚合口径。因子层可直接做 `f_ep − f_ind_ep`（相对行业估值），或用 `f_ind_code` 对任意字段做行业内中位数残差（一般行业中性化）。

每个字段的完整公式、空值规则见 `meta/field_catalog.json`。

## 计算

```bash
# 单源日（冒烟）
python3 /home/wzw/Quant/data/fields/financial/daily_v1/compute_daily_fields.py \
  --date 2026-04-30 --overwrite --symbols 000001.SZ,000333.SZ

# 通过日更入口（会做因子库对齐）
python3 /home/wzw/Quant/data/fields/financial/scripts/update_fields.py \
  --date 2026-04-30 --overwrite
```

测试：

```bash
python3 -m pytest tests/test_financial_daily_fields.py
```
