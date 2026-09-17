# financial/daily_v1 — 财务日频字段

把 Layer 0 事件表（利润表 / 资产负债表 / 现金流 / 股本）按公告日落到每个源日每股一行，再配当天未复权收盘，供 `availability=daily` 的因子使用。

39 列一次写出。预告、快报、YTD 原值、vendor `FREE_CASH_FLOW` 不落盘。

## 日期语义（重要）

文件名中的日期 **T 是源日**：`daily/T.fea` 用的是 **T 日收盘后已公告** 的财务报表 + T 日 1d 收盘。**本批次不做执行日移位**。

季报公告日为 T、收盘后入库，则 T 日字段可以用当天这份报告。因子入库时 `availability=daily` 把源日 T 对齐到下一交易日。

## 输入

| 来源 | 路径 | 用途 |
| --- | --- | --- |
| 三表 | `data/raw_data/financial/fea/{income,balance_sheet,cash_flow}/{code}.parquet` | type=1 累计、type=2 单季 |
| 股本 | `data/raw_data/financial/fea/equity_structure/{code}.parquet` | `TOT_SHARE` 万股 |
| 1d | `data/raw_data/1d/fea/sz_daily_{YYYYMMDD}.fea` | 未复权 close、当日股票集合 |

代码：财务 `000001.SZ` → 字段 `szse.000001`（与 5m/tick 一致）。

## 输出

```text
data/fields/financial/daily_v1/
├── README.md
├── field_defs.py
├── compute_daily_fields.py
├── meta/
│   ├── field_catalog.json
│   └── feature_list.json
└── daily/{YYYYMMDD}.fea
```

每个输出文件一列 `code` 加下面 39 个字段。因子元数据 `field_batch` 写 `financial/daily_v1`。

## 口径

- type=1：当年 1 月 1 日 → 报告期末累计（YTD）；资产负债表为时点。
- type=2：单季 = 本期 type=1 − 上一季 type=1。扣非 / EBIT 无 type=2，用 type=1 差分。
- 单季 `sq`：有 type=2 用 type=2，否则 type=1 差分。
- 真 TTM：报告期连续四季单季之和。缺一季不算真 TTM。
- 代理 TTM（仅真 TTM 没有时）：源日 0101–0630 用去年年报 type=1；0701–1231 用当年中报 type=1 × 2；中报未公告则仍用去年年报。
- 同比只打在真 TTM / 真单季上。环比只打单季。
- 简易 FCF = 经营现金流 − 购建长期资产现金，不用 `FREE_CASH_FLOW`。
- 市值 = 未复权收盘 × 股本万股 × 10000。股本按 `CHANGE_DATE ≤ T`。

## 字段一览

### 盈利水平

| 字段 | 公式 | 含义 |
| --- | --- | --- |
| `f_rev_sq` | `sq(TOT_OPERA_REV)`，空则 `OPERA_REV` | 单季营业总收入 |
| `f_rev_ttm` | 真 TTM，否则代理 | 近 12 个月营收 |
| `f_np_parent_sq` / `f_np_parent_ttm` | `sq(NET_PRO_EXCL_MIN_INT_INC)` | 归母净利润 |
| `f_np_deducted_sq` / `f_np_deducted_ttm` | type=1 `NET_PRO_AFTER_DED_NR_GL` 差分 | 扣非归母 |
| `f_eps_sq` / `f_eps_ttm` | `BASIC_EPS` | 基本 EPS |
| `f_ebit_sq` / `f_ebit_ttm` | type=1 `EBIT` 差分 | EBIT；银行常空 |

### 增速

`yoy = (本期 − 去年同期) / \|去年同期\|`  
`qoq` 基期：0331→去年1231，0630→同年0331，0930→同年0630，1231→同年0930。

TTM 同比 5 列、单季同比 5 列、单季环比 5 列。现金流同样 6 列增速。

### 估值

| 字段 | 公式 |
| --- | --- |
| `f_mkt_cap` | `close × TOT_SHARE × 10000` |
| `f_pe_ttm` | `f_mkt_cap / f_np_parent_ttm`（分母 ≤ 0 为 NaN） |
| `f_pb` | `f_mkt_cap / 最新归母权益` |
| `f_roe_ttm` | `f_np_parent_ttm / ((权益_P + 权益_{P−1y}) / 2)` |

### 现金流

| 字段 | 公式 |
| --- | --- |
| `f_cfo_sq` / `f_cfo_ttm` | `NET_CASH_FLOWS_OPERA_ACT` |
| `f_fcf_sq` / `f_fcf_ttm` | `CFO − CASH_PAID_PUR_CONST_FIOLTA` |

## 计算

```bash
python3 /home/wzw/Quant/data/fields/financial/scripts/update_fields.py \
  --date 2026-04-30 --overwrite

python3 /home/wzw/Quant/data/fields/financial/daily_v1/compute_daily_fields.py \
  --date 2026-04-30 --overwrite --symbols 000001.SZ,000333.SZ
```

测试：

```bash
python3 -m pytest tests/test_financial_daily_fields.py
```
