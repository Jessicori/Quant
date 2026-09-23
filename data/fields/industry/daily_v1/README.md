# industry/daily_v1 — 行业日频字段

把 Layer 0 申万 2021 一级行业日 K 和成分权重，映射成每个源日每股一行，供 `availability=daily` 的因子使用。

21 列一次写出。20 列是行业指数量价广播到成分股；只有 `ind_amt_vs_w` 在同一行业内因个股成交额/权重而不同。

## 日期语义（重要）

文件名中的日期 **T 是源日**：`daily/T.fea` 用的是 **T 日行业日 K + T 日权重 + T 日 1d 截面**。**本批次不做执行日移位**。

因子入库时 `availability=daily` 把源日 T 对齐到下一交易日。

## 输入

| 来源 | 路径 | 用途 |
| --- | --- | --- |
| 行业日 K | `data/raw_data/industry/fea/daily/{YYYYMMDD}.parquet` | 31 个 `.SI` 的 OHLCV / AMOUNT / A_FLOAT_CAP |
| 权重 | `data/raw_data/industry/fea/weight/{YYYYMMDD}.parquet` | `CON_CODE` → `INDEX_CODE` + `WEIGHT` |
| 1d | `data/raw_data/1d/fea/sz_daily_{YYYYMMDD}.fea` | 深市股票集合、个股 `amount` |

代码：权重 `000001.SZ` → 字段 `szse.000001`。只输出深市；沪市成分只参与官方指数，不出现在 fea 里。

## 输出

```text
data/fields/industry/daily_v1/
├── README.md
├── field_defs.py
├── compute_daily_fields.py
├── meta/
│   ├── field_catalog.json
│   └── feature_list.json
└── daily/{YYYYMMDD}.fea
```

每个输出文件一列 `code` 加 21 个字段。行 = 当天 1d 深市截面（无行业标签的股票字段为 NaN）。

## 口径

- 先在 31 条指数序列上算完，再用 **当天** 归属映射。回看不要映射后再 `Mean`。
- 回看 \(n=1\)：当天 K 缺失 → NaN。
- 回看 \(n>1\)：窗口内缺天跳过，用剩余有限样本；均值至少 1 个，标准差至少 2 个，相关至少 3 对。
- \(n\) 日动量：\(C_T/C_{T-n}-1\)；\(C_T\) 必须有；起点缺失则取 `[T-n,T-1]` 内最早的有限收盘。
- 双行业：`WEIGHT` 最大；完全相同则 `INDEX_CODE` 字典序更大。
- `WEIGHT` 是百分数（行业加总约 100），`ind_amt_vs_w` 里除以 100。
- 换手：`AMOUNT` 元 / (`A_FLOAT_CAP` 万元 × 10000)。
- 相对强弱：31 行业等权，不用市值加权。有限行业数 < 5 → 当天该档 RS 为 NaN。
- 不重算指数 OHLCV；用官方日 K。
- 不要对 `20260721` 再回补覆盖 Layer 0 权重。

## 字段一览

### 板块动量

| 字段 | 公式 |
| --- | --- |
| `ind_ret_1d` | `CLOSE/PRE_CLOSE-1` |
| `ind_ret_5d` / `ind_ret_20d` / `ind_ret_60d` | `CLOSE_T/CLOSE_{T*}-1` |

### 板块相对强弱

| 字段 | 公式 |
| --- | --- |
| `ind_rs_1d` / `_5d` / `_20d` | 对应动量 − 当天有限行业等权均值 |

### 板块 K 线

| 字段 | 公式 |
| --- | --- |
| `ind_kmid` | `(CLOSE-OPEN)/OPEN` |
| `ind_klen` | `(HIGH-LOW)/OPEN` |
| `ind_gap` | `OPEN/PRE_CLOSE-1` |

### 板块量能

| 字段 | 公式 |
| --- | --- |
| `ind_turn` | `AMOUNT/(A_FLOAT_CAP*10000)` |
| `ind_amt_ratio_3/5/20` | `AMOUNT_T/Mean(AMOUNT,n)`（含当天） |

### 板块波动

| 字段 | 公式 |
| --- | --- |
| `ind_range` | `(HIGH-LOW)/PRE_CLOSE` |
| `ind_ret_std_3/5/20` | `Std(ind_ret_1d,n)`，ddof=1 |

### 板块价量

| 字段 | 公式 |
| --- | --- |
| `ind_pv` | `ind_ret_1d * zscore_cs(AMOUNT)` |
| `ind_corr_pv_20` | 该行业近 20 日 `(ret, AMOUNT)` Pearson |

### 行业内相对活跃

| 字段 | 公式 |
| --- | --- |
| `ind_amt_vs_w` | `个股amount/行业AMOUNT - WEIGHT/100` |

## 计算

```bash
python3 /home/wzw/Quant/data/fields/industry/scripts/update_fields.py \
  --date 2026-09-18 --overwrite

python3 /home/wzw/Quant/data/fields/industry/daily_v1/compute_daily_fields.py \
  --date 2026-09-18 --overwrite --symbols 000001.SZ,000333.SZ
```

测试：

```bash
python3 -m pytest tests/test_industry_daily_fields.py
```
