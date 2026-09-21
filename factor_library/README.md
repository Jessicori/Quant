# 因子时序与防泄漏规则

`factor_library` 中因子值表的 `date` 始终表示**执行日**，即与
`label_1` 对齐、可以据此在当天交易的日期；不额外存储数据来源日期，
避免扩大值表。

## label_1

对执行日 `D`：

- 入场：`D` 日 13:00（5 分钟数据中对应 13:05 bar 的 open）；
- 退出：`D+1` 日 09:30（5 分钟数据中对应首根 09:35 bar 的 open）。

因此 `label_1[D]` 是从 `D` 日入场至下一交易日早盘退出的收益。

## 因子可用性


| 属性        | 存储 date | 可使用的数据                        | 交易时点        |
| --------- | ------- | ----------------------------- | ----------- |
| `daily`   | 执行日 `D` | 前一交易日 `D-1` 的完整日线数据（截至 15:00） | `D` 日 13:00 |
| `morning` | 执行日 `D` | `D` 日早盘数据，截止 11:30            | `D` 日 13:00 |


`daily` 的计算结果会在计算阶段按交易日历后移一个交易日：用 `D-1`
数据计算的值写为 `date=D`。`morning` 不移位，使用执行日当天的早盘
字段并写为 `date=D`。

这里的“后移”是按可用交易日映射，而不是自然日加一天；周末和节假日会
自动跳过。以 pandas 时间升序表示时，它等价于将源值按股票 `shift(1)`
配到下一执行日，而不是 `shift(-1)`。

## 计算与校验

因子表达式计算统一禁止未来时间引用（`max_future_days=0`）。随后按
`availability` 对输出日期对齐：

1. `daily`：源日必须是执行日的上一可用交易日；
2. `morning`：源日必须等于执行日；
3. 验证指标和下游模型均以值表的执行日 `date` 与 `label_1` 合并。

`morning` 的 11:30 截止由上游 `morning/` 字段或
`sz_morning_*.fea` 原始聚合文件保证。因子库会只读取该类数据，但上游
生成任务也必须保持这一数据截止约束。

## 常用指令

以下命令均从项目根目录执行：

```bash
cd /home/wzw/Quant
export PYTHONPATH=/home/wzw/Quant:/home/wzw/Quant/fresearch/alphagen
```



### 1. 更新未复权日线的累计后复权因子

因子元数据使用 `raw_data=1d` 时，计算前会自动读取
`data/raw_data/adj_factor/fea/` 下的复权因子日面板。应先在日线数据落盘后
更新该数据。

```bash
# 历史回补
python3 scripts/bs_sz_adj_factor.py \
  --start 2021-01-01 \
  --end 2026-08-14

# 日终增量更新（Baostock 发布复权因子后执行）
python3 scripts/bs_sz_adj_factor.py \
  --date "$(date +%F)"
```



### 2. 验证临时因子

候选目录必须包含 `metadata.json`，其中的 `validation_config` 定义验证区间。
默认会写入因子值、日/月指标、验证报告和三张验证图到候选目录。

不传 `--metadata` 时，脚本扫描 `factor_library/tmp/` 下的数字目录，排除示例
因子 `000`，并从 `001` 起按编号顺序验证。已有完整 `validation_report.json`
和 `validation_values.fea` 的候选会跳过；单个候选失败不会中断后续候选。
换标签复验时用 `--force` 忽略已有报告，`--output-subdir h21` 写到
`tmp/001/h21/`，根目录的一日 `label_2` 报告保留。报告里有 `monthly_mean_rank_ic`。

```bash
# 批量验证 tmp/001+（已有验证结果则跳过）
python3 -m factor_library.validate_candidate

# 只生成指标和验证报告，不生成图片
python3 -m factor_library.validate_candidate --no-plots

# 验证单个临时因子
python3 -m factor_library.validate_candidate \
  --metadata factor_library/tmp/001/metadata.json

# 换 H 日标签复验，产物写到子目录
python3 -m factor_library.validate_candidate \
  --label-path /home/wzw/Quant/label/label_2_h21.fea \
  --force --output-subdir h21 \
  --summary-path factor_library/tmp/validate_h21_summary.json
```

后台执行：

```bash
nohup python3 -u -m factor_library.validate_candidate \
  > factor_library/tmp/validate_batch.log 2>&1 &
```

批次结果写入：

```text
factor_library/tmp/validate_batch_summary.json
```

验证产物：

```text
factor_library/tmp/{candidate}/
├── validation_values.fea
├── daily_metrics.csv
├── monthly_metrics.csv
├── validation_report.json
├── monthly_ic_icir.png
├── decile_returns.png
└── top10_backtest.png
```



### 3. 入库单个已验证候选

该命令会检查候选元数据和验证报告，复用验证区间值并补算区间外的因子值，
然后将候选提升为 `factorZoo` 中的正式因子。

```bash
python3 -m factor_library.ingest_candidate \
  factor_library/tmp/001 \
  --calc-start 2021-01-01 \
  --calc-end 2026-08-14
```

不传 `--calc-end` 时，脚本会自动使用 `data/raw_data/1d/fea/` 中最新的已落盘
日线日期。

### 4. 顺序批量入库全部临时因子

不传候选目录时，脚本会扫描 `factor_library/tmp/` 下的数字目录，排除示例
因子 `000`，并从 `001` 起按编号顺序入库。已在 registry 中存在的候选会跳过；
单个候选失败不会中断后续候选。

```bash
# 前台执行
python3 -m factor_library.ingest_candidate

# 后台执行
nohup python3 -u -m factor_library.ingest_candidate \
  > factor_library/tmp/ingest_batch.log 2>&1 &
```

批次结果写入：

```text
factor_library/tmp/ingest_batch_summary.json
```

可用以下命令查看状态：

```bash
tail -f factor_library/tmp/ingest_batch.log
python3 -m json.tool factor_library/tmp/ingest_batch_summary.json
```



### 5. 历史完整性审计

扫描全部（或筛选后的）`active` 正式因子。必须传入 `--start` 作为审计起始日；
脚本会报告每个因子实际首个有值日期（`first_present_date`），并列出
`[start, end]` 内整日缺失的交易日。某日若该因子对所有股票都没有有限因子值，
即视为遗漏；仅部分股票缺失不算整日遗漏。

默认审计终点是库中已有因子值的最晚执行日；可用 `--end` 覆盖。

```bash
python3 -m factor_library.audit_completeness --start 2021-01-01

python3 -m factor_library.audit_completeness \
  --start 2021-01-01 \
  --end 2026-08-21 \
  --availability morning

python3 -m factor_library.audit_completeness \
  --start 2021-01-01 \
  --factor-id FL000001 \
  --report-path /tmp/completeness.json
```

报告默认写入：

```text
factor_library/factorZoo/audit_reports/completeness_latest.json
```

漏掉的交易日可用 `update_daily_values --date <T>` 逐日回补。

### 6. 更新正式因子的单日值

该脚本只更新传入的执行交易日，不对历史数据做完整性审计。它遍历所有
`active` 正式因子：

- `daily` 因子只读取交易日历中 `T-1` 的完整日线；`T-1` 的所需 raw/field
文件或复权因子缺失时，报告并跳过该因子；
- `morning` 因子只读取 `T` 日早盘 raw/field 数据；缺失时报告并跳过；
- 该因子当前版本在 `T` 日已有值时直接跳过，不重复写入；
- 结果写入增量目录，并用当天已落盘的 `(date, code)` 并入索引（不扫描全历史）；
索引文件缺失且当天已有值时回退全量重建。逐因子报告写入：
  ```text
  factor_library/factorZoo/update_reports/{YYYYMMDD}.json
  ```

```bash
# T 必须是 label/meta/trade_calendar.json 中的交易日
python3 -m factor_library.update_daily_values \
  --date 2026-09-01

# 指定自定义数据根或报告位置
python3 -m factor_library.update_daily_values \
  --date 2026-08-14 \
  --raw-root /home/wzw/Quant/data/raw_data \
  --report-path /tmp/factor_update_20260814.json
```



### 7. 合并每日增量到 values 基线

日更结果先写在 `factorZoo/updates/`；读取时会自动与 `values/` 合并。
需要整理磁盘或加快全量读取时，可把增量并回各因子的 base parquet，并删除
已合并的增量文件：

```bash
# 合并 daily + morning 全部增量
python3 -m factor_library.compact_updates

# 只合并某一类
python3 -m factor_library.compact_updates --availability daily
python3 -m factor_library.compact_updates --availability morning
```



### 8. 运行因子库测试

```bash
python3 -m pytest \
  tests/test_validate_candidate.py \
  tests/test_update_daily_values.py \
  tests/test_audit_completeness.py
```

