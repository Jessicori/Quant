# raw_data（生产行情 / 财务）

深市 A 股行情与财务原始数据，字段与因子只读 `data/raw_data/`。星耀 `AmazingData` 与旧掘金/网盘落成同一套 fea 约定（`SZSE.000001`、未复权、相同列名），**星耀文件可直接覆盖旧文件**，字段脚本不用改路径或 schema。财务 Layer 0 是按股票的事件 parquet，代码保持 `000001.SZ`，字段见 [financial/README.md](financial/README.md)。

**切点 2026-09-01**：这一天起的日更全部走星耀。此前日期盘面上仍可能是掘金/网盘（见下表），后续用星耀**按段回补覆盖**，不要一次拉 2020–2026。


| 频率                   | 2026-08-31 及以前（当前盘面）                          | 2026-09-01 起 |
| -------------------- | --------------------------------------------- | ------------ |
| 1d / 5m / adj_factor | 已是星耀历史（20260701 日 K 曾用掘金拷贝补空）                 | 星耀日更         |
| tick                 | 掘金/网盘迁入件（2021-01-04 起；2020 年在 `raw_data_old`） | 星耀日更         |
| financial            | 无旧盘（2026-09-16 起 Layer 0）                     | 星耀日更         |


旧树归档在 `data/raw_data_old/`。K 线未复权。账号**单点登录**，同一时刻只能跑一个拉取进程。

```
raw_data/
  1d/fea/sz_{morning|daily}_YYYYMMDD.fea
  5m/fea/sz_{morning|daily}_YYYYMMDD.fea
  tick/fea/sz_{morning|daily}_YYYYMMDD.fea
  adj_factor/fea/sz_daily_YYYYMMDD.fea
  financial/fea/{table}/{code}.parquet   # 每票每表一个文件，代码 000001.SZ
  1d/_ad_local_data/          # 1d / 5m / tick / adj_factor / financial 共用（代码表 + 复权 HDF5）
  */fea/_meta/                # 日志与上次运行 state，不是行情
```

每个 fea 一行是一条行情记录，按 `(symbol, created_at)` 排序且无重复。读法：

```python
import pyarrow.feather as feather
df = feather.read_table("1d/fea/sz_daily_20260901.fea").to_pandas()
```



## 环境

在仓库根目录 `/home/wzw/Quant` 下用已安装 `AmazingData` 的 Python 跑（本机常用 `fresearch/alphagen/.venv`）。凭证：环境变量 `AD_USERNAME` / `AD_PASSWORD` / `AD_HOST` / `AD_PORT`，或 `data/ad_credentials.txt`（chmod 600），或 `--creds`。

股票池：`get_hist_code_list(SZ_A)` ∪ `get_code_list(SZ_A)`，含区间内退市票。代码表和复权 HDF5 都缓存在 `1d/_ad_local_data`，1d / 5m / tick / adj_factor / financial 共用，不要在 5m、tick、adj_factor、financial 下再各存一份。

公共参数（1d / 5m / tick 都有；financial 见该节，位置参数是 `backfill` / `daily`）：


| 参数                             | 说明                           |
| ------------------------------ | ---------------------------- |
| `morning` / `daily`            | 位置参数，见各节                     |
| `--date`                       | 单日 `YYYYMMDD` 或 `YYYY-MM-DD` |
| `--start` / `--end`            | 日期区间（交易日历）                   |
| `--skip-existing`              | 已有 fea 不重拉                   |
| `--batch-size`                 | 每批股票数                        |
| `--work-dir`                   | 临时 parquet，默认各数据集自己的目录       |
| `--ad-local-dir`               | 代码表缓存，默认 `1d/_ad_local_data` |
| `--symbols` / `--test-symbols` | 冒烟测试                         |


历史回补：**覆盖**已有旧 fea 时不要加 `--skip-existing`；只补缺口时才加。1d / 5m 按年一段一段拉。tick 全日约 40 分钟，按周或按月回补，不要按年。一次拉 2020–2026 会把连接或周流量打满。

---



## 日更入口

脚本：`data/raw_data/update_raw.py`  
用已安装 `AmazingData` 的虚拟环境 Python。六套串行，同一时刻只登录一次。某一套失败就停，后面的不跑。`--date` 不传时用上海时区的当天，并原样传给每一套（`YYYYMMDD` 和 `YYYY-MM-DD` 都可以）。不会改写成别的日期，也不会走多年回补。

- `morning`：只拉 `5m`、`tick`。1d 只在盘后拉。复权、财务、行业没有午盘接口，中午跳过。
- `daily`：六套都拉，顺序是 1d → 5m → tick → adj_factor → financial → industry。

复权脚本没有 `morning` / `daily` 位置参数。财务和行业的位置参数固定为 `daily`。全日 tick 大约 40 分钟；复权因子通常 16:30 之后才有。

```bash
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/data/raw_data/update_raw.py morning --date 20260923

/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/data/raw_data/update_raw.py daily --date 20260923
```

`morning` 对应的两条是 `xy_sz_5m.py morning --date …` 和 `xy_sz_tick.py morning --date …`。

---



## 1d

脚本：`scripts/xy_sz_1d.py`  
默认输出：`1d/fea/`  
默认 `--batch-size 3000`（深市一次即可）

- `morning`：当天截至午盘的不完整日 K → `sz_morning_YYYYMMDD.fea`（须 `--date`）
- `daily`：完整日 K 或历史 → `sz_daily_YYYYMMDD.fea`

粒度：每个交易日一个文件，每股一行。全日深市约 20 秒。个别交易日星耀 `query_kline` 会空（例如 20260701），需另补。

```bash
python3 scripts/xy_sz_1d.py daily --date 2026-09-01
python3 scripts/xy_sz_1d.py morning --date 2026-09-02
python3 scripts/xy_sz_1d.py daily --start 2021-01-01 --end 2021-12-31 --skip-existing
```



### 结构


| 列                                 | 类型                    | 含义                       |
| --------------------------------- | --------------------- | ------------------------ |
| `symbol`                          | large_string          | `SZSE.000001`            |
| `open` / `high` / `low` / `close` | float64               | 未复权价（元）                  |
| `volume`                          | int64                 | 成交量（股）                   |
| `amount`                          | float64               | 成交额（元）                   |
| `created_at`                      | timestamp[us, +08:00] | 该交易日 00:00 Asia/Shanghai |


---



## 5m

脚本：`scripts/xy_sz_5m.py`  
默认输出：`5m/fea/`  
默认 `--batch-size 400`

- `morning`：09:35–11:30 eob，每股 24 根 → `sz_morning_YYYYMMDD.fea`
- `daily`：再加 13:05–15:00，每股 48 根 → `sz_daily_YYYYMMDD.fea`；落盘成功后删除同日 `sz_morning_*.fea`

星耀 `kline_time` 是 bar 起点，落盘时 **+5 分钟** 写成 eob，与掘金 / Baostock 对齐（09:30/14:55 → 09:35/15:00）。无成交 bar 用上一根收盘填 `O=H=L=C`，量额为 0；开盘前空缺和全日停牌不补。

K 线可按日期区间摊薄：一年约 8 批查询，再按日写 fea，大约 1.5–2 小时。单日约 1 分钟（含代码表）。

与掘金比：close / volume / amount 对齐；open 约 83%（星耀 open=上一根收盘）。与早期 Baostock 比，差异主要在 11:30 那根。

```bash
python3 scripts/xy_sz_5m.py daily --date 2026-09-01
python3 scripts/xy_sz_5m.py morning --date 2026-09-02
python3 scripts/xy_sz_5m.py daily --start 2024-01-01 --end 2024-12-31 --skip-existing
```



### 结构

列与 1d 相同，但一行是一根 5 分钟 K，`created_at` 为该根**结束时刻**。


| 列                                 | 类型                    | 含义            |
| --------------------------------- | --------------------- | ------------- |
| `symbol`                          | large_string          | `SZSE.000001` |
| `open` / `high` / `low` / `close` | float64               | 该 5 分钟未复权价（元） |
| `volume`                          | int64                 | 该 5 分钟成交量（股）  |
| `amount`                          | float64               | 该 5 分钟成交额（元）  |
| `created_at`                      | timestamp[us, +08:00] | bar 结束时刻（eob） |


`daily` 时钟（eob）：`09:35, 09:40, …, 11:30` 与 `13:05, 13:10, …, 15:00`。

---



## tick（Level-1 快照）

脚本：`scripts/xy_sz_tick.py`  
默认输出：`tick/fea/`  
默认 `--batch-size 80`  
必须带 `--date` 或 `--start`（防止误拉多年）

- `morning`：09:15:00–11:30:00（含 09:15:00）
- `daily`：再加上 13:00:00–15:00:00；丢掉午休中间、09:15 前、15:00 后。落盘成功后删除同日 `sz_morning_*.fea`

SDK 对每只股票单独要快照，内部 50 只一批，单登录不能并行。深市全日大约 **40 分钟**。2026-09-01 起日更；此前生产文件仍是掘金/网盘，用本脚本按周/月覆盖即可（不要加 `--skip-existing`）。2020 年旧文件在 `data/raw_data_old/tick/fea`。

与掘金重叠时间戳上，价、累计量额、增量成交、五档 **100%**，字段可直接读星耀面板。星耀会多一张 09:15:00，部分票 3 秒更密，无 `trade_type`（字段本来不用）。旧文件 2025-12-15～2026-06-15 的 `last_amount` 曾是 `price×Δvolume` 而非 Δ额；用星耀覆盖后即按 `cum_amount` 差分。

```bash
python3 scripts/xy_sz_tick.py daily --date 2026-09-01
python3 scripts/xy_sz_tick.py morning --date 2026-09-02
python3 scripts/xy_sz_tick.py daily --start 2026-08-28 --end 2026-09-01 --skip-existing
```



### 结构

粒度：每个快照一行（约 3 秒一档，票与票密度不完全一样）。列是掘金名 + 星耀附加列，无 `trade_type`。`last_volume` / `last_amount` 由切完时段后的累计值差分得到。`close` / `iopv` / `trading_phase_code` 不落盘。


| 列                              | 类型                    | 含义                |
| ------------------------------ | --------------------- | ----------------- |
| `symbol`                       | large_string          | `SZSE.000001`     |
| `open` / `high` / `low`        | float64               | 当日开盘 / 最高 / 最低（元） |
| `price`                        | float64               | 最新价（元）            |
| `cum_volume`                   | int64                 | 当日累计成交量（股）        |
| `cum_amount`                   | float64               | 当日累计成交额（元）        |
| `last_volume`                  | int64                 | 相对上一张快照的成交量增量     |
| `last_amount`                  | float64               | 相对上一张快照的成交额增量     |
| `created_at`                   | timestamp[us, +08:00] | 快照时刻              |
| `a1`…`a5`                      | float64               | 卖一到卖五价（元）         |
| `b1`…`b5`                      | float64               | 买一到买五价（元）         |
| `a1_v`…`a5_v`                  | float64               | 卖一到卖五量            |
| `b1_v`…`b5_v`                  | float64               | 买一到买五量            |
| `pre_close`                    | float64               | 昨收（元）             |
| `high_limited` / `low_limited` | float64               | 涨跌停价（元）           |
| `num_trades`                   | int64                 | 当日累计成交笔数          |


列顺序：`symbol, open, high, low, price, cum_volume, cum_amount, last_amount, last_volume, created_at, a1..a5, b1..b5, a1_v..a5_v, b1_v..b5_v, pre_close, high_limited, low_limited, num_trades`。

---



## adj_factor（后复权）

脚本：`scripts/xy_sz_adj_factor.py`  
默认输出：`adj_factor/fea/`  
无 `morning` / `daily` 位置参数（只有全日面板）

股票池和 HDF5 缓存都走 `--ad-local-dir`，默认 `1d/_ad_local_data`。`adj_factor_bwd_acc` = `get_backward_factor`（上市首日 = 1）；`adj_factor_bwd` = `get_adj_factor`（单次乘数）。复权价 = 未复权价 × `adj_factor_bwd_acc`。

全深市一次拉取大约 30–60 秒，再按日写 fea。T 日大约 16:30–17:00 才出现，不要和 1d/5m/tick/financial 并行。需要 `tables`（HDF5）。日更不要加 `--is-local`；只想用已缓存 HDF5 重写 fea 时才加。

```bash
python3 scripts/xy_sz_adj_factor.py --date 2026-09-03
python3 scripts/xy_sz_adj_factor.py --start 2020-01-01 --end 2026-09-03 --skip-existing

/home/wzw/Quant/fresearch/alphagen/.venv/bin/python scripts/xy_sz_adj_factor.py --date 2026-09-07
```



### 结构


| 列                    | 类型                    | 含义                       |
| -------------------- | --------------------- | ------------------------ |
| `symbol`             | large_string          | `SZSE.000001`            |
| `adj_factor_bwd`     | float64               | 当日单次后复权乘数（非除权日 = 1）      |
| `adj_factor_bwd_acc` | float64               | 上市以来累计后复权因子              |
| `created_at`         | timestamp[us, +08:00] | 该交易日 00:00 Asia/Shanghai |


---



## financial（财务）

脚本：`scripts/xy_sz_financial.py`  
默认输出：`financial/fea/{table}/{code}.parquet`  
默认 `--batch-size`：`backfill` 80，`daily` 1000  
无 `morning`；位置参数是 `backfill` / `daily`

财务不是日频 K 线：接口按股票列表拉，`begin_date` / `end_date` 是**报告期**（股本是变动日）。不能问「今天谁发了财报」。一行是一次公告，不是一个交易日。代码 `000001.SZ`。字段、单位、`STATEMENT_TYPE` 见 [financial/README.md](financial/README.md)。

- `backfill`：历史回补，默认 `--start 2020-01-01`。报告期拉到当年 `1231`。`--skip-existing` 跳过已有该票 parquet（或 coverage 里记过空）
- `daily`：每日检查 + 增量。股票池 = 当日 `SZ_A` ∪ 本地已有票（不拉 `hist_code_list`）。近窗重拉（三表/预告/快报：上一年年报到当年年报；股本：近 90 个日历日），默认 1000 只一批。与本地键 diff。无新公告则 `check_noop`、不改文件。新上市补 2020 至今。`--date` 是任务日（日历日，年报周末也会出）

某票有增量只重写 `fea/<表>/000001.SZ.parquet`，不重写全市场。全历史约 1.1 GB、约 1 小时。不要和 1d / 5m / tick / adj_factor 并行。建议收盘后：日 K → 财务 `daily`。

```bash
python3 scripts/xy_sz_financial.py daily --date 2026-09-16
python3 scripts/xy_sz_financial.py backfill --start 2020-01-01 --skip-existing
python3 scripts/xy_sz_financial.py backfill --symbols 000001.SZ,000333.SZ

/home/wzw/Quant/fresearch/alphagen/.venv/bin/python scripts/xy_sz_financial.py daily --date 2026-09-16
```



### 结构

粒度：每个股票每个表一个 parquet。六张表：`income`、`balance_sheet`、`cash_flow`、`equity_structure`、`profit_notice`、`profit_express`。无预告/快报的票不写空文件。

读法：`pd.read_parquet("financial/fea/income/000001.SZ.parquet")`。主口径筛 `STATEMENT_TYPE == "1"`，PIT 用 `ACTUAL_ANN_DATE`。

---



## 日志


| 文件                                        | 内容                        |
| ----------------------------------------- | ------------------------- |
| `1d/5m/tick` 的 `fea/_meta/xy_*_*.log`     | 行情拉取流水                    |
| `adj_factor/fea/_meta/xy_adj_factor.log`  | 复权拉取流水                    |
| `financial/fea/_meta/xy_sz_financial.log` | 财务 backfill / daily 流水    |
| `*/fea/_meta/*_state.json`                | 最近一次摘要                    |
| `financial/fea/_meta/coverage.json`       | 已拉过但 0 行的股票               |
| `1d/_ad_local_data/`                      | 历史代码表 + 复权 HDF5（可删，下次会再下） |


临时目录 `.tmp_xy_*` 在正常结束或失败后的 `finally` 里删除。