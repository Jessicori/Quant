# tick_daily_v1 — 全日 Tick 五档盘口字段（不复权）

将深市 tick 面板的连续竞价全日 `09:30:00–11:30:00` 与 `13:00:00–15:00:00` 聚合为每日每票一行，供 `availability=daily` 因子使用。T 日文件使用 T 日全日 tick，不做执行日移位；因子入库时 `availability=daily` 再把源日 T-1 对齐到执行日 T。

本批次只保留必须依赖全日 tick 盘口路径的刻画：五档失衡与托压撤的时间聚合，以及全日流动性、报价动态和成交流对照。不复制 `tick_morning_v1` 的早盘窗口统计，也不使用开盘集合竞价。

## 输入


| 路径                                               | 用途                          |
| ------------------------------------------------ | --------------------------- |
| `data/raw_data/tick/fea/sz_daily_{YYYYMMDD}.fea` | 完整日面板；**不用** `sz_morning_`* |


输入 schema 为 `symbol`、`created_at`、`open/high/low/price`、`cum_volume/cum_amount`、`last_volume/last_amount` 及五档 `a1..a5`、`b1..b5`、相应 `*_v`。`trade_type` 不参与任何字段。

日面板在 15:00 才完整。下午窗口含深市 14:57–15:00 收盘集合竞价快照。

## 缺失 3 秒快照

数据商仅在 tick 核心字段变化时推送。缺失网格代表该 3 秒内无成交、盘口和最新价均与前一快照相同。

- 上午、下午各自在 `09:30:00 + 3s × k` 与 `13:00:00 + 3s × k` 的虚拟网格上，状态列前值填充。
- 增量成交列在新增网格补零：`last_volume`、`last_amount`。
- 原始快照里的 `0` 是实际状态，保留为零；原始 `NaN` 是未知值，不以前值掩盖。
- 首个有效快照之前不回填；**不跨午休填充**。成交方向推断在 13:00 重置。

实现不把扩展网格落盘。计算时按 Arrow record batch 逐块读取，每次仅保留单只股票的 4,802 个虚拟格。

## 输出

```text
data/fields/tick_daily_v1/
├── README.md
├── scripts/
│   ├── field_defs.py
│   └── compute_tick_daily_fields.py
├── meta/
│   ├── field_catalog.json
│   └── feature_list.json
└── daily/{YYYYMMDD}.fea
```

每个输出文件包含 `code`（如 `szse.000001`）和 22 个字段。完整公式见 `meta/field_catalog.json`。


| 类别        | 字段                                                                                                                      |
| --------- | ----------------------------------------------------------------------------------------------------------------------- |
| 盘口失衡      | `obd_book5_imb_tw`, `obd_book5_imb_std`, `obd_book5_imb_am_pm_diff`, `obd_book5_imb_lunch_chg`, `obd_book5_imb_close30` |
| 托单 / 压单   | `obd_bid_top1_share_tw`, `obd_ask_top1_share_tw`, `obd_bid_add_rate`, `obd_ask_add_rate`                                |
| 撤单        | `obd_bid_cancel_rate`, `obd_ask_cancel_rate`                                                                            |
| 流动性 / 深度  | `obd_rel_spread_am_pm_ratio`, `obd_rel_spread_close30`, `obd_spread_peak_time`, `obd_depth_lunch_chg`                   |
| 价格压力与报价动态 | `obd_microprice_dev_close30`, `obd_quote_churn_am_pm_ratio`, `obd_quote_churn_close30`                                  |
| 成交流       | `obd_trade_imb_am_pm_diff`, `obd_trade_imb_close30`, `obd_flow_impact_am_pm_diff`, `obd_pm_flow_reversal`               |


字段不使用跨日价格，因此全部未复权不影响同日比例口径。

## 字段定义与公式

记第 `t` 个网格五档卖方和买方总深度为 `A_t = Σ(i=1..5) a_i_v,t`、`B_t = Σ(i=1..5) b_i_v,t`，五档量失衡为

```text
I5_t = (B_t - A_t) / (B_t + A_t)
```

`Mean`、`Std` 仅使用满足该字段盘口要求的网格；少于 10 个有效网格时输出 `NaN`。挂撤比率少于 30 对可识别相邻格、或分母过小，输出 `NaN`。相关系数少于 30 对有效观测，或任一变量零方差时输出 `NaN`。

价差、中间价收益和微价格要求双边价格有效（`a1_t>0`、`b1_t>0`、`a1_t>=b1_t`）；微价格还要求最佳档总挂量大于零。`quote_churn` 只要求前后两个网格的五档总深度非零，允许单边盘口。

### 盘口失衡

全部为窗口聚合，不用 15:00 或 11:30 单张快照。


| 字段                         | 公式                                            | 含义              |
| -------------------------- | --------------------------------------------- | --------------- |
| `obd_book5_imb_tw`         | `Mean(I5)`，09:30–11:30 ∪ 13:00–15:00          | 全日时间加权五档失衡。     |
| `obd_book5_imb_std`        | `Std(I5, ddof=1)`                             | 全日失衡波动。         |
| `obd_book5_imb_am_pm_diff` | `Mean(I5_am)-Mean(I5_pm)`                     | 上下午失衡水平差。       |
| `obd_book5_imb_lunch_chg`  | `Mean(I5, 13:00–13:30)-Mean(I5, 11:00–11:30)` | 午休两侧各 30 分钟均值差。 |
| `obd_book5_imb_close30`    | `Mean(I5, 14:30–15:00)`                       | 尾盘 30 分钟失衡。     |


量失衡只要求相应总挂量大于零，因此可保留涨跌停等单边盘口的 `+1/-1`。

### 托单 / 压单 / 撤单

位置字段用全部有效盘口格的时间均值：


| 字段                      | 公式             | 含义              |
| ----------------------- | -------------- | --------------- |
| `obd_bid_top1_share_tw` | `Mean(b1_v/B)` | 买一占买方五档；高=托在买一。 |
| `obd_ask_top1_share_tw` | `Mean(a1_v/A)` | 卖一占卖方五档；高=压在卖一。 |


挂撤只能在**相邻两格十档价格都不变**时估计（午休两侧不当成相邻）。令 `v_sell_t` / `v_buy_t` 为归入第 `t` 格、自推断方向为卖/买的 `last_volume`：

```text
bid_net_t = (B_t - B_{t-1}) + v_sell_t
ask_net_t = (A_t - A_{t-1}) + v_buy_t
bid_add_t    = max( bid_net_t, 0)
bid_cancel_t = max(-bid_net_t, 0)
ask_add_t    = max( ask_net_t, 0)
ask_cancel_t = max(-ask_net_t, 0)
```


| 字段                    | 公式                         | 含义           |
| --------------------- | -------------------------- | ------------ |
| `obd_bid_add_rate`    | `Σ bid_add / Σ B_{t-1}`    | 相对原买盘深度的净挂买。 |
| `obd_ask_add_rate`    | `Σ ask_add / Σ A_{t-1}`    | 相对原卖盘深度的净挂卖。 |
| `obd_bid_cancel_rate` | `Σ bid_cancel / Σ B_{t-1}` | 相对原买盘深度的净撤买。 |
| `obd_ask_cancel_rate` | `Σ ask_cancel / Σ A_{t-1}` | 相对原卖盘深度的净撤卖。 |


这不是交易所官方撤单率：3 秒内先挂后撤会净额抵消；未判定方向的成交可能把吃单算进撤单；跳价格子直接丢弃。成交方向规则与 `tick_morning_v1` 相同，且下午不继承上午的报价或成交价。

`obd_quote_churn_*` 是未扣成交、且含跳价的报价变化；上面四个 add/cancel 是扣成交、且仅限价格不变。二者不是同一个量。

### 流动性 / 深度

记 `spread_t=(a1_t-b1_t)/mid_t`，`mid_t=(a1_t+b1_t)/2`。


| 字段                           | 公式                                                | 含义                     |
| ---------------------------- | ------------------------------------------------- | ---------------------- |
| `obd_rel_spread_am_pm_ratio` | `Mean(spread_am)/Mean(spread_pm)`                 | 上下午相对价差比。              |
| `obd_rel_spread_close30`     | `Mean(spread, 14:30–15:00)`                       | 尾盘流动性。                 |
| `obd_spread_peak_time`       | `first_index_of_max(spread)/4801`                 | 全日最宽价差首次出现时刻。          |
| `obd_depth_lunch_chg`        | `Mean(A+B, 13:00–13:30)/Mean(A+B, 11:00–11:30)-1` | 午休两侧各 30 分钟总深度均值的相对变化。 |




### 价格压力与报价动态

```text
microprice_t = (a1_t × b1_v,t + b1_t × a1_v,t) / (a1_v,t + b1_v,t)
churn_t = Σ_j abs(q_j,t-q_j,t-1) / ((A_t+B_t+A_{t-1}+B_{t-1})/2)
```

`q_j` 为十个档位挂量。午休两侧不当成相邻 3 秒，不计入 churn。


| 字段                            | 公式                                    | 含义                     |
| ----------------------------- | ------------------------------------- | ---------------------- |
| `obd_microprice_dev_close30`  | `Mean(microprice/mid-1, 14:30–15:00)` | 尾盘微价格偏离；不用 15:00 单张快照。 |
| `obd_quote_churn_am_pm_ratio` | `Mean(churn_am)/Mean(churn_pm)`       | 上下午报价更新强度比。            |
| `obd_quote_churn_close30`     | `Mean(churn, 14:30–15:00)`            | 尾盘报价翻动。                |




### 成交流

令 `imb_vol = Σ(ŝ × v) / Σ(|ŝ × v|)`，会话内分别推断方向。`s_t` 是归入第 `t` 格的 `Σ(ŝ × v)`。


| 字段                           | 公式                                  | 含义              |
| ---------------------------- | ----------------------------------- | --------------- |
| `obd_trade_imb_am_pm_diff`   | `imb_vol_am-imb_vol_pm`             | 上下午主动买卖失衡差。     |
| `obd_trade_imb_close30`      | 14:30–15:00 的 `imb_vol`             | 尾盘主动流。          |
| `obd_flow_impact_am_pm_diff` | `Corr_am(s, Δlog mid)-Corr_pm(...)` | 上下午冲击相关性差。      |
| `obd_pm_flow_reversal`       | `imb_vol_am × imb_vol_pm`           | 负值 = 下午主动流反转上午。 |




## 计算

```bash
# 历史回填：仅 sz_daily_* 面板
python3 /home/wzw/Quant/data/fields/tick_daily_v1/scripts/compute_tick_daily_fields.py \
  --start 2021-01-01 \
  --skip-existing

# 计算或覆盖单日
python3 /home/wzw/Quant/data/fields/tick_daily_v1/scripts/compute_tick_daily_fields.py \
  --date 2026-09-01 \
  --overwrite
```

字段算完后，因子侧再按执行日更新（会做 daily 的 T-1 对齐）：

```bash
python3 -m factor_library.update_daily_values --date 2026-08-21
```

测试：

```bash
python3 -m pytest tests/test_tick_daily_fields.py
```

