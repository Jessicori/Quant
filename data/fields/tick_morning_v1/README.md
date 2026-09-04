# tick_morning_v1 — 早盘 Tick 五档盘口字段（不复权）

将深市 tick 面板的连续竞价早盘 `09:30:00–11:30:00` 聚合为每日每票一行，供 `availability=morning` 因子在 11:30 后使用。T 日文件使用 T 日早盘数据，不做 T-1 移位，也不使用集合竞价数据。

## 输入


| 优先级 | 路径                                                 | 用途               |
| --- | -------------------------------------------------- | ---------------- |
| 1   | `data/raw_data/tick/fea/sz_morning_{YYYYMMDD}.fea` | 11:30 后实时产出的早盘面板 |
| 2   | `data/raw_data/tick/fea/sz_daily_{YYYYMMDD}.fea`   | 历史回填时切取早盘窗口      |


输入 schema 为 `symbol`、`created_at`、`open/high/low/price`、`cum_volume/cum_amount`、`last_volume/last_amount/trade_type` 及五档 `a1..a5`、`b1..b5`、相应 `*_v`。

当前历史只有 `sz_daily_*.fea`；它可因果地重建 09:30–11:30 数值，但实时任务须在 11:30 时保留并传入 `sz_morning_*.fea`。日面板在 15:00 才完整，不能据此声称实盘 11:30 可用。

## 缺失 3 秒快照

数据商仅在 tick 核心字段变化时推送。缺失网格代表该 3 秒内无成交、盘口和最新价均与前一快照相同。

- 在 `09:30:00 + 3s × k` 的虚拟网格上，状态列前值填充：`open/high/low/price`、`cum_volume/cum_amount`、五档价格和挂量。
- 增量成交列在新增网格补零：`last_volume`、`last_amount`。`trade_type` 不参与任何字段计算。
- 原始快照里的 `0` 是实际状态，保留为零；原始 `NaN` 是未知值，不以前值掩盖。
- 首个有效快照之前不回填；不跨午休或交易日填充。

实现不把扩展网格落盘。计算时按 Arrow record batch 逐块读取，每次仅保留单只股票的 2,401 个虚拟格，避免将单日千万级 tick 全量加载到 pandas。

## 输出

```text
data/fields/tick_morning_v1/
├── README.md
├── scripts/
│   ├── field_defs.py
│   └── compute_tick_morning_fields.py
├── meta/
│   ├── field_catalog.json
│   └── feature_list.json
└── morning/{YYYYMMDD}.fea
```

每个输出文件包含 `code`（如 `szse.000001`）和 15 个字段。完整公式、分类和方向约定见 `meta/field_catalog.json`。


| 类别       | 字段                                                                                              |
| -------- | ----------------------------------------------------------------------------------------------- |
| 盘口失衡     | `ob_bbo_imb_tw`, `ob_book5_imb_tw`, `ob_book5_imb_last`, `ob_book5_imb_chg`, `ob_book5_imb_std` |
| 流动性 / 深度 | `ob_rel_spread_tw`, `ob_rel_spread_p90`, `ob_top1_depth_share_tw`, `ob_depth_slope_asym_tw`     |
| 价格与报价动态  | `ob_microprice_dev_last`, `ob_quote_churn`                                                      |
| 成交流      | `ob_trade_imb_vol`, `ob_trade_imb_amount`, `ob_trade_dir_vol_share`, `ob_flow_impact_corr`      |


不使用数据商 `trade_type`。成交方向由本批次按前一有效盘口和成交价格自行推断；仅高置信度可判定的成交参与方向字段，并由 `ob_trade_dir_vol_share` 报告覆盖率。字段不使用跨日价格，因此全部未复权不影响同日比例和相关性口径。

## 字段定义与公式

下列指标都在虚拟 3 秒网格上计算。记第 `t` 个网格的卖一/买一价格和数量为
`a1_t`、`b1_t`、`a1_v,t`、`b1_v,t`，中间价为

```text
mid_t = (a1_t + b1_t) / 2
```

五档卖方和买方总深度分别记为 `A_t = Σ(i=1..5) a_i_v,t`、`B_t = Σ(i=1..5) b_i_v,t`。`Mean`、`Std` 和 `P90` 仅使用满足该字段盘口要求的网格；少于 10 个有效网格时输出 `NaN`。相关系数少于 30 对有效观测，或任一变量零方差时输出 `NaN`。

### 盘口失衡


| 字段                  | 公式                                      | 含义                                        |
| ------------------- | --------------------------------------- | ----------------------------------------- |
| `ob_bbo_imb_tw`     | `Mean((b1_v,t-a1_v,t)/(b1_v,t+a1_v,t))` | 最佳买卖档量失衡。单边盘口可取 `+1/-1`；正值表示买一挂量更大。       |
| `ob_book5_imb_tw`   | `Mean((B_t-A_t)/(B_t+A_t))`             | 五档总挂量失衡。单边盘口可取 `+1/-1`；正值表示买方总深度更大。       |
| `ob_book5_imb_last` | `LastValid((B_t-A_t)/(B_t+A_t))`        | 早盘最后一个总深度非零状态的五档失衡，可保留封板时的 `+1/-1`。       |
| `ob_book5_imb_chg`  | `LastValid(I5_t)-FirstValid(I5_t)`      | 首末有效五档失衡之差，其中 `I5_t=(B_t-A_t)/(B_t+A_t)`。 |
| `ob_book5_imb_std`  | `Std(I5_t, ddof=1)`                     | 五档失衡在早盘内的波动程度。                            |




### 流动性与深度


| 字段                       | 公式                                | 含义                          |
| ------------------------ | --------------------------------- | --------------------------- |
| `ob_rel_spread_tw`       | `Mean((a1_t-b1_t)/mid_t)`         | 最佳买卖相对价差的时间均值。              |
| `ob_rel_spread_p90`      | `P90((a1_t-b1_t)/mid_t)`          | 相对价差的 90% 分位数，描述早盘较差时段的流动性。 |
| `ob_top1_depth_share_tw` | `Mean((a1_v,t+b1_v,t)/(A_t+B_t))` | 最佳档深度占五档总深度的比例。             |
| `ob_depth_slope_asym_tw` | `Mean(S_bid,t-S_ask,t)`           | 买卖两侧远档深度形状之差；详见下式。          |


其中五档深度斜率定义为：

```text
S_bid,t = Σ(i=1..5) [b_i_v,t × (b1_t-b_i,t)/mid_t] / B_t
S_ask,t = Σ(i=1..5) [a_i_v,t × (a_i,t-a1_t)/mid_t] / A_t
```

`ob_depth_slope_asym_tw` 为正，表示买方深度相对更集中于远离买一的档位，或卖方深度相对更集中于靠近卖一的档位。

### 价格压力与报价动态


| 字段                       | 公式                                                         | 含义                                      |
| ------------------------ | ---------------------------------------------------------- | --------------------------------------- |
| `ob_microprice_dev_last` | `LastValid(microprice_t/mid_t-1)`                          | 末有效双边盘口的微价格偏离。正值代表最佳档挂量隐含的上行压力。         |
| `ob_quote_churn`         | `Mean(Σ_j abs(q_j,t-q_j,t-1) / ((A_t+B_t+A_t-1+B_t-1)/2))` | 相邻 3 秒网格全部十个档位挂量的归一化变化率；衡量报价更新，不等同于撤单率。 |


其中：

```text
microprice_t = (a1_t × b1_v,t + b1_t × a1_v,t) / (a1_v,t + b1_v,t)
q_j,t ∈ {a1_v,t, ..., a5_v,t, b1_v,t, ..., b5_v,t}
```



### 成交流

令 `v_k`、`amt_k` 为原始第 `k` 条 tick 的 `last_volume`、`last_amount`。本批次不使用数据商 `trade_type`，而是建立自推断方向 `ŝ_k`：

1. 成交价优先为 `amt_k/v_k`，不可用时回退为 tick `price`。
2. 相对前一有效买卖一：成交价不低于前一卖一判为 `+1`，不高于前一买一判为 `-1`。
3. 在前一价差内的成交，相对前一中间价高/低分别判为 `+1/-1`。
4. 仍未判定时，成交价相对前一笔成交价上/下变动分别判为 `+1/-1`；价格未变则为 `0`，不会继承上一笔方向。

`ŝ_k=0` 表示低置信度或无法判定，完全不使用 `trade_type`。


| 字段                       | 公式                                     | 含义                                 |
| ------------------------ | -------------------------------------- | ---------------------------------- |
| `ob_trade_imb_vol`       | `Σ(ŝ_k × v_k) / Σ(abs(ŝ_k × v_k))`     | 高置信度自推断方向的成交量净失衡。正值表示推断主动买入更多。     |
| `ob_trade_imb_amount`    | `Σ(ŝ_k × amt_k) / Σ(abs(ŝ_k × amt_k))` | 高置信度自推断方向的成交额净失衡。                  |
| `ob_trade_dir_vol_share` | `Σ(abs(ŝ_k) × v_k) / Σ(v_k)`           | 正增量成交量中可判定成交方向的占比，用于解释前两个方向字段的可靠度。 |
| `ob_flow_impact_corr`    | `Corr(s_t, log(mid_t/mid_t-1))`        | 每个 3 秒格的有方向成交量与同期中间价对数收益的相关性。      |


`s_t` 是归入第 `t` 个网格的 `Σ(ŝ_k × v_k)`；没有推送快照的网格中 `s_t=0`。

### 盘口有效性与单边盘口

- 原始 `NaN` 表示数据未知，相关网格不参与计算；原始 `0` 保留为实际盘口状态。
- 量失衡和深度占比字段只要求相应总挂量大于零，因此可保留涨跌停等单边盘口的 `+1/-1` 极端状态。
- 价差、中间价收益、微价格和深度斜率要求双边价格有效（`a1_t>0`、`b1_t>0`、`a1_t>=b1_t`）；微价格还要求最佳档总挂量大于零，深度斜率要求买卖两侧五档深度均非零。
- `ob_quote_churn` 只要求前后两个网格的五档总深度非零，允许单边盘口。
- 涨停时常出现卖方无报价，跌停时常出现买方无报价。这是合法状态；它会被量失衡字段保留，但不强行定义价差或微价格。



## 计算

```bash
# 历史回填：daily 面板切取 09:30–11:30
python3 /home/wzw/Quant/data/fields/tick_morning_v1/scripts/compute_tick_morning_fields.py \
  --start 2021-01-01 \
  --skip-existing

# 计算或覆盖单日
python3 /home/wzw/Quant/data/fields/tick_morning_v1/scripts/compute_tick_morning_fields.py \
  --date 2026-09-01 \
  --overwrite
```

测试：

```bash
python3 -m pytest tests/test_tick_morning_fields.py
```

