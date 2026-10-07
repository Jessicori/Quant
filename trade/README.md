# trade — 滞留调仓回测

对齐聚宽 13:00 脚本：10 个仓位、掉出 Top `keep_n` 才卖、空位用卖出前现金加卖出名义均分后再乘 0.99 买入。
不是实盘下单，也不改 [`mresearch/backtest.py`](../mresearch/backtest.py) 的每日全切 Top N。

样本内看 `results/is/`；样本外看 `results/oos/`。不要把 `mresearch/results` 的零成本年化当成可实现收益。

## 目录

```text
trade/
├── README.md
├── spec.py              资金 / 仓位数 / keep_n / 金额门槛
├── backtest.py          滞留引擎 + CLI
├── 暴露约束交接.md       尚未实现，下一节再做
└── results/{is|oos}/{model}/k{keep_n}/
```

分数、`label_2`、`tradable_mask` 仍走仓库原路径。IS 读 `mresearch/model`，OOS 读 `OOS/model`。

## 与聚宽脚本的对应

脚本常量：`TOP_N=10`，`KEEP_N=300`，`BUY_START_RANK=0`，买入 `use * 0.99`。卖一金额门槛用 5 万。
费用：佣金万一、卖出印花税万五、最低 5 元、滑点 0。初始资金脚本里没有，本地默认 50 万。

| 聚宽 | 本地 |
| --- | --- |
| 13:00 `last_price` | 5 分钟线 `13:05` open |
| 持仓隔夜盈亏 | 真实股数×每日原始价格；标签只计算IC，留仓不打回等权 |
| `can_buy > 50000` | 同一金额表，严格大于 5 万 |
| `last_price >= high_limit` 不买 | 使用执行快照实际 `high_limited`，触及涨停价不买；还须有有效卖一 |
| 跌停、停牌、`closeable_amount<=0` 不卖 | 使用实际 `low_limited`；缺执行价、空买一或未知状态不卖，显式记录买入日保证T+1。没有停牌事件表，缺价不认定为已证实停牌 |
| `is_st` / 名称含 ST | **做不到**。日线没有证券简称，也不另造 ST 表 |
| `BUY_START_RANK=0` | `max(rank-1, 0)`，0 和 1 都从可买名单第 1 名开始 |

```text
ranked = 当日全部有限分数，从高到低
top_keep = ranked[:keep_n]          # 按全部分数，不按可买名单
卖：有当日有效分数且不在 top_keep，且T+1、执行状态已知、未跌停、有有效买一
可买 = can_buy > 50000，且执行状态已知、有有效卖一、13:05有价、未涨停
买：可买名单从第 buy_start_rank 名起，跳过当天开盘时已持有的（含刚卖掉的）
单只预算 = (卖出前现金 + 卖出名义) / 空位数
下单金额 = min(单只预算, 当时现金) * 0.99，再取 100 股整数倍
```

## 命令

环境 `/home/wzw/Quant/fresearch/alphagen/.venv`。

```bash
# 默认：mresearch/model/{name}，窗 20240101–20251231，与 mresearch/backtest.py 相同
# keep_n=300、min_can_buy=50000、buy_cash_ratio=0.99
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/trade/backtest.py --model ResXGB_328_22_neu

# 对照：关掉费用，或把买入比例改回 1
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/trade/backtest.py --model ResXGB_328_22_neu --zero-cost

# --board oos：模型改到 OOS/model/{name}，窗改为 20260101–20260831
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/trade/backtest.py --model ResXGB_328_22_neu --board oos
```

`--buy-start-rank 5` 从可买名单第 5 名起买。不要改 `mresearch/` / `OOS/` / mask。

`results/is/ResNet_314/k500/` 是改默认值之前的结果（keep_n=500、只要求 can_buy>0、买入不乘 0.99），不要和现在的 k300 混着比。

## 产物

`trade/results/{is|oos}/{model}/k{keep_n}/`

| 文件 | 内容 |
| --- | --- |
| `summary.csv` | 年化、夏普、隔日留存、成交笔数、金额门槛、买入比例 |
| `daily.pkl` | 日收益 / NAV / 买卖只数 |
| `nav.png` | 净值（组合复利，留仓不调权） |
| `holdings.csv` | 每日持仓、市值、截面排名 |
| `trades.csv` | 买/卖、价格、费用、排名 |
| `turnover.csv` | 留存、换手、卖不出 |
| `meta.json` | 窗、分数路径、成本与门槛 |

主净值 = `cash + Σ持仓市值`。IC 在可买全集上算，便于对照官方 `backtest_one`。

步骤5已接入共享 `mresearch/scripts/execution.py`：标准13:05 open作为13:00价格代理，只读当日13:00及此前最近tick，快照超过60秒即未知，不用下午bar补价。执行状态和mark分开：跌停有价格仍下调市值，缺价格才按最近价暂估；恢复后按实际价格更新市值及退出现金。无法退出的持仓继续占资金/名额。无信号日暂停主动调仓，个股分数缺失不自动视为掉出keep。期末下一交易日只估值，不强制卖出；`meta.json.final_positions`保留全部末端持仓，可与 `final_cash` 对账。

股票池/日期不与标签交集；标签文件缺失也可运行，IC为空。正式入口只读v4金额表及原始行情，使用内存快照并行预读，不调用旧builder/overlay或复用 `trade/cache/px_{start}_{end}.pkl`。旧缓存文件保留但不参与新正式结果。

买卖款按真实股数×未复权执行价，费用参数不变。当前缺送转/派息明细，遇持仓复权因子变化或缺失记 `corporate_action_unverified=True`，不推测股数或现金变化；标记累计保留到后续账户。此路径是尚未完整核实的原价账户，不宣称完整含红利收益。`return_estimated` 同时承载缺价暂估和公司行为未核实，可用 `n_estimated_positions` 与 `corporate_action_unverified` 区分；有有效原价时市值仍更新。`valuation_verified`报告账户路径是否已核实。

daily/turnover增加 `nav_before`、`fee_buy`、`fee_sell`、`nav_after`、`next_valuation_nav`，每次调仓权益满足前权益−费用＝后权益。日收益仍保留下一估值权益/调仓后权益−1的现有口径，费用收益归属、年化及初始本金回撤继续留步骤6；不能据本步宣称报告口径全部修复。
