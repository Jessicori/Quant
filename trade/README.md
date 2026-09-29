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
| 持仓隔夜盈亏 | `label_2`（13:00→次日 13:00）；留仓不打回等权 |
| `can_buy > 50000` | 同一金额表，严格大于 5 万 |
| `last_price >= high_limit` 不买 | 13:05 价触及涨停价不买。主板 10%，创业板 300/301 为 20% |
| 跌停、停牌、`closeable_amount<=0` 不卖 | `y` 缺失或 13:05 跌停不卖。没有停牌字段；T+1 在日频里不会卖出当日新买的股票 |
| `is_st` / 名称含 ST | **做不到**。日线没有证券简称，也不另造 ST 表 |
| `BUY_START_RANK=0` | `max(rank-1, 0)`，0 和 1 都从可买名单第 1 名开始 |

```text
ranked = 当日全部有限分数，从高到低
top_keep = ranked[:keep_n]          # 按全部分数，不按可买名单
卖：不在 top_keep，且 y 有限、13:05 未跌停
可买 = can_buy > 50000，且 13:05 有价、未涨停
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
13:05 价缓存在 `trade/cache/px_{start}_{end}.pkl`。
