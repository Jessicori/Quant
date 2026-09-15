# trade — 滞留调仓回测

对齐聚宽 13:00 逻辑：**10 个仓位、掉出 Top `keep_n` 才卖、空位用剩余资金均分补满**。
不是 Layer 6 实盘，也不改官方 [`mresearch/backtest.py`](../mresearch/backtest.py) 的每日全切 Top N。

样本内选模仍看本目录 `results/is/`；样本外验证看 `results/oos/`。不要把 `mresearch/results` 或 `OOS/results` 的官方零成本年化当成可实现收益。

## 目录

```text
trade/
├── README.md
├── spec.py              资金 / 仓位数 / keep_n / 两个窗
├── backtest.py          滞留引擎 + CLI
└── results/{is|oos}/{model}/k{keep_n}/
```

分数、`label_2`、`tradable_mask` 仍走仓库原路径。IS 读 `mresearch/model`，OOS 读 `OOS/model`（2026 重训，不要拷 IS 权重）。

## 规则

| 项 | 默认 |
|----|------|
| 资金 / 槽数 | 50 万 / 10 |
| `keep_n` | **500**（仍在当日有限分数 Top500 则不动） |
| 买入起点 | 可买名单第 **1** 名（聚宽脚本的 `BUY_START_RANK=5` 不进默认） |
| 开仓预算 | 卖出后现金 / 空仓位数 |
| 留仓 | 股数与名义本金不打回等权，隔夜乘 `label_2.y` |
| 时点 | 13:00；价用 5m `13:05` open |
| 整手 | 100 股；不足 1 手跳过 |
| 成本 | 佣金万一、印花税万五、最低 5 元、滑点 0；`--zero-cost` 关掉 |
| 买不进 | `tradable_mask.can_buy`（有 y、非涨停、早盘空卖盘） |
| 卖不出 | 当日 `y` 缺失，或 13:05 触及跌停价 |

无证券简称面板，v1 不做 `*ST` 名称过滤；5% 封板已在 mask 的空卖盘里。

```text
ranked = 当日全部有限分数，从高到低
top_keep = ranked[:keep_n]
卖：持仓不在 top_keep，且能卖
n_buy = 10 - 仍持有只数
买：can_buy 且开盘未持有，从第 buy_start_rank 名起取 n_buy 只
每只预算 = 现金 / n_buy
```

## 命令

环境 `/home/wzw/Quant/fresearch/alphagen/.venv`。

```bash
# 样本内（默认 keep_n=500）
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/trade/backtest.py --model ResNet_314

# 扫带宽
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/trade/backtest.py --model ResNet_314 --k-grid 10,50,100,500

# 对照官方零成本
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/trade/backtest.py --model ResNet_314 --zero-cost

# 样本外（OOS 重训分数，窗 20260101–20260831）
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/trade/backtest.py --model ResNet_314 --board oos
```

`--buy-start-rank 5` 可复现聚宽当时从第 5 名起买。不要改 `mresearch/` / `OOS/` / mask。

## 产物

`trade/results/{is|oos}/{model}/k{keep_n}/`

| 文件 | 内容 |
|------|------|
| `summary.csv` | 年化、夏普、隔日留存、成交笔数 |
| `daily.pkl` | 日收益 / NAV / 买卖只数 |
| `nav.png` | 净值（组合复利，留仓不调权） |
| `holdings.csv` | 每日持仓、市值、截面排名 |
| `trades.csv` | 买/卖、价格、费用、排名 |
| `turnover.csv` | 留存、换手、卖不出 |
| `meta.json` | 窗、分数路径、成本开关 |

主净值 = `cash + Σ持仓市值`。IC 仍在可买全集上算，便于对照官方 `backtest_one`。

13:05 价第一次会扫 `data/raw_data/5m/fea`，结果缓存在 `trade/cache/px_{start}_{end}.pkl`。
