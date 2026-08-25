# bs5m_v2 — 后复权 ref=2021-01-01，2021–2025

第二版字段批次。脚本复用 `../bs5m_v1/scripts/`（`adjust.py`、`compute_daily_fields.py`），仅本目录 `field_defs.py` 不同。Label 见 `/home/wzw/Quant/label/`。

## 与 v1 差异

| 项 | bs5m_v1 | bs5m_v2 |
|----|---------|---------|
| 复权 | 前复权 | **后复权** |
| ref | 2025-12-31 | **2021-01-01**；2021 后 IPO 锚 **上市首日** |
| 输出区间 | 2021–2023 | **2021–2025** |
| 因子拉取起点 | 2021-01-01 | **2010-01-01** |
| bar 加载起点 | 2021-01-01 | **2020-01-01**（rolling lookback） |

## 计算

```bash
cd /home/wzw/Quant/data/fields/bs5m_v2/scripts
python3 compute_daily_fields.py --limit 10    # smoke
python3 compute_daily_fields.py               # 全量 daily

python3 /home/wzw/Quant/label/compute_label.py --batch bs5m_v2   # label
```

- 原始 5m：`/home/wzw/Quant/data/BS_5m/sz.*.parquet`（不复权）
- 除权因子 cache：`meta/adjust_factors/`（独立于 v1）

## AlphaGen

```bash
python run_alphagen_formal.py \
  --field_root=/home/wzw/Quant/data/fields/bs5m_v2 \
  --label_root=/home/wzw/Quant/label/label_feature
```

（按项目实际 launcher 参数调整）
