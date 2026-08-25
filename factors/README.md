# factors

模型侧因子特征目录。正式因子库（`factor_library/factorZoo`）里的值是长表；训练脚本读的是宽表 Feather：

```text
date, code, F001, F002, …
```

`export_library_features.py` 负责把库中全部 **active** 因子导出成这种宽表。  
同目录下的 `compute_factor_features.py` 是另一条路径：按 `formulas/*.csv` 从字段批次现算，不经过因子库。

## export_library_features.py

从正式因子库导出 `date, code, F*` Feather。daily 与 morning 因子合并到同一张表。

### 环境

脚本会把 `/home/wzw/Quant` 加入 `sys.path`，一般直接用系统 `python3` 即可：

```bash
python3 /home/wzw/Quant/factors/export_library_features.py --date 2026-08-21
```

若 `import factor_library` 失败，先设置：

```bash
export PYTHONPATH=/home/wzw/Quant
```

依赖：`pandas`、`pyarrow`、`numpy`。

### 常用命令

```bash
# 单日（执行日）
python3 /home/wzw/Quant/factors/export_library_features.py \
  --date 2026-08-21

# 闭区间
python3 /home/wzw/Quant/factors/export_library_features.py \
  --start 2021-01-01 \
  --end 2026-08-21

# 指定输出路径
python3 /home/wzw/Quant/factors/export_library_features.py \
  --date 2026-08-21 \
  --out /tmp/sz_features.fea

# 指定因子库根目录（默认 factor_library/factorZoo）
python3 /home/wzw/Quant/factors/export_library_features.py \
  --date 2026-08-21 \
  --library-root /home/wzw/Quant/factor_library/factorZoo
```

`--date` 与 `--start/--end` 不能同时使用。日期支持 `YYYY-MM-DD` 或 `YYYYMMDD`。

### 默认输出

不传 `--out` 时写到 `factors/features/`：

| 模式 | 文件名 |
| --- | --- |
| 单日 | `sz_{n}_{YYYYMMDD}.fea` |
| 区间 | `sz_{n}_{start}_{end}.fea` |

`{n}` 是当时库中 active 因子个数。相对路径的 `--out` 也会接到 `factors/features/` 下。

例：74 个因子、单日 `2026-08-21` → `factors/features/sz_74_20260821.fea`。

### 导出规则

- 只导出 `status=active` 的因子；同一 `factor_id` 取最高 `version`。
- 列名由库编号映射：`FL000001` → `F001`（三位数字）。
- `date` 是**执行日**，与 `label_1` 对齐（daily 已在入库时做 T-1 移位，本脚本不再移位）。
- 行集合 = daily 与 morning 两套 canonical index 在窗口内的 **并集**。某因子在该行没有值则为 NaN。
- 单日导出用 Parquet 谓词下推，避免把每个因子的全历史读进内存；区间导出按因子逐个扫窗口。

### 参数

| 参数 | 说明 |
| --- | --- |
| `--date` | 单个执行日 |
| `--start` / `--end` | 闭区间，需同时给出 |
| `--out` | 输出 `.fea` 路径 |
| `--library-root` | 因子库根目录，默认 `factor_library/factorZoo` |

### 下游

导出文件可直接给 `mresearch/run.py --features`：

```bash
python3 /home/wzw/Quant/mresearch/run.py \
  --arch mlp \
  --features sz_74_20260821 \
  --model-name MLP_74
```

`--features` 可以是 `factors/features/` 下的文件名（不含 `.fea`），也可以是绝对路径。
