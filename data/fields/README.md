# fields（字段）

四个数据集的字段面板。日期一律是**源日**，不做执行日移位。各面板列和输入见子目录 README：

| 数据集 | 面板 | 说明 |
| --- | --- | --- |
| [5m](5m/README.md) | `morning_v1`、`daily_v1` | 未复权 5 分钟聚合 |
| [tick](tick/README.md) | `morning_v1`、`daily_v1` | 未复权 tick 聚合 |
| [financial](financial/README.md) | `daily_v1`、`daily_v2` | 财务日频，无 morning |
| [industry](industry/README.md) | `daily_v1` | 行业日频，无 morning |

```text
data/fields/
  update_fields.py
  5m/{morning_v1/morning,daily_v1/daily}/{YYYYMMDD}.fea
  tick/{morning_v1/morning,daily_v1/daily}/{YYYYMMDD}.fea
  financial/{daily_v1,daily_v2}/daily/{YYYYMMDD}.fea
  industry/daily_v1/daily/{YYYYMMDD}.fea
```

---

## 日更入口

脚本：`data/fields/update_fields.py`  
用 `fresearch/alphagen/.venv` 的 Python。串行调用各数据集自己的 `scripts/update_fields.py`，每条都带 `--overwrite`。某一条失败就停，后面的不跑。`--date` 不传时用上海时区的当天，并原样传下去（`YYYYMMDD` 和 `YYYY-MM-DD` 都可以）。不会走多年回补。

- `morning`：固定两条，`5m/morning_v1` 和 `tick/morning_v1`。
- `daily`：先看当天午盘文件在不在。缺哪个就把对应 morning 补在前面，然后固定跑五个日频面板。两份午盘都在是 5 条，缺一份是 6 条，都缺是 7 条。

午盘是否已更，只看这两个文件：

- `5m/morning_v1/morning/{YYYYMMDD}.fea`
- `tick/morning_v1/morning/{YYYYMMDD}.fea`

```bash
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/data/fields/update_fields.py morning --date 20260923

/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/data/fields/update_fields.py daily --date 20260923
```

`morning --date 20260923` 实际依次执行：

```bash
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/data/fields/5m/scripts/update_fields.py \
  --panel morning_v1 --overwrite --date 20260923
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/data/fields/tick/scripts/update_fields.py \
  --panel morning_v1 --overwrite --date 20260923
```

`daily --date 20260923` 在两份午盘都缺时，前面再加上面两条，然后依次执行：

```bash
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/data/fields/5m/scripts/update_fields.py \
  --panel daily_v1 --overwrite --date 20260923
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/data/fields/tick/scripts/update_fields.py \
  --panel daily_v1 --overwrite --date 20260923
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/data/fields/financial/scripts/update_fields.py \
  --panel daily_v1 --overwrite --date 20260923
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/data/fields/financial/scripts/update_fields.py \
  --panel daily_v2 --overwrite --date 20260923
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/data/fields/industry/scripts/update_fields.py \
  --panel daily_v1 --overwrite --date 20260923
```

已有的那份午盘不会重跑。历史回补仍走各数据集自己的 `scripts/update_fields.py`，不要用本入口。
