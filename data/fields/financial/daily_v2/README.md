# financial/daily_v2 — 财务扩展比率

在 `daily_v1` 的 36 列之外另写 14 列。不改 `daily_v1` 的脚本、目录和已有 `.fea`。

文件名中的日期 T 仍是源日：只用 `ACTUAL_ANN_DATE ≤ T` 的报表。TTM、单季、`g(a,b)=(a−b)/|b|` 与 v1 相同。这里落的是原始比率，不做截面市值中性。中性化留在因子层，用已有的 `CSNeutralize(..., Log(f_mkt_cap))`。

不含资产周转率水平（v1 已有 `f_ato`），不含自由现金流收益率（v1 已有 `f_fcfp`）。BP 对 ROE 的残差要整组股票一起回归，用 v1 的 `f_bp`、`f_roe`、`f_mkt_cap`，不写进本批。

## 字段（14）

| 类 | 字段 |
| --- | --- |
| 盈利变化 | `f_npm` `f_roe_chg` `f_gpm_chg` `f_ato_chg` |
| 成长 | `f_gp_yoy` `f_eq_yoy` `f_np_sq_yoy_acc` `f_np_ded_sq_yoy_acc` |
| 杠杆 | `f_da_chg` `f_ibd_ta` |
| 质量 / 超预期 | `f_nr_share` `f_sue_rev` `f_sue_np_ded` |
| 投资 | `f_asset_yoy_vol` |

`f_ibd_ta` 只在 `COMP_TYPE_CODE=1` 的一般工商业有值。`f_asset_yoy_vol` 是最近 8 个季度总资产同比的标准差（样本标准差）。`f_sue_rev` / `f_sue_np_ded` 与 v1 的 `f_sue` 一样，要 8 个历史意外齐全。

公式见 `meta/field_catalog.json`。

## 计算

历史回补还没跑。单日：

```bash
python3 /home/wzw/Quant/data/fields/financial/daily_v2/compute_daily_fields.py \
  --date 2026-04-30 --overwrite
```

只跑这一批、不碰到 v1：

```bash
python3 /home/wzw/Quant/data/fields/financial/scripts/update_fields.py \
  --panel daily_v2 --date 2026-04-30 --overwrite
```

`update_fields.py` 不带 `--panel` 时会扫到每一个 `daily_v*`，其中包含 v1。

测试：

```bash
python3 -m pytest tests/test_financial_daily_v2.py
```
