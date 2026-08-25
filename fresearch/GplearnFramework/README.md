# GplearnFramework（Quant 改造版）

遗传规划因子挖掘，直接生成因子库临时候选，不再生成独立的 GP 公式 JSON。

## 输入 / 输出

| | 路径 |
|---|---|
| 字段 | `data/fields/bs5m_v2/`（`FeaStockData`） |
| Label | `label/label_1.fea` |
| 临时因子 | `factor_library/tmp/{001,002,...}/metadata.json` |
| 验证结果 | 同一目录下的 `validation_report.json`、指标 CSV 和评估图 |

挖掘窗口默认：**2021-01-04 ~ 2022-12-31**。

## 运行

```bash
cd /home/wzw/Quant/fresearch
./run_gplearn_formal.py --smoke
./run_gplearn_formal.py

# 后台（与 RL 常用挂法一致）
nohup ./run_gplearn_formal.py > /tmp/gp_formal.log 2>&1 &

# 看进度
cat /home/wzw/Quant/factor_library/tmp/.gp_progress/seed_*.json
```

Formal 默认（生产向）：

| 参数 | 值 | 说明 |
|------|-----|------|
| populations | 128 | 每代个体数 |
| gens | 32 | 进化轮数（另含初始代） |
| tournament_size | 20 | 须 \< pop |
| p_mutation | 0.2 | 非精英个体的实际变异概率 |
| ic_thres | 0.03 | IC 绝对值过检阈值 |
| rank_ic_thres | 0.03 | RankIC 过检阈值 |
| max_factors | 100 | 一次正式启动最多输出的因子数 |
| factor_input_ratio | 1.0 | 使用全部字段叶子 |
| 落盘 | 每代仅**过检冠军** | 精英保留；按表达式去重后生成临时因子并自动验证 |

单 seed 评估量约 `128×33 ≈ 4224` 次，三 seed 量级约 1～数小时（视 GPU）。

或直接：

```bash
PYTHONPATH=alphagen:GplearnFramework \
  alphagen/.venv/bin/python GplearnFramework/scripts/gp.py --smoke
```

## 说明

- 算子：原 `ts_*` / `cs_*` 已在 `alphagen/data/gp_operators.py` 实现，并可被 `ExpressionParser` 解析
- 过检：必须同时满足 `abs(IC) >= ic_thres` 和 `abs(RankIC) >= rank_ic_thres`，不再使用 hedgeret
- 适应度：`score = max(|IC|, |RankIC|) - length * parsimony`（style 忽略）
- 方向：负 IC 因子的 `longret` 使用底部分组收益，不再对顶部收益取负
- 元数据：`source_type="gp"`、`field_batch="bs5m_v2"`、`availability="daily"`，并自动计算 `expression_hash`
- 编号：扫描 `factor_library/tmp` 的数字目录，使用最大编号加一，并通过原子建目录避免并发冲突
- 验证：GP 运行期间监控 `factor_library/tmp`，每发现一个完整的 `metadata.json` 就异步启动 `factor_library.validate_candidate`；GP 主流程不等待验证结果，也不根据指标判定因子。成功生成 `validation_report.json`，脚本执行错误时生成 `validation_error.json`，不会删除候选因子
