# AlphaGen 参数（bs5m_v1）

> 用途：记录基于 `data/fields/bs5m_v1` 第一批字段挖因子的正式 RL 配置。  
> 下次跑 AlphaGen 时对照本文修改参数，再执行 `fresearch/run_alphagen_formal.py`。

---

## 1. 数据与产出路径


| 项           | 路径                                           | 说明                       |
| ----------- | -------------------------------------------- | ------------------------ |
| 字段（x）       | `/home/wzw/Quant/data/fields/bs5m_v1/daily/` | 40 列日频 fea，2021–2023     |
| Label（y）    | `/home/wzw/Quant/data/fields/bs5m_v1/label/` | 列 `code, y`              |
| 公式产出        | `/home/wzw/Quant/data/formulas/bs5m_v1/`     | 基于 bs5m 字段 v1 挖出的 ag* 公式 |
| TensorBoard | `data/formulas/bs5m_v1/tensorboard/`         | 训练曲线（浏览器查看）              |


**语义**：`fields/bs5m_v1` = 输入字段批次；`formulas/bs5m_v1` = 在该字段集上产出的因子公式。

---



## 2. 正式跑超参（当前定稿）



### 2.1 数据与任务


| 参数                   | 值                           | 说明                           |
| -------------------- | --------------------------- | ---------------------------- |
| `use_qlib`           | `False`                     | 使用项目 fea，不用 Qlib demo        |
| `field_root`         | `data/fields/bs5m_v1`       | 字段根目录                        |
| `label_root`         | `data/fields/bs5m_v1/label` | 外部 label                     |
| `formula_root`       | `data/formulas/bs5m_v1`     | 公式 JSON 根目录                  |
| 训练窗                  | **2021-01-01 ~ 2022-12-31** | `MINING_TRAIN`，reward 仅此窗    |
| `max_backtrack_days` | **60**                      | 覆盖 `Ref/Mean(..., 40)` 的因果回看 |




### 2.2 RL 搜索


| 参数                      | 值            | 说明                 |
| ----------------------- | ------------ | ------------------ |
| `pool_capacity`         | **20**       | 单次 run 最多保留 20 条公式 |
| `random_seeds`          | **0, 1, 42** | 3 次独立 run          |
| `steps`                 | **250_000**  | pool=20 时默认步数      |
| `use_llm`               | `False`      | 不用 LLM             |
| `alphagpt_init`         | `False`      | 不用 LLM 初始池         |
| `save_model_checkpoint` | `False`      | 不保存 PPO 权重，只导出公式   |




### 2.3 PPO / Pool（一般不改）


| 参数                                  | 值                           |
| ----------------------------------- | --------------------------- |
| Policy                              | MaskablePPO + LSTMSharedNet |
| `n_layers` / `d_model` / `dropout`  | 2 / 128 / 0.1               |
| `gamma` / `ent_coef` / `batch_size` | 1.0 / 0.01 / 128            |
| Pool 类型                             | `MseAlphaPool`              |
| `l1_alpha`                          | `5e-3`                      |
| `ic_lower_bound`                    | `None`                      |




### 2.4 公式语言空间（一般不改）


| 项                    | 值                                     |
| -------------------- | ------------------------------------- |
| 输入 token             | 40 个 `FieldFeatureType` 字段            |
| `MAX_EXPR_LENGTH`    | 15                                    |
| `MAX_EPISODE_LENGTH` | 256                                   |
| `DELTA_TIMES`        | 1, 5, 10, 20, 40                      |
| `OPERATORS`          | Abs, Log, 四则, Ref, Mean, Std, Corr, … |


---



## 3. 产出说明

一次 seed run 产出目录示例：

```text
data/formulas/bs5m_v1/bs5m_v1_20_0_20260802xxxxxx_rl/
  latest_formulas.json
  250000_steps_formulas.json
```

`latest_formulas.json` 内每条 `factors[i]`：


| 字段       | 含义                          |
| -------- | --------------------------- |
| `id`     | `ag001`, `ag002`, …（因子编号）   |
| `expr`   | 公式字符串，如 `$turnover_1d`      |
| `ic`     | 该公式在训练窗的单因子 IC              |
| `weight` | pool 线性组合权重（**仅挖因子用，部署不用**） |


3 个 seed 最多 **60 条候选公式**，2023 筛选后再留 F*。

---



## 4. 运行方式



### 4.1 正式跑（推荐）

```bash
cd /home/wzw/Quant/fresearch
./run_alphagen_formal.py
```

- 终端 **tqdm 进度条** 实时显示 timesteps / pool_ic / pool_size
- **不写训练日志文件**；进度通过临时 JSON + 终端刷新
- 可选 TensorBoard：`./run_alphagen_formal.py --tensorboard`



### 4.2 冒烟（改参数对照）


| 参数              | 冒烟   | 正式       |
| --------------- | ---- | -------- |
| `pool_capacity` | 5    | 20       |
| `steps`         | 1000 | 250000   |
| `seeds`         | 0    | 0, 1, 42 |


```bash
./run_alphagen_formal.py --smoke
```



### 4.3 直接调 rl.py（不推荐日常用）

```bash
cd /home/wzw/Quant/fresearch/alphagen
source .venv/bin/activate
PYTHONPATH=. python scripts/rl.py \
  --pool_capacity=20 \
  --random_seeds=0,1,42 \
  --max_backtrack_days=60 \
  --field_root=/home/wzw/Quant/data/fields/bs5m_v1 \
  --label_root=/home/wzw/Quant/data/fields/bs5m_v1/label \
  --formula_root=/home/wzw/Quant/data/formulas/bs5m_v1
```

---



## 5. 修改参数时的检查清单

- [ ] 训练窗仍为 **2021–2022**（未用 2023 label 做 reward）
- [ ] `max_backtrack_days ≥ 60`
- [ ] `field_root` / `label_root` / `formula_root` 三者批次一致（同为 bs5m_v1）
- [ ] 改 `pool_capacity` 时同步改 `steps`（见 rl.py `default_steps` 表）
- [ ] 正式跑前字段 `daily/`、label `label/` 已全量就绪
- [ ] 产出目录 `data/formulas/bs5m_v1/` 有足够磁盘空间

---



## 6. 变更记录


| 日期         | 变更                                                                                       |
| ---------- | ---------------------------------------------------------------------------------------- |
| 2026-08-02 | 初版：pool=20, seeds=0/1/42, steps=250k, backtrack=60, formula_root=`data/formulas/bs5m_v1` |


