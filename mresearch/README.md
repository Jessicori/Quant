# mresearch

模型相关指令。训练、回测、融合摘自 `docs/文件说明.md`。

```bash
# 模型训练（默认 MLP；双卡 fold0-1→cuda:0，fold2-3→cuda:1；支持断点续训）
# 不传 --seed 时固定为 42；权重名带 _seed{N}，换种子不会续用另一套权重
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/mresearch/run.py \
  --arch resnet \
  --devices cuda:0,cuda:1 \
  --features sz_240_20220101_20251231 \
  --model-name ResNet_240 \
  --seed 42

mkdir -p /home/wzw/Quant/mresearch/model/MLP_M22
nohup /home/wzw/Quant/fresearch/alphagen/.venv/bin/python -u \
  /home/wzw/Quant/mresearch/run.py \
  --arch mlp \
  --devices cuda:0,cuda:1 \
  --features sz_M22_20220101_20251231 \
  --label label_3 \
  --model-name MLP_M22 \
  --seed 42 \
  > /home/wzw/Quant/mresearch/model/MLP_M22/nohup.log 2>&1 &

tail -f /home/wzw/Quant/mresearch/model/MLP_M22/nohup.log

# 回测（读 model/{name}/{name}.pkl；结果 → results/{name}/）
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/mresearch/backtest.py \
  --model ResNet_314

# 重复回测更新同目录中的回测文件；可用 --out-dir 指定其他目录

# 融合
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/mresearch/fuse.py \
  --models ResNet_314 XGB_314 --name ResXGB_314

# 中性化（行业 + 市值 + beta；写出 model/{model}_neu/{model}_neu.pkl）
# 依赖 mresearch/cache/style/ 暴露缓存（先跑 attribution/styles.py）
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/mresearch/neutralize.py \
  --model ResXGB_328_22

# 指定输出名，或覆盖已有结果
/home/wzw/Quant/fresearch/alphagen/.venv/bin/python \
  /home/wzw/Quant/mresearch/neutralize.py \
  --model ResXGB_328_22 --name ResXGB_328_22_neu --force
```

## 纯特征推理（2026-10-06，步骤 2）

`FeatureStore` 只加载 `date,code,F*`，`get_x(date)` 不访问标签。训练继续使用继承它的 `FeatureLabelStore.get_xy*()`，保留标签缺失过滤，并排除无穷标签。
预测保留当日特征表中的所有代码，包括全特征缺失的行；延续原截面 MAD/zscore 和缺失填零规则，同时报告 `n_all_features_missing`。重复 `(date,code)` 特征行直接报错。

固定权重的独立入口不调用训练、不需要标签文件：

```bash
python3 mresearch/predict.py \
  --features /absolute/path/features.fea \
  --checkpoints /absolute/path/fold0.pkl /absolute/path/fold1.pkl \
  --calendar label/meta/trade_calendar.json \
  --start 20260105 --end 20260109 --arch mlp \
  --mlp-hidden 256,128,64 --device cpu \
  --out-dir mresearch/results/my_feature_only_run
```

权重由调用者显式指定，架构及因子顺序必须对应；ResNet 可用 `--resnet-stem`、`--resnet-dims`，XGB 用 `--arch xgb`。本入口只验证当前推理行为，不证明已有权重满足尚未实施的训练时间协议。

输出目录必须不存在，包含 `scores.pkl`、`coverage.csv`、`inference.json`。预测日期为请求区间、日历和特征日期的交集。可选 `--evaluation-label /absolute/path/label.fea` 在分数保存后单独生成 `evaluation.csv`，报告预测数、可评价数、覆盖率、IC/RankIC；评价缺失不会反向删除预测。

季度 `run_pipeline` 已接入同一个 `predict_dates()`：

- 推理日期取特征日期，评分取 `get_x()`，最新无标签日仍可评分。
- 权重文件名的日期边界来自请求的季度日历，不再受标签/特征尾端影响；旧的截短边界权重不会自动改名或匹配，可通过独立入口显式使用。
- 预测附带 `prediction_protocol=feature_only_v1`。目标路径已有旧协议分数时，启动即拒绝，需换新模型输出目录，旧分数不覆盖。
- 对本次请求的季度重新推理，不按旧分数“已有日期”跳过；本次请求的季度结果写入输出。同协议的后续运行若仅请求部分季度，也只输出本次请求范围。
- 推理从当前原始特征截面重新标准化，不读旧训练缓存；训练缓存和权重的完整指纹/复用策略尚未落实。
- 保存 `prediction_coverage.csv` 及独立的 `prediction_evaluation.csv`。

用户确认的步骤3日期规则已实施，详见下文。当前分数仍带 `training_timing_verified=False`：个股退出顺延按用户要求保留，供应商历史到达时间未审计；内部折间不增加隔离。本次未运行真实模型重训，不能将已有权重重新评分称为框架全部修复后的结果。

### label_2 季度末样本（2026-10-06，步骤 3 的最小修正）

用户确认保留一日标签的季度滚动、四折和训练配方，只删除测试季前最后一个交易日的未成熟样本。对输入文件名为 `label_2.fea` 的公共季度流程，按交易日历找到测试窗口首日前最后一个交易日，统一从拟合和早停验证移除；末日即使在完整历史标签中有限，也不会进入模型选择。最后一天已经缺失时，不额外删除倒数第二天。

验证日期限定在同一历史样本池，防止按完整季度重新构造验证时恢复被删除的日期。标签仍按原执行日对齐，测试季的预测日期不受影响。此最小规则假定剩余成熟标签所需数据在模型准备时已可得；不新增供应商历史到达假设，也未对 label_3 应用该规则。重命名的标签长表需先显式确定标签种类，本规则不会按收益值猜测其定义。

权重文件名增加 `label2_drop_unmatured_tail_v1` 后缀，分数记录相同的 `training_date_policy`。旧权重保留；已有输出分数缺少该训练规则标识时，启动即要求新模型目录。完整代码/数据/配置指纹策略仍未实施。

此项通过合成数据和固定权重检查，不曾启动真实重训；`training_timing_verified=False` 继续保留，避免将这一日边界修复误作完整历史数据时点审计。

### label_3 历史月移与整日删除（2026-10-06，用户确认的步骤 3 规则）

对输入文件名为 `label_3.fea` 的公共季度流程，训练和早停验证的每个历史季度统一前移一个自然月：Q1 对应上年12月/本年1、2月，Q2 对应3、4、5月，Q3 对应6、7、8月，Q4 对应9、10、11月。历史八季度整体保留连续窗口，最早新增月份也包含在请求范围内；原样本执行日和特征/标签对应不改写，真正测试季度不移动。

使用完整交易日历计算执行日 T 的正常 T+21 退出日。若正常退出日为测试首日或更晚，则整天从训练和早停验证移除；没有正常退出日历信息也不纳入。先删日期，再由原 `get_xy*()` 取样及标准化，不做逐股成熟过滤。

**个股因缺价等原因实际退出顺延，按用户明确要求不参与成熟筛选。** 日期通过正常21日检查后，该日有限标签继续按原规则使用；原本缺失或无穷标签的处理仍由现有取样接口负责。训练不读取逐股时间附表，不因某只股票顺延而删除它或额外删除整天。这是有明确例外的规则，不宣称全部实际退出区间都早于测试季。

新政策标识为 `label3_month_shift_normal21_whole_day_v1`，写入权重名和分数属性；旧规则分数要求换新输出目录，旧权重不会自动续用。`training_dates.json` 记录各季请求区间、按正常退出日删除的日期、缺特征/标签的日期、实际历史日期及每折训练/验证日期。输出同时注明 `label3_individual_exit_extensions=retained_by_user_policy`；`training_timing_verified=False` 保留。

本次没有重训。已只读核对 OOS `MLP_22` 的现有特征表 `sz_22_20240101_20260831.fea`：实际覆盖 2024-01-02 至 2026-08-31，平移后预测 2026Q1 需要的 2023-12 共21个交易日缺失。代码会记录缺失，正式重建前需要补齐对应特征，不能将缺月窗口报告成完整八季。本次未自动导出或重建特征。

## 研究回测与执行状态（2026-10-06，步骤4、5）

原回测指令及资金档不变，结果直接写 `results/{model}/`，重复运行更新同名回测文件；可用 `--out-dir /absolute/path/results`指定其他目录。OOS同样直接写 `OOS/results/{model}/`。输出保持原文件结构：三档 `daily_{tag}.pkl`和净值图、`nav_all.png`、`summary.csv`、`quarterly.csv`、`heatmap.png`、请求窗口分数CSV与 `meta.json`。不创建协议子目录，不单独输出holding/coverage或热图诊断JSON。

- 研究入口只读现行v4金额表，不以标签构建或裁剪可买池；缺表、旧布尔表、重复键及非法金额明确报错，不自动重建。`--rebuild-mask`拒绝执行。
- 候选代码来自有限分数与当时 `can_buy>0` 的交集。缺当日个股盘口记录的股票不买，不因此作废已选组合；整日盘口缺失仍报错。同分按代码稳定排序，未来标签不参与选股。
- `label_2.fea` 使用逐日价格账户：正常次日尝试退出；缺执行价、实际跌停价、无有效买一或未知执行状态则继续持有，资金和仓位保留，满足退出条件后卖出。只用释放的现金和空余名额选当天Top N，新增持仓按实际入选数量等分可用现金。没有信号日不新增买入，仍按日历处理已有持仓和估值。
- 公共 `scripts/execution.py` 读取严格13:05 bar open作为原13:00价格代理，取消后续下午bar回退；执行状态只取当日13:00及此前最近tick，快照超过60秒即为未知。直接使用tick的 `high_limited/low_limited`，不按固定比例推测ST或除权日限价。v4午前金额仍作为候选门槛，买入还需执行时点非涨停且有有效卖一；卖出要求T+1、非跌停且有有效买一。侧金额仅判断是否可交易，不新增成交容量上限或盘口撮合。
- 账户以可分割的复权收益单位记账，费用/滑点为0，不是实际整手股票账户。整日tick或5分钟价格源缺失、整日无有效原价或复权价格均明确报错，不能误报空仓；个股缺项记未知，缺复权不再默认1。所有资金档共享内存快照，不复用旧价格pickle缓存，也不写新行情缓存。交换时间及价格代理不证明供应商历史到达时间。
- 缺个股价格或复权期间使用最近有效复权价格暂估，不释放资金、不结算为0；恢复报价时累计价格变化进入当期收益。跌停或空买一时若有有效价格，仍按当前价更新市值，卖不出本身不会触发缺价暂估。期末未退出持仓在 `meta.json` 保留；`account_liquidated=False` 与价格估值是否完整分别记录。暂估期间指标可计算，但 `return_estimated`、`n_estimated_days`、`valuation_verified=False`、`evaluation_complete=False` 明示限制，不能当作已核实清算收益。收益连乘与账户权益逐日对账。
- 价格账户需要请求窗口末日之后一个交易日的日历和行情，以计算末日买入的下一估值期；不会读取之后的价格提前选择今天的股票。标签只用于覆盖统计、IC和热图，修改或删除未来标签不改变账户。
- 其他标签文件继续使用标签事后评价路径：先选Top N、按实际入选数量等权，最后附标签收益。入选收益缺失不替补、不重定权、不填零；组合收益/PnL为NaN，连续净值在首个缺口停止，对应完整区间统计留空。此路径无有限分数日的收益仍未知；有信号且已知池为空时正常空仓。
- IC独立使用可买候选池中的有限分数/收益配对，不能反向决定持仓。热图只作事后诊断，无可评价日时显示不可用，状态并入meta.json。

协议 `research_selection_v2`只保留在元数据中；一日价格账户记 `return_protocol=execution_deferred_exit_v1` 和 `execution_protocol=execution_snapshot_1300_v1`。`meta.json`记录顺延原因、受阻持仓日数、未退出持仓及执行数据限制；同一笔持仓可能先缺价再跌停，各原因数量不能直接相加。标签文件缺失时价格账户仍运行，IC/热图显示不可评价。旧推理已删除的分数无法由本步恢复；完整输入指纹、长标签收益期限、费用收益归属及初始本金回撤仍待处理。`trade`已接入共享执行状态并按真实股数/原价记账，归因和中性化尚未同步。最新进度统一见 `docs/更新说明/48_20261006.md`。
