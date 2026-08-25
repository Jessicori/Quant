# factor_library

`factor_library/factorZoo` 是项目独立的正式因子注册与因子值存储层。当前不改动
`factors/`、RL、GP 或模型训练流程。

`factor_library/tmp` 只存放待验证的临时因子；Python 脚本留在
`factor_library/` 根目录；正式注册表、Parquet 值文件、增量文件、索引和
可视化清单统一存放在 `factor_library/factorZoo/`。

## 生命周期

```text
candidate -> validated -> materializing -> active
                         └──────────────> rejected
active -> deprecated
```

候选因子先以 `TMP-YYYYMMDD-xxxx` 登记，记录完整元数据和验证结果。验证通过后，
`FactorLibrary.promote_candidate()` 在注册表中分配正式 `factor_id/v1`，写入 Parquet
值文件，再将状态置为 `active`。同一逻辑因子发生公式、字段、label、窗口或计算
结果变化时，创建新版本，不覆盖旧版本。

## 元数据示例

```python
metadata = {
    "name": "早盘量价反转",
    "meaning": "描述早盘成交行为的短期反转强度",
    "formula": "your_original_expression(...)",
    "source_type": "rl",       # manual / gp / rl / ai
    "raw_data": "5m",          # 1d / 5m / tick，可与 field_batch 并存
    "field_batch": "bs5m_v2",
    "label_definition": {
        "name": "label_1",
        "date_semantics": "execution_day",
        "horizon": "D_to_D+1",
    },
    "availability": "morning",  # daily / morning
}
```

`availability` 入库时自动生成时间约束：相对于实际执行日 `D`，
`daily` 使用 `D-1` 的完整数据（15:00 后可用），`morning` 使用 `D` 日早盘至
`11:30` 的数据。因子只描述数据可用性，不绑定下单策略或执行时间。
当前 `label_1` 的日期表示实际执行日 `D`，定义为 `D` 日 13:05 入场、
`D+1` 日早盘退出。
因子计算默认覆盖 2021 年至当前日期，不作为正式因子属性列保存。
`raw_data` 对应 `/home/wzw/Quant/data/raw_data/<raw_data>/` 下的原始数据，
`field_batch` 对应 `/home/wzw/Quant/data/fields/<field_batch>/` 下的字段；
公式可以同时引用两者，未使用的一项填写 `null` 或留空。

## 最小使用示例

```python
import pandas as pd

from factor_library import FactorLibrary

lib = FactorLibrary("/home/wzw/Quant/factor_library/factorZoo")
candidate = lib.register_candidate(metadata)
lib.record_validation(
    candidate["source_candidate_id"],
    metrics={"IC": 0.03, "ICIR": 0.5},
    config={"validation_window": "2023"},
    passed=True,
)

values = pd.DataFrame({
    "date": ["20240102", "20240102"],
    "code": ["sz.000001", "sz.000002"],
    "value": [0.1, -0.2],
})
lib.promote_candidate(candidate["source_candidate_id"], "FL000001", values)

lib.export_fea(
    members=[("FL000001", 1)],
    availability="morning",
    start="20240102",
    end="20240102",
    output="/tmp/factors.fea",
)
```

因子值内部使用长表 Parquet，物理路径按
`factorZoo/values/<daily|morning>/<factor_id>/v<n>.parquet` 组织；
模型导出时才转换为 `date, code, F*` 宽表。

## 因子库可视化清单

`factor_library/factorZoo/factors.json` 是当前注册表快照，包含因子数量、
active 因子数量及各因子的基础属性。手动刷新清单：

```bash
python3 -m factor_library.manifest
```

正式入库、验证状态变更和版本创建会自动尝试刷新该 JSON。

## 临时因子验证

临时因子的验证窗口由 `metadata.json` 中的 `validation_config` 指定。不传
`--metadata` 时默认验证 `tmp/001+`（跳过示例 `000` 和已有验证结果的候选）：

```bash
python3 -m factor_library.validate_candidate

python3 -m factor_library.validate_candidate \
  --metadata /home/wzw/Quant/factor_library/tmp/001/metadata.json
```

脚本会把每日因子值、每日/月度指标、验证报告和三张评估图写入临时因子目录。
标签默认读取 `label_definition.path`，也可用 `--label-path` 覆盖。
当前版本只直接支持日频 `raw_data=1d` 和已聚合的 `field_batch`；
5m/tick 需要先完成日内聚合。

## 审核通过后正式入库

确认临时因子审核通过后执行：

```bash
python3 -m factor_library.ingest_candidate \
  /home/wzw/Quant/factor_library/tmp/001
```

脚本会自动分配正式 `factor_id`，读取验证报告中的验证集 IC、ICIR 和缺失率，
并将因子值计算范围设为 2021 年至当前日期。验证窗口内已经生成的
`validation_values.fea` 会直接复用，只重新计算验证窗口之外的日期。
`validation_config` 只用于临时验证，不会写入正式因子属性。
