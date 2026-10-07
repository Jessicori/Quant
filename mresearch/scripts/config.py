"""mresearch 路径与超参配置。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

QUANT_ROOT = Path("/home/wzw/Quant")
MRESEARCH_ROOT = QUANT_ROOT / "mresearch"


@dataclass
class Config:
    # ---- 输入 ----
    features_path: Path = QUANT_ROOT / "factors" / "features" / "bs5m_v2_dedup.fea"
    label_path: Path = QUANT_ROOT / "label" / "label_2.fea"
    calendar_path: Path = QUANT_ROOT / "label" / "meta" / "trade_calendar.json"

    # ---- 输出 ----
    model_name: str = "MLP_bs5m_v2"
    model_root: Path = MRESEARCH_ROOT / "model"
    cache_root: Path = MRESEARCH_ROOT / "cache"

    # ---- 网络 ----
    arch: str = "mlp"  # mlp | resnet | xgb
    mlp_hidden: List[int] = field(default_factory=lambda: [256, 128, 64])
    mlp_dropout: float = 0.1
    # ResNet: input → BN → Linear → stem → ResBlock(stem→d0) → ... → Dropout → 1
    resnet_stem: int = 256
    resnet_dims: List[int] = field(default_factory=lambda: [128, 64])
    resnet_dropout: float = 0.2
    # XGB: Ubiquant 式 XGBRegressor(MSE)；标签与 MLP 相同（MAD+zscore 连续 y）
    # 早停与 MLP 相同：label_3 为 Rank IC，其他标签为 IC + Top。patience 按树数
    # 超参面向 ~200 维、多窗口共线（旧 40 维是 depth=6 / colsample=0.8 / min_child=1）
    xgb_objective: str = "reg:squarederror"
    xgb_relevance_bins: int = 31  # unused; kept so old configs still construct
    xgb_n_estimators: int = 500
    xgb_max_depth: int = 4
    xgb_learning_rate: float = 0.03
    xgb_subsample: float = 0.7
    xgb_colsample_bytree: float = 0.3
    xgb_min_child_weight: float = 20.0
    xgb_reg_lambda: float = 3.0
    xgb_early_stopping_rounds: int = 50
    xgb_n_jobs: int = -1

    # ---- 滚动窗口 ----
    # 训练可用季度池（需覆盖 test 前 8 季）
    season_list: List[str] = field(
        default_factory=lambda: [
            "2021Q1", "2021Q2", "2021Q3", "2021Q4",
            "2022Q1", "2022Q2", "2022Q3", "2022Q4",
            "2023Q1", "2023Q2", "2023Q3", "2023Q4",
            "2024Q1", "2024Q2", "2024Q3", "2024Q4",
            "2025Q1", "2025Q2", "2025Q3", "2025Q4",
        ]
    )
    # 模型 IS：2024–2025 共 8 个季度
    test_seasons: List[str] = field(
        default_factory=lambda: [
            "2024Q1", "2024Q2", "2024Q3", "2024Q4",
            "2025Q1", "2025Q2", "2025Q3", "2025Q4",
        ]
    )
    train_lookback_seasons: int = 8
    n_valid_folds: int = 4  # 每折 2 个季度

    # ---- 训练 ----
    cuda_device: str = "cuda:0"  # 推理默认卡；单卡模式也用它
    # 双卡并行：fold0-1 → devices[0]，fold2-3 → devices[1]
    train_devices: List[str] = field(default_factory=lambda: ["cuda:0", "cuda:1"])
    parallel_folds: bool = True
    lr: float = 5e-3
    max_epochs: int = 50
    early_stop_patience: int = 5
    batch_size: int = 1  # 按日 batch
    made_k: float = 5.0  # 特征与训练标签的截面 MAD 截断倍数；验证 IC 仍用原始 y
    seed: int = 42

    # ---- 验证 / 简易回测（无 can_trade_amt 时用等权 top）----
    valid_top_pct: float = 0.10
    valid_score_ic_weight: float = 1.0
    valid_score_top_weight: float = 10.0

    # 可选：跳过异常区间（默认空；需要时自行填 YYYYMMDD）
    drop_dates: List[str] = field(default_factory=list)

    # smoke：只跑一个季度、少量 epoch
    smoke: bool = False
    smoke_epochs: int = 2

    @property
    def model_dir(self) -> Path:
        return self.model_root / self.model_name

    @property
    def cache_dir(self) -> Path:
        stem = self.features_path.stem
        return self.cache_root / stem

    def ensure_dirs(self) -> None:
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def resolve_device(self) -> str:
        import torch

        if self.cuda_device.startswith("cuda") and torch.cuda.is_available():
            return self.cuda_device
        return "cpu"

    def resolve_train_devices(self) -> List[str]:
        """训练用设备列表；并行关闭或仅 1 卡时退化为单设备。"""
        import torch

        if not self.parallel_folds or not torch.cuda.is_available():
            return [self.resolve_device()]

        n = torch.cuda.device_count()
        out: List[str] = []
        for d in self.train_devices:
            if d.startswith("cuda:"):
                idx = int(d.split(":")[1])
                if idx < n:
                    out.append(d)
            elif d == "cpu":
                out.append(d)
        if len(out) < 2:
            return [self.resolve_device()]
        return out


def build_config(
    features: Optional[str] = None,
    label: Optional[str] = None,
    model_name: Optional[str] = None,
    device: Optional[str] = None,
    devices: Optional[str] = None,
    arch: Optional[str] = None,
    mlp_hidden: Optional[str] = None,
    smoke: bool = False,
    no_parallel: bool = False,
    seed: Optional[int] = None,
) -> Config:
    cfg = Config(smoke=smoke)
    if features:
        p = Path(features)
        if not p.is_absolute():
            p = QUANT_ROOT / "factors" / "features" / p
        if p.suffix != ".fea":
            p = p.with_suffix(".fea")
        cfg.features_path = p
    if label:
        p = Path(label)
        if not p.is_absolute():
            p = QUANT_ROOT / "label" / p
        if p.suffix != ".fea":
            p = p.with_suffix(".fea")
        cfg.label_path = p
    if mlp_hidden:
        dims = [int(x) for x in mlp_hidden.split(",") if x.strip()]
        if not dims:
            raise ValueError(f"mlp_hidden is empty: {mlp_hidden!r}")
        cfg.mlp_hidden = dims
    if arch:
        cfg.arch = arch.lower().strip()
    if model_name:
        cfg.model_name = model_name
    elif arch and not model_name:
        # 未显式指定目录名时，按架构命名，避免与旧 ResNet 产物混写
        cfg.model_name = f"{cfg.arch.upper()}_bs5m_v2"
    if device:
        cfg.cuda_device = device
        # 单卡覆盖：关闭并行
        if "," not in device:
            cfg.parallel_folds = False
            cfg.train_devices = [device]
    if devices:
        cfg.train_devices = [x.strip() for x in devices.split(",") if x.strip()]
        cfg.parallel_folds = len(cfg.train_devices) >= 2
        cfg.cuda_device = cfg.train_devices[0]
    if no_parallel:
        cfg.parallel_folds = False
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"seed must be an integer >= 0, got {seed!r}")
        cfg.seed = seed
    if smoke:
        cfg.test_seasons = cfg.test_seasons[:1]
        cfg.max_epochs = cfg.smoke_epochs
        # 只跑第 0 折（仍用前 2 季做 valid，避免 train 被掏空）
        cfg.n_valid_folds = 1
        cfg._smoke_single_fold = True  # type: ignore[attr-defined]
    return cfg
