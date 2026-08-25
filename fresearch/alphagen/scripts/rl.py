import json
import os
from typing import Optional, Tuple, List, Union
from datetime import datetime
from pathlib import Path
import fire
import torch

import numpy as np
from sb3_contrib.ppo_mask import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback

from alphagen.data.expression import *
from alphagen.data.parser import ExpressionParser
from alphagen.export.formulas import save_formulas
from alphagen.models.linear_alpha_pool import LinearAlphaPool, MseAlphaPool
from alphagen.rl.env.wrapper import AlphaEnv
from alphagen.rl.policy import LSTMSharedNet
from alphagen.utils import reseed_everything, get_logger
from alphagen.rl.env.core import AlphaEnvCore
from alphagen_qlib.calculator import QLibStockDataCalculator
from alphagen_qlib.fea_calculator import FeaStockDataCalculator
from alphagen_qlib.fea_data import FeaStockData, load_label_tensor
from alphagen_qlib.field_features import FieldFeatureType
from alphagen_qlib.stock_data import StockData, initialize_qlib

# LLM extras are optional; only imported when --use_llm / alphagpt_init is enabled.
try:
    from openai import OpenAI
    from alphagen_llm.client import ChatClient, OpenAIClient, ChatConfig
    from alphagen_llm.prompts.system_prompt import EXPLAIN_WITH_TEXT_DESC
    from alphagen_llm.prompts.interaction import InterativeSession, DefaultInteraction
    _LLM_AVAILABLE = True
except ImportError:
    OpenAI = None  # type: ignore
    ChatClient = OpenAIClient = ChatConfig = object  # type: ignore
    EXPLAIN_WITH_TEXT_DESC = None
    InterativeSession = DefaultInteraction = object  # type: ignore
    _LLM_AVAILABLE = False

# Primary deliverable: factor combination formulas (not PPO / trading models)
DEFAULT_FORMULA_ROOT = Path(__file__).resolve().parents[3] / "data" / "formulas_RL" / "bs5m_v2"
DEFAULT_FIELD_ROOT = Path(__file__).resolve().parents[3] / "data" / "fields" / "bs5m_v2"

# Reward / pool IC only on this window — never load 2023+ as training data.
MINING_TRAIN = ("2021-01-01", "2022-12-31")
MINING_SEGMENTS_QLIB = [
    ("2012-01-01", "2018-12-28"),
    ("2019-01-02", "2019-06-28"),
    ("2019-07-01", "2019-12-31"),
    ("2020-01-02", "2020-06-30"),
]


def read_alphagpt_init_pool(seed: int) -> List[Expression]:
    DIR = "./out/llm-tests/interaction"
    parser = build_parser()
    for path in Path(DIR).glob(f"v0_{seed}*"):
        with open(path / "report.json") as f:
            data = json.load(f)
            pool_state = data[-1]["pool_state"]
            return [parser.parse(expr) for expr, _ in pool_state]
    return []


def build_parser(feature_enum=FieldFeatureType) -> ExpressionParser:
    return ExpressionParser(
        Operators,
        ignore_case=True,
        non_positive_time_deltas_allowed=False,
        feature_enum=feature_enum,
        additional_operator_mapping={
            "Max": [Greater],
            "Min": [Less],
            "Delta": [Sub]
        }
    )


def build_chat_client(log_dir: str) -> ChatClient:
    logger = get_logger("llm", os.path.join(log_dir, "llm.log"))
    return OpenAIClient(
        client=OpenAI(base_url="https://api.ai.cs.ac.cn/v1"),
        config=ChatConfig(
            system_prompt=EXPLAIN_WITH_TEXT_DESC,
            logger=logger
        )
    )


class CustomCallback(BaseCallback):
    def __init__(
        self,
        save_path: str,
        test_calculators: List[QLibStockDataCalculator],
        verbose: int = 0,
        chat_session: Optional[InterativeSession] = None,
        llm_every_n_steps: int = 25_000,
        drop_rl_n: int = 5,
        save_model_checkpoint: bool = False,
        run_meta: Optional[dict] = None,
        progress_file: Optional[str] = None,
    ):
        super().__init__(verbose)
        self.save_path = save_path
        self.test_calculators = test_calculators
        os.makedirs(self.save_path, exist_ok=True)

        self.llm_use_count = 0
        self.last_llm_use = 0
        self.obj_history: List[Tuple[int, float]] = []
        self.llm_every_n_steps = llm_every_n_steps
        self.chat_session = chat_session
        self._drop_rl_n = drop_rl_n
        self.save_model_checkpoint = save_model_checkpoint
        self.run_meta = run_meta or {}
        self.progress_file = progress_file
        self._total_timesteps = 0

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        if self.chat_session is not None:
            self._try_use_llm()

        self.logger.record('pool/size', self.pool.size)
        self.logger.record('pool/significant', (np.abs(self.pool.weights[:self.pool.size]) > 1e-4).sum())
        self.logger.record('pool/best_ic_ret', self.pool.best_ic_ret)
        self.logger.record('pool/eval_cnt', self.pool.eval_cnt)
        n_days = sum(calculator.data.n_days for calculator in self.test_calculators)
        ic_test_mean, rank_ic_test_mean = 0., 0.
        for i, test_calculator in enumerate(self.test_calculators, start=1):
            ic_test, rank_ic_test = self.pool.test_ensemble(test_calculator)
            ic_test_mean += ic_test * test_calculator.data.n_days / n_days
            rank_ic_test_mean += rank_ic_test * test_calculator.data.n_days / n_days
            self.logger.record(f'test/ic_{i}', ic_test)
            self.logger.record(f'test/rank_ic_{i}', rank_ic_test)
        self.logger.record(f'test/ic_mean', ic_test_mean)
        self.logger.record(f'test/rank_ic_mean', rank_ic_test_mean)
        self._write_progress(status="running")
        # Mid-run: only refresh latest_formulas.json (no intermediate step dumps).
        self.save_checkpoint(final=False)

    def _write_progress(self, status: str = "running") -> None:
        if not self.progress_file:
            return
        payload = {
            "status": status,
            "timesteps": int(self.num_timesteps),
            "total_timesteps": int(self._total_timesteps),
            "pool_size": int(self.pool.size),
            "pool_ic": float(self.pool.best_ic_ret),
            "eval_cnt": int(self.pool.eval_cnt),
            "output_dir": self.save_path,
            **self.run_meta,
        }
        tmp = f"{self.progress_file}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.progress_file)

    def save_checkpoint(self, final: bool = False):
        # Main output: factor combination formulas
        meta = {
            **self.run_meta,
            "num_timesteps": int(self.num_timesteps),
        }
        latest_path = os.path.join(self.save_path, "latest_formulas.json")
        save_formulas(self.pool, latest_path, meta=meta)
        if final:
            step_path = os.path.join(
                self.save_path, f"{self.num_timesteps}_steps_formulas.json"
            )
            save_formulas(self.pool, step_path, meta=meta)
            if self.verbose > 0:
                print(f"Saving final factor formulas to {step_path}")
        elif self.verbose > 1:
            print(f"Updating latest formulas at {latest_path}")

        # Optional: PPO policy checkpoint (not used for deployment scoring)
        if self.save_model_checkpoint and final:
            path = os.path.join(self.save_path, f"{self.num_timesteps}_steps")
            self.model.save(path)  # type: ignore
            if self.verbose > 1:
                print(f"Saving model checkpoint to {path}")

    def show_pool_state(self):
        state = self.pool.state
        print('---------------------------------------------')
        for i in range(self.pool.size):
            weight = state['weights'][i]
            expr_str = str(state['exprs'][i])
            ic_ret = state['ics_ret'][i]
            print(f'> Alpha #{i}: {weight}, {expr_str}, {ic_ret}')
        print(f'>> Ensemble ic_ret: {state["best_ic_ret"]}')
        print('---------------------------------------------')

    def _try_use_llm(self) -> None:
        n_steps = self.num_timesteps
        if n_steps - self.last_llm_use < self.llm_every_n_steps:
            return
        self.last_llm_use = n_steps
        self.llm_use_count += 1
        
        assert self.chat_session is not None
        self.chat_session.client.reset()
        logger = self.chat_session.logger
        logger.debug(
            f"[Step: {n_steps}] Trying to invoke LLM (#{self.llm_use_count}): "
            f"IC={self.pool.best_ic_ret:.4f}, obj={self.pool.best_ic_ret:.4f}")

        try:
            remain_n = max(0, self.pool.size - self._drop_rl_n)
            remain = self.pool.most_significant_indices(remain_n)
            self.pool.leave_only(remain)
            self.chat_session.update_pool(self.pool)
        except Exception as e:
            logger.warning(f"LLM invocation failed due to {type(e)}: {str(e)}")

    @property
    def pool(self) -> LinearAlphaPool:
        assert(isinstance(self.env_core.pool, LinearAlphaPool))
        return self.env_core.pool

    @property
    def env_core(self) -> AlphaEnvCore:
        return self.training_env.envs[0].unwrapped  # type: ignore


def write_run_progress(progress_file: Optional[str], payload: dict) -> None:
    if not progress_file:
        return
    tmp = f"{progress_file}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, progress_file)


def run_single_experiment(
    seed: int = 0,
    instruments: str = "csi300",
    pool_capacity: int = 10,
    steps: int = 200_000,
    alphagpt_init: bool = False,
    use_llm: bool = False,
    llm_every_n_steps: int = 25_000,
    drop_rl_n: int = 5,
    llm_replace_n: int = 3,
    save_model_checkpoint: bool = False,
    formula_root: Optional[str] = None,
    field_root: Optional[str] = None,
    label_root: Optional[str] = None,
    use_qlib: bool = False,
    max_backtrack_days: int = 30,
    progress_file: Optional[str] = None,
):
    reseed_everything(seed)
    device = torch.device("cuda:0")
    field_path = Path(field_root) if field_root else DEFAULT_FIELD_ROOT
    label_path = Path(label_root) if label_root else field_path / "label"

    if use_qlib:
        initialize_qlib("~/.qlib/qlib_data/cn_data")
        segments = MINING_SEGMENTS_QLIB
    else:
        segments = [MINING_TRAIN]

    llm_replace_n = 0 if not use_llm else llm_replace_n
    print(f"""[Main] Starting training process
    Seed: {seed}
    Data mode: {"qlib" if use_qlib else "fea"}
    Field root: {field_path}
    Label root: {label_path} {"(required for IC reward)" if not use_qlib else ""}
    Instruments: {instruments}
    Pool capacity: {pool_capacity}
    Total Iteration Steps: {steps}
    Segments: {segments}
    AlphaGPT-Like Init-Only LLM Usage: {alphagpt_init}
    Use LLM: {use_llm}
    Output: factor combination formulas (save_model={save_model_checkpoint})""")

    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    tag = (
        "agpt" if alphagpt_init else
        "rl" if not use_llm else
        f"llm_d{drop_rl_n}")
    batch_tag = "qlib" if use_qlib else field_path.name
    name_prefix = f"{batch_tag}_{pool_capacity}_{seed}_{timestamp}_{tag}"
    root = Path(formula_root) if formula_root else DEFAULT_FORMULA_ROOT
    save_path = str(root / name_prefix)
    os.makedirs(save_path, exist_ok=True)
    print(f"[Main] Formula output dir: {save_path}")
    print(f"[Main] Mining window (reward): {MINING_TRAIN[0]} ~ {MINING_TRAIN[1]}")
    write_run_progress(
        progress_file,
        {
            "status": "loading",
            "seed": seed,
            "timesteps": 0,
            "total_timesteps": steps,
            "pool_size": 0,
            "pool_ic": 0.0,
            "eval_cnt": 0,
            "output_dir": save_path,
            "pool_capacity": pool_capacity,
            "name_prefix": name_prefix,
        },
    )

    def get_fea_dataset(start: str, end: str) -> FeaStockData:
        return FeaStockData(
            field_root=field_path,
            start_time=start,
            end_time=end,
            max_backtrack_days=max_backtrack_days,
            max_future_days=0,
            device=device,
        )

    def get_qlib_dataset(start: str, end: str) -> StockData:
        return StockData(
            instrument=instruments,
            start_time=start,
            end_time=end,
            device=device,
        )

    if use_qlib:
        close = Feature(FeatureType.CLOSE)
        target_expr = Ref(close, -20) / close - 1

        datasets = [get_qlib_dataset(*s) for s in segments]
        calculators = [QLibStockDataCalculator(d, target_expr=target_expr) for d in datasets]
    else:
        datasets = [get_fea_dataset(*s) for s in segments]
        if not label_path.exists():
            raise FileNotFoundError(
                f"label path not found: {label_path}\n"
                "Provide daily label fea dir or a long-table .fea (date, code, y)."
            )
        calculators = []
        for d in datasets:
            target = load_label_tensor(
                label_root=label_path,
                dates=d._dates,
                stock_ids=d.stock_ids,
                max_backtrack_days=d.max_backtrack_days,
                max_future_days=d.max_future_days,
                device=device,
            )
            calculators.append(FeaStockDataCalculator(d, target=target))

    def build_pool(exprs: List[Expression]) -> LinearAlphaPool:
        pool = MseAlphaPool(
            capacity=pool_capacity,
            calculator=calculators[0],
            ic_lower_bound=None,
            l1_alpha=5e-3,
            device=device
        )
        if len(exprs) != 0:
            pool.force_load_exprs(exprs)
        return pool

    chat, inter, pool = None, None, build_pool([])
    if alphagpt_init:
        pool = build_pool(read_alphagpt_init_pool(seed))
    elif use_llm:
        chat = build_chat_client(save_path)
        inter = DefaultInteraction(
            build_parser(), chat, build_pool,
            calculator_train=calculators[0], calculators_test=calculators[0:0],
            replace_k=llm_replace_n, forgetful=True
        )
        pool = inter.run()

    env = AlphaEnv(
        pool=pool,
        device=device,
        print_expr=True,
        feature_enum=FieldFeatureType,
    )
    checkpoint_callback = CustomCallback(
        save_path=save_path,
        test_calculators=calculators[0:0],
        verbose=1,
        chat_session=inter,
        llm_every_n_steps=llm_every_n_steps,
        drop_rl_n=drop_rl_n,
        save_model_checkpoint=save_model_checkpoint,
        run_meta={
            "seed": seed,
            "instruments": instruments,
            "pool_capacity": pool_capacity,
            "tag": tag,
            "name_prefix": name_prefix,
        },
        progress_file=progress_file,
    )
    checkpoint_callback._total_timesteps = steps
    model = MaskablePPO(
        "MlpPolicy",
        env,
        policy_kwargs=dict(
            features_extractor_class=LSTMSharedNet,
            features_extractor_kwargs=dict(
                n_layers=2,
                d_model=128,
                dropout=0.1,
                device=device,
            ),
        ),
        gamma=1.,
        ent_coef=0.01,
        batch_size=128,
        tensorboard_log=str(root / "tensorboard"),
        device=device,
        verbose=1,
    )
    model.learn(
        total_timesteps=steps,
        callback=checkpoint_callback,
        tb_log_name=name_prefix,
    )
    checkpoint_callback.save_checkpoint(final=True)
    checkpoint_callback._write_progress(status="done")


def main(
    random_seeds: Union[int, Tuple[int]] = 0,
    pool_capacity: int = 20,
    instruments: str = "csi300",
    alphagpt_init: bool = False,
    use_llm: bool = False,
    drop_rl_n: int = 10,
    steps: Optional[int] = None,
    llm_every_n_steps: int = 25000,
    save_model_checkpoint: bool = False,
    formula_root: Optional[str] = None,
    field_root: Optional[str] = None,
    label_root: Optional[str] = None,
    use_qlib: bool = False,
    max_backtrack_days: int = 30,
    progress_file: Optional[str] = None,
):
    """
    Train AlphaGen and export factor combination formulas.

    :param random_seeds: Random seeds
    :param pool_capacity: Maximum size of the alpha pool
    :param instruments: Stock subset name
    :param alphagpt_init: Use an alpha set pre-generated by LLM as the initial pool
    :param use_llm: Enable LLM usage
    :param drop_rl_n: Drop n worst alphas before invoke the LLM
    :param steps: Total iteration steps
    :param llm_every_n_steps: Invoke LLM every n steps
    :param save_model_checkpoint: Also save PPO weights (default False; not needed for factor export)
    :param formula_root: Root dir for formula JSON (default: Quant/data/formulas_RL/bs5m_v2)
    :param field_root: Root dir for field fea batch (default: Quant/data/fields/bs5m_v2)
    :param label_root: Daily label dir or long-table .fea (date,code,y); default field_root/label
    :param use_qlib: Use legacy qlib cn_data path instead of project fea
    :param max_backtrack_days: Rolling lookback for Ref/Mean (>=60 for bs5m)
    :param progress_file: Optional JSON path for live progress (used by run_alphagen_formal.py)
    """
    if isinstance(random_seeds, int):
        random_seeds = (random_seeds, )
    default_steps = {
        10: 200_000,
        20: 250_000,
        50: 300_000,
        100: 350_000
    }
    for s in random_seeds:
        run_single_experiment(
            seed=s,
            instruments=instruments,
            pool_capacity=pool_capacity,
            steps=default_steps[int(pool_capacity)] if steps is None else int(steps),
            alphagpt_init=alphagpt_init,
            drop_rl_n=drop_rl_n,
            use_llm=use_llm,
            llm_every_n_steps=llm_every_n_steps,
            save_model_checkpoint=save_model_checkpoint,
            formula_root=formula_root,
            field_root=field_root,
            label_root=label_root,
            use_qlib=use_qlib,
            max_backtrack_days=max_backtrack_days,
            progress_file=progress_file,
        )


if __name__ == '__main__':
    fire.Fire(main)
