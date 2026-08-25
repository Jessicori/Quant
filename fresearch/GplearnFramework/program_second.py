"""DEAP GP evolution loop (adapted to Quant fea + Expression fitness)."""

from __future__ import annotations

import operator
import os
import random
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from my_deap import base, creator, gp, tools

from basic_functions import PopDataset, TempData, write_progress
from calc_method import fit_evaluation
from expr_bridge import expr_to_export_str, tree_to_expression
from gp_config import GpConfig
from gp_functions import func_map_dict, function_set

os.environ["KMP_DUPLICATE_LIB_OK"] = "True"


class GPLearn:
    def __init__(
        self,
        args,
        function_set,
        func_map_dict,
        random_state,
        feature_names: List[str],
        on_pass=None,
        **kwargs,
    ):
        self.args = args
        self.function_set = function_set
        self.func_map_dict = func_map_dict
        self.feature_names = list(feature_names)
        self.on_pass = on_pass

        np.random.seed(random_state)
        random.seed(random_state)
        self.random_state = random_state

        self.pset = None
        self.tool = None
        self.logbook = None
        self.best_inds: List[Any] = []
        self.best_ind = None
        self.passed_records: List[Dict[str, Any]] = []

    def fit(self, metric, context: dict):
        self.pset = self._generate_pset(self.function_set, self.func_map_dict)
        self.tool = base.Toolbox()
        self._generate_fitness_individual()
        self._register_init_methods(self.tool, self.pset)
        self._register_evaluate_select_methods(self.tool, metric, context)
        self._register_mate_mutate_methods(self.tool, self.pset)
        self._fit(self.tool, context)

    def _generate_pset(self, function_set, func_map_dict):
        factor_names = self.feature_names
        factor_input_nums = int(len(factor_names) * self.args.factor_input_ratio)
        factor_input_nums = max(factor_input_nums, 1)
        pset = gp.My_PrimitiveSet("main", factor_input_nums, input_type="basic")

        factor_nums_list = random.sample(range(len(factor_names)), factor_input_nums)
        for i, nums in enumerate(factor_nums_list):
            exec("pset.renameArguments(ARG%i='%s')" % (i, factor_names[nums]))

        for symb in function_set:
            pset.addPrimitive(
                func_map_dict[symb][0],
                len(func_map_dict[symb][1]),
                args=func_map_dict[symb][1],
                name=symb,
            )

        pset.addConstTerminal("rand_d", self.args.delay_list, "const_delay", True)
        pset.addConstTerminal("rand_e", self.args.exp_list, "const_exp", True)
        pset.addConstTerminal("rand_q", self.args.quan_list, "const_quan", True)
        return pset

    def _generate_fitness_individual(self):
        if not hasattr(creator, "FitnessMax"):
            creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        if not hasattr(creator, "Individual"):
            creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)

    def _register_init_methods(self, tool, pset):
        init_method_dict = {"half and half": gp.genHalfAndHalf}
        tool.register(
            "expr",
            init_method_dict[self.args.init_method],
            pset=pset,
            min_=self.args.init_depth[0],
            max_=self.args.init_depth[1],
        )
        tool.register("individual", tools.initIterate, creator.Individual, tool.expr)
        tool.register("population", tools.initRepeat, list, tool.individual)

    def _register_evaluate_select_methods(self, tool, metric, context):
        tool.register("evaluate", metric, self.args, context)
        tool.register(
            "selectTournament",
            tools.selTournament,
            tournsize=self.args.tournament_size,
        )
        tool.register("selectBest", tools.selBest)

    def _register_mate_mutate_methods(self, tool, pset):
        tool.register("mate", gp.cxOnePoint)
        tool.register("expr_mut", gp.genFull, pset=pset, min_=0, max_=3)
        tool.register("mutUniform", gp.mutUniform, expr=tool.expr_mut, pset=pset)
        tool.register("mutInsert", gp.mutInsert, pset=pset)
        tool.register("mutNodeReplacement", gp.mutNodeReplacement, pset=pset)

        tool.decorate(
            "mate",
            gp.staticLimit(
                key=operator.attrgetter("height"), max_value=self.args.max_depth
            ),
        )
        tool.decorate(
            "mutUniform",
            gp.staticLimit(
                key=operator.attrgetter("height"), max_value=self.args.max_depth
            ),
        )
        tool.decorate(
            "mutInsert",
            gp.staticLimit(
                key=operator.attrgetter("height"), max_value=self.args.max_depth
            ),
        )
        tool.decorate(
            "mutNodeReplacement",
            gp.staticLimit(
                key=operator.attrgetter("height"), max_value=self.args.max_depth
            ),
        )

    def _evaluate_pop(self, pop, tool):
        pds = PopDataset(pop, tool.evaluate)
        loader = DataLoader(
            pds,
            collate_fn=lambda x: x[0],
            batch_size=1,
            num_workers=self.args.num_workers,
            shuffle=False,
            drop_last=False,
        )
        for batch in tqdm(loader, total=len(pds)):
            i, fit = batch[0], batch[1]
            pop[i].indicators = fit[0]
            pop[i].style_location = fit[1]
            pop[i].fitness.values = (float(fit[0][0]),)

    def _passes(self, ind) -> bool:
        _, abs_ic, _, _, _, rank_ic = ind.indicators
        return (
            abs_ic >= self.args.ic_thres
            and abs(rank_ic) >= self.args.rank_ic_thres
        )

    def _record_pass(self, ind, gen_num: int) -> None:
        if len(self.passed_records) >= self.args.max_factors:
            return
        score, abs_ic, hedge_ret, ic, long_ret, rank_ic = ind.indicators
        try:
            if getattr(ind, "_gp_expr", None) is not None:
                expr_str = expr_to_export_str(ind._gp_expr)
            else:
                expr_str = expr_to_export_str(
                    tree_to_expression(ind, self._feature_enum)
                )
        except Exception:
            expr_str = str(ind)

        self.passed_records.append(
            {
                "round": self.random_state,
                "gen": gen_num,
                "expr": expr_str,
                "ic": float(ic),
                "rank_ic": float(rank_ic),
                "abs_ic": float(abs_ic),
                "hedgeret": float(hedge_ret),
                "longret": float(long_ret),
                "score": float(score),
                "length": len(ind),
            }
        )
        self.save_formula_csv(ind, gen_num, expr_str)
        if self.on_pass is not None:
            self.on_pass(self.passed_records[-1])

    def save_formula_csv(self, ind, gen_num: int, expr_str: str) -> None:
        summary_file = os.path.join(
            str(GpConfig.summary_path),
            f"GP_Formula_Round_{self.random_state}.csv",
        )
        score, abs_ic, hedge_ret, ic, long_ret, rank_ic = ind.indicators
        is_ic = int(
            abs_ic >= self.args.ic_thres
            and abs(rank_ic) >= self.args.rank_ic_thres
        )
        summary = pd.DataFrame(
            {
                "round": [self.random_state],
                "gen": [gen_num],
                "formula": [expr_str],
                "IC_mean": [ic],
                "RankIC_mean": [rank_ic],
                "ret": [hedge_ret],
                "Length": [len(ind)],
                "longret": [long_ret],
                "is_ic": [is_ic],
                "score": [score],
            }
        )
        if os.path.isfile(summary_file):
            summary.to_csv(summary_file, index=False, header=False, mode="a+")
        else:
            summary.to_csv(summary_file, index=False, header=True, mode="a+")

    def _fit(self, tool, context: dict):
        self._feature_enum = context["feature_enum"]
        pop_size = self.args.populations
        ngen = self.args.gens
        cxpb = self.args.p_crossover
        progress_file = context.get("progress_file")

        pop = tool.population(n=pop_size)
        TempData.factor_values_hist = {}
        self._evaluate_pop(pop, tool)

        best_inds: List[Any] = []
        hof = tools.HallOfFame(1)
        hof.update(pop)
        best_ind = hof.items[0]
        gen = 0
        self.best_ic = float(best_ind.indicators[1])

        score, abs_ic, hedge_ret, ic, longret, rank_ic = best_ind.indicators
        print(
            f"gen_{gen}: {best_ind}\n"
            f"ic:{ic}, rank_ic:{rank_ic}, ret:{hedge_ret}, "
            f"score:{score}, length:{len(best_ind)}, longret:{longret}"
        )

        logbook = tools.Logbook()
        logbook.header = (
            "gen",
            "eval",
            "Avg_Length",
            "Avg_Fitness",
            "Best_Ind_Length",
            "Best_Ind_Fitness",
        )

        # Only keep the generation champion if it clears thresholds.
        if self._passes(best_ind):
            best_inds.append(best_ind)
            self._record_pass(best_ind, gen)
            logbook.record(
                gen=gen,
                eval=pop_size,
                Avg_Length=float(np.nanmean([len(p) for p in pop])),
                Avg_Fitness=float(np.nanmean([p.fitness.values[0] for p in pop])),
                Best_Ind_Length=len(best_ind),
                Best_Ind_Fitness=(ic, hedge_ret),
            )
            print(f"[pass] gen={gen} champion kept; total={len(self.passed_records)}")
            gen += 1
        else:
            print(f"[pass] gen={gen} champion rejected (below thresholds)")

        write_progress(
            progress_file,
            {
                "status": "running",
                "seed": self.random_state,
                "gen": 0,
                "total_gens": ngen,
                "pool_size": len(self.passed_records),
                "best_ic": float(self.best_ic),
                "eval_cnt": pop_size,
            },
        )

        print("--------开始迭代--------")
        num = 0
        while num < ngen and len(self.passed_records) < self.args.max_factors:
            num += 1
            print("第", num, "次迭代")
            elite_count = max(1, round(len(pop) * 1 / 5))
            elite_count = min(elite_count, len(pop))
            elites = list(map(tool.clone, tool.selectBest(pop, elite_count)))
            selected = tool.selectTournament(pop, len(pop) - elite_count)
            off_spring = elites + list(map(tool.clone, selected))

            offspring = off_spring[elite_count:]
            for child1, child2 in zip(offspring[1::2], offspring[::2]):
                if np.random.random() < cxpb:
                    tool.mate(child1, child2)

            for child in off_spring[elite_count:]:
                if np.random.random() < self.args.p_mutation:
                    tool.mutUniform(child)

            TempData.factor_values_hist = {}
            self._evaluate_pop(off_spring, tool)

            pop = off_spring
            hof.clear()
            hof.update(pop)
            best_ind = hof.items[0]

            score, abs_ic, hedge_ret, ic, longret, rank_ic = best_ind.indicators
            print(
                f"gen_{num}: {best_ind}\n"
                f"ic:{ic}, rank_ic:{rank_ic}, ret:{hedge_ret}, "
                f"score:{score}, length:{len(best_ind)}, longret:{longret}"
            )

            if self._passes(best_ind):
                best_inds.append(best_ind)
                self._record_pass(best_ind, gen)
                logbook.record(
                    gen=gen,
                    eval=pop_size,
                    Avg_Length=float(np.nanmean([len(p) for p in pop])),
                    Avg_Fitness=float(np.nanmean([p.indicators[1] for p in pop])),
                    Best_Ind_Length=len(best_ind),
                    Best_Ind_Fitness=(ic, hedge_ret),
                )
                self.logbook = logbook
                self.best_ind = best_ind
                self.best_ic = (
                    float(best_ind.indicators[1])
                    if best_ind.indicators[1] > self.best_ic
                    else self.best_ic
                )
                print(f"[pass] gen={gen} champion kept; total={len(self.passed_records)}")
                gen += 1
            else:
                print(f"[pass] iter={num} champion rejected (below thresholds)")

            write_progress(
                progress_file,
                {
                    "status": "running",
                    "seed": self.random_state,
                    "gen": num,
                    "total_gens": ngen,
                    "pool_size": len(self.passed_records),
                    "best_ic": float(self.best_ic),
                    "eval_cnt": pop_size * (num + 1),
                },
            )

        self.best_inds = best_inds
        print("--------迭代结束-------")
        if len(logbook) > 0:
            print(logbook)
        else:
            print("没有找到过检的因子")
        print(
            f"[summary] champions_kept={len(self.passed_records)} "
            f"(max_factors={self.args.max_factors})"
        )
        TempData.factor_values_hist = {}
