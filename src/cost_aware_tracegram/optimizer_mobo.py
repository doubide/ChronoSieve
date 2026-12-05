"""Cross-Flow Multi-Objective Prior-Injected Bayesian Optimization (4D CATO extension).

Extends CATO's 2D single-flow search space (F, n) to the 4D cross-flow space:
    x = (F_fast, n_fast, K_keep, L_deep)

Implements genuine Multi-Objective pi-BO (Random Forest surrogates + random Chebyshev
scalarization + decaying prior-weighted Expected Improvement) so that feature MI priors
and Beta(1,2) decay priors over (n_fast, K_keep, L_deep) genuinely guide multi-objective search.
Also supports `use_priors=False` (w/o Priors) and `mode="random"` for RQ3 ablations.
"""

from typing import Callable, Dict, List, Sequence

import numpy as np
import pandas as pd
from paretoset import paretoset
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor


def dampen_utility(util: float, damping_factor: float = 0.0) -> float:
    """Dampen normalized MI utility toward 0.5 following CATO prior-injection smoothing."""
    if util < 0.0 or util > 1.0 or damping_factor < 0.0 or damping_factor > 1.0:
        raise ValueError("util and damping_factor must lie in [0, 1]")
    if damping_factor == 0.0:
        return float(util)
    if damping_factor == 1.0:
        return 0.5
    return float((1.0 - damping_factor) * util + damping_factor * 0.5)


def get_pareto_min(samples: pd.DataFrame, perf_metric: str, cost_metric: str) -> pd.DataFrame:
    """Return minimization Pareto-efficient rows over (perf_metric, cost_metric)."""
    mask = paretoset(samples[[perf_metric, cost_metric]], sense=["min", "min"])
    return samples[mask]


def get_pareto_min_multi(samples: pd.DataFrame, objectives: Sequence[str]) -> pd.DataFrame:
    """Return minimization Pareto-efficient rows over an arbitrary list of objective columns."""
    cols = list(objectives)
    mask = paretoset(samples[cols], sense=["min"] * len(cols))
    return samples[mask]


class CrossFlowMOBO:
    """Multi-Objective Bayesian Optimizer over x = (F_fast, n_fast, K_keep, L_deep)."""

    def __init__(
        self,
        candidate_features: Sequence[str],
        mi_scores: Dict[str, float],
        n_values: Sequence[int] = (2, 4, 6, 10, 15),
        k_values: Sequence[int] = (3, 5, 8, 12, 16, 24),
        l_values: Sequence[int] = (128, 256, 512),
        damping_factor: float = 0.4,
        prior_beta: float = 1.8,
        seed: int = 42,
    ):
        # Dimensionality reduction: discard zero-MI features (CATO §3.3)
        active = [f for f in candidate_features if mi_scores.get(f, 0.0) > 0.0]
        self.features = active if active else list(candidate_features)
        self.n_values = list(n_values)
        self.k_values = list(k_values)
        self.l_values = list(l_values)
        self.damping_factor = damping_factor
        self.prior_beta = prior_beta
        self.rng = np.random.RandomState(seed)

        # Feature inclusion priors via dampened normalized MI utility
        max_mi = max([mi_scores.get(f, 0.0) for f in self.features] + [1e-12])
        self.feat_priors = np.array(
            [
                dampen_utility(mi_scores.get(f, 0.0) / max_mi, damping_factor=damping_factor)
                for f in self.features
            ],
            dtype=np.float64,
        )

        # Linear-decay priors (Beta(1, 2) density: p(u) = 2*(1-u)) over cost dimensions (n, K, L)
        self.n_priors = self._make_decay_probs(len(self.n_values))
        self.k_priors = self._make_decay_probs(len(self.k_values))
        self.l_priors = self._make_decay_probs(len(self.l_values))

    @staticmethod
    def _make_decay_probs(m: int) -> np.ndarray:
        if m == 1:
            return np.array([1.0])
        u = np.linspace(0.05, 0.90, m)
        w = 2.0 * (1.0 - u)
        return w / w.sum()

    def encode_config(self, cfg: dict) -> np.ndarray:
        fset = set(cfg["features"])
        f_vec = [1.0 if f in fset else 0.0 for f in self.features]
        n_idx = self.n_values.index(cfg["n_fast"]) / max(len(self.n_values) - 1, 1)
        k_idx = self.k_values.index(cfg["k_keep"]) / max(len(self.k_values) - 1, 1)
        l_idx = self.l_values.index(cfg["l_deep"]) / max(len(self.l_values) - 1, 1)
        return np.array(f_vec + [n_idx, k_idx, l_idx], dtype=np.float64)

    def prior_density(self, cfg: dict) -> float:
        """Compute factorized prior probability pi(x) over (F_fast, n_fast, K_keep, L_deep)."""
        fset = set(cfg["features"])
        # Geometric mean over feature bits so |F| does not overwhelm (n, K, L) priors
        log_p_feat = 0.0
        for f, pf in zip(self.features, self.feat_priors):
            p = pf if f in fset else (1.0 - pf)
            log_p_feat += np.log(max(p, 1e-6))
        p_feat_geom = np.exp(log_p_feat / max(len(self.features), 1))

        pn = self.n_priors[self.n_values.index(cfg["n_fast"])]
        pk = self.k_priors[self.k_values.index(cfg["k_keep"])]
        pl = self.l_priors[self.l_values.index(cfg["l_deep"])]
        return float(p_feat_geom * pn * pk * pl)

    def sample_config(self, use_priors: bool = True) -> dict:
        if use_priors:
            mask = [self.rng.rand() < pf for pf in self.feat_priors]
            n_val = int(self.rng.choice(self.n_values, p=self.n_priors))
            k_val = int(self.rng.choice(self.k_values, p=self.k_priors))
            l_val = int(self.rng.choice(self.l_values, p=self.l_priors))
        else:
            mask = [self.rng.rand() < 0.5 for _ in self.features]
            n_val = int(self.rng.choice(self.n_values))
            k_val = int(self.rng.choice(self.k_values))
            l_val = int(self.rng.choice(self.l_values))

        if not any(mask):
            mask[int(np.argmax(self.feat_priors))] = True
        selected = sorted([f for f, m in zip(self.features, mask) if m])
        return {"features": selected, "n_fast": n_val, "k_keep": k_val, "l_deep": l_val}

    @staticmethod
    def _cfg_key(cfg: dict) -> tuple:
        return (tuple(sorted(cfg["features"])), cfg["n_fast"], cfg["k_keep"], cfg["l_deep"])

    def optimize(
        self,
        eval_fn: Callable[[dict], dict],
        n_init: int = 4,
        n_iter: int = 16,
        n_candidates: int = 400,
        use_priors: bool = True,
        mode: str = "bo",
        objectives: Sequence[str] = ("neg_f1", "cost_ms"),
    ) -> pd.DataFrame:
        """Run multi-objective search minimizing `objectives` (2-obj or 3-obj Edge-Cloud)."""
        obj_cols = list(objectives)
        m_obj = len(obj_cols)
        evaluated_keys = set()
        X_obs: List[np.ndarray] = []
        Y_objs: List[List[float]] = [[] for _ in range(m_obj)]
        records: List[dict] = []

        def record_eval(cfg: dict, it: int):
            res = eval_fn(cfg)
            evaluated_keys.add(self._cfg_key(cfg))
            X_obs.append(self.encode_config(cfg))
            for k, col in enumerate(obj_cols):
                Y_objs[k].append(float(res[col]))
            row = dict(res)
            row["iter"] = it
            row["n_fast"] = cfg["n_fast"]
            row["k_keep"] = cfg["k_keep"]
            row["l_deep"] = cfg["l_deep"]
            row["num_features"] = len(cfg["features"])
            row["features"] = ",".join(cfg["features"])
            records.append(row)

        # Phase 1: Initial DoE sampling
        for i in range(n_init):
            cfg = self.sample_config(use_priors=(use_priors and mode == "bo"))
            while self._cfg_key(cfg) in evaluated_keys:
                cfg = self.sample_config(use_priors=False)
            record_eval(cfg, i)

        # Phase 2: Sequential optimization
        total_evals = n_init + n_iter
        for it in range(n_init, total_evals):
            if mode == "random":
                cfg = self.sample_config(use_priors=False)
                while self._cfg_key(cfg) in evaluated_keys:
                    cfg = self.sample_config(use_priors=False)
                record_eval(cfg, it)
                continue

            # Fit RF surrogates for normalized objectives
            X_mat = np.vstack(X_obs)
            y_norms = []
            for k in range(m_obj):
                yk = np.asarray(Y_objs[k], dtype=np.float64)
                y_norms.append((yk - yk.min()) / max(yk.max() - yk.min(), 1e-9))
            Y_norm_mat = np.vstack(y_norms)  # (m_obj, n_obs)

            # Random Augmented Chebyshev scalarization (ParEGO / HyperMapper style)
            if m_obj == 2:
                w0 = self.rng.uniform(0.15, 0.85)
                weights = np.array([w0, 1.0 - w0], dtype=np.float64)
            else:
                raw_w = self.rng.dirichlet(np.ones(m_obj, dtype=np.float64))
                # Keep all weights bounded away from 0 so every objective influences search
                weights = 0.12 / m_obj + (1.0 - 0.12) * raw_w
            weighted = weights[:, None] * Y_norm_mat
            y_scal = np.max(weighted, axis=0) + 0.05 * np.sum(weighted, axis=0)

            rf = RandomForestRegressor(n_estimators=50, random_state=int(self.rng.randint(0, 10000)))
            rf.fit(X_mat, y_scal)

            # Generate mixed candidate pool (half prior-guided, half uniform)
            cands = []
            for j in range(n_candidates):
                c = self.sample_config(use_priors=(use_priors and j < n_candidates // 2))
                if self._cfg_key(c) not in evaluated_keys:
                    cands.append(c)
            if not cands:
                cands = [self.sample_config(use_priors=False)]

            X_cand = np.vstack([self.encode_config(c) for c in cands])
            tree_preds = np.stack([est.predict(X_cand) for est in rf.estimators_], axis=0)
            mu = tree_preds.mean(axis=0)
            sigma = np.maximum(tree_preds.std(axis=0), 1e-6)

            best_y = float(y_scal.min())
            imp = best_y - mu
            z = imp / sigma
            ei = np.maximum(imp * norm.cdf(z) + sigma * norm.pdf(z), 1e-12)

            if use_priors:
                # pi-BO decaying prior weighting: alpha(x) = EI(x) * pi(x)^(beta / t)
                t_bo = max(1, it - n_init + 1)
                exponent = self.prior_beta / t_bo
                priors = np.array([self.prior_density(c) for c in cands], dtype=np.float64)
                priors = priors / max(priors.max(), 1e-12)
                acq = ei * (priors ** exponent)
            else:
                acq = ei

            best_cfg = cands[int(np.argmax(acq))]
            record_eval(best_cfg, it)

        return pd.DataFrame(records)


def extract_pareto_front(
    df: pd.DataFrame, objectives: Sequence[str] = ("neg_f1", "cost_ms")
) -> pd.DataFrame:
    """Extract minimization Pareto front over `objectives`."""
    sort_col = objectives[1] if len(objectives) > 1 else objectives[0]
    return get_pareto_min_multi(df, objectives).sort_values(sort_col)
