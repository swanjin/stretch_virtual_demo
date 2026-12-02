"""
Bayesian Logistic Thompson Sampling — Contextual Bandit
--------------------------------------------------------
Arms   : FF, AS
Context: behavioral features [sentiment_valence, engagement, social_orientation]

Model  : P(AS | x) = sigmoid(w·x + b), with a Gaussian prior on (w, b).
         Feature weights w and intercept b are LEARNED from training data
         (Laplace-approximated posterior). Nothing about the FF/AS decision is
         hand-coded — the intercept captures the base rate, the weights capture
         how each behavioral feature drives the preference, and Thompson sampling
         draws weights from the posterior for exploration / within-user adaptation.

Evaluation
----------
Between-user accuracy : majority_label per persona vs. posterior-mean prediction
                        using final cumulative_simple features
Within-user lag       : stops until the bandit follows a preference shift
                        using the current_stop feature trajectory

Usage
-----
  python ml/bandit_trainer.py --loocv             # leave-one-persona-out CV
  python ml/bandit_trainer.py --lam 1.0           # prior precision (regularization)
  python ml/bandit_trainer.py --sensitivity       # EMA-alpha sweep
  python ml/bandit_trainer.py --lam-sweep         # regularization sweep
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from feature_aggregator import sensitivity_sweep

FEATURE_KEYS = ["sentiment_valence", "engagement", "social_orientation"]
ARMS = ["FF", "AS"]
ML_DIR = Path(__file__).parent


# ---------------------------------------------------------------------------
# Bayesian Logistic Regression bandit (Laplace approximation + Thompson sampling)
# ---------------------------------------------------------------------------

def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


class BayesianLogisticBandit:
    """
    Contextual Thompson Sampling bandit via Bayesian logistic regression.

        P(AS | x) = sigmoid(w·x + b)
        prior: w, b ~ N(0, lam^-1 I)        (lam = prior precision / regularization)
        posterior: Laplace approximation (MAP via IRLS + inverse-Hessian covariance)

    Everything about the FF/AS decision is LEARNED from data:
      - the intercept b captures the base rate,
      - the weights w capture how each behavioral feature drives the preference.
    proba_as()        -> stable posterior-mean prediction (between-user metric)
    sample_proba_as() -> Thompson sample (exploration / within-user adaptation)
    """

    def __init__(self, feature_keys: list[str], lam: float = 1.0, seed: int = 42):
        self.keys = list(feature_keys)
        self.lam = lam
        self.rng = np.random.default_rng(seed)
        self.d = len(self.keys) + 1  # + bias term
        self.w_map = np.zeros(self.d)
        self.cov = np.eye(self.d) / lam

    def _vec(self, context: dict[str, float]) -> np.ndarray:
        x = [float(context.get(k, 0.5)) for k in self.keys]
        x.append(1.0)  # bias
        return np.array(x, dtype=float)

    def fit(self, contexts: list[dict], labels: list[str], iters: int = 200,
            balanced: bool = True) -> None:
        if not contexts:
            return
        Phi = np.vstack([self._vec(c) for c in contexts])
        y = np.array([1.0 if lab == "AS" else 0.0 for lab in labels])

        # Class-balanced sample weights (inverse class frequency, sklearn 'balanced'
        # formula). The persona-class ratio in our sample is an arbitrary artifact of
        # which personas we chose to include — NOT a meaningful population base rate —
        # so we neutralize it and let the model learn the feature->preference mapping
        # without being dominated by whichever class happens to be more numerous.
        n = len(y)
        n_pos = float(y.sum())
        n_neg = float(n - n_pos)
        s = np.ones(n)
        if balanced and 0 < n_pos < n:
            s[y == 1.0] = n / (2.0 * n_pos)
            s[y == 0.0] = n / (2.0 * n_neg)

        reg = self.lam * np.eye(self.d)
        w = np.zeros(self.d)
        for _ in range(iters):
            p = _sigmoid(Phi @ w)
            grad = Phi.T @ (s * (p - y)) + self.lam * w
            R = np.clip(s * p * (1.0 - p), 1e-12, None)
            H = (Phi.T * R) @ Phi + reg
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                break
            w_new = w - step
            if np.max(np.abs(w_new - w)) < 1e-7:
                w = w_new
                break
            w = w_new
        self.w_map = w
        p = _sigmoid(Phi @ w)
        R = np.clip(s * p * (1.0 - p), 1e-12, None)
        H = (Phi.T * R) @ Phi + reg
        try:
            self.cov = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            self.cov = np.eye(self.d) / self.lam

    def proba_as(self, context: dict[str, float]) -> float:
        """Posterior-mean P(AS), with MacKay probit variance correction."""
        phi = self._vec(context)
        mu = float(phi @ self.w_map)
        s2 = max(0.0, float(phi @ self.cov @ phi))
        kappa = 1.0 / np.sqrt(1.0 + np.pi * s2 / 8.0)
        return float(_sigmoid(kappa * mu))

    def sample_proba_as(self, context: dict[str, float]) -> float:
        """Thompson sample: draw weights from the posterior, return P(AS)."""
        phi = self._vec(context)
        w = self.rng.multivariate_normal(self.w_map, self.cov)
        return float(_sigmoid(phi @ w))

    def predict(self, context: dict[str, float], sample: bool = False) -> str:
        p = self.sample_proba_as(context) if sample else self.proba_as(context)
        return "AS" if p >= 0.5 else "FF"


# ---------------------------------------------------------------------------
# Train / evaluate
# ---------------------------------------------------------------------------

def load_episodes(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_context(stop: dict, feature_type: str) -> dict[str, float]:
    return stop["features"].get(feature_type, {k: 0.5 for k in FEATURE_KEYS})


def train_and_evaluate(
    episodes: list[dict],
    train_ids: set[str],
    test_ids: set[str],
    alpha_ema: float = 0.67,
    lam: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Fit the Bayesian logistic bandit on train_ids, evaluate on test_ids.

    Returns metrics dict.
    """
    bandit = BayesianLogisticBandit(FEATURE_KEYS, lam=lam, seed=seed)

    # ---- TRAIN ----
    # Learn P(AS | features) from every training stop: context = that stop's
    # cumulative_weighted features, target = the user's actual choice at that stop.
    train_contexts: list[dict] = []
    train_labels: list[str] = []
    for ep in episodes:
        if ep["persona_id"] not in train_ids:
            continue
        for stop in ep["stops"]:
            train_contexts.append(get_context(stop, "cumulative_weighted"))
            train_labels.append(stop["label"])
    bandit.fit(train_contexts, train_labels)

    # ---- TEST: between-user accuracy (stable posterior-mean prediction) ----
    between_correct = 0
    between_total = 0
    per_persona_results = []

    for ep in episodes:
        if ep["persona_id"] not in test_ids:
            continue

        stops = ep["stops"]
        if not stops:
            continue

        # Use final cumulative_simple as stable feature estimate
        final_ctx = get_context(stops[-1], "cumulative_simple")
        prediction = bandit.predict(final_ctx)
        ground_truth = ep["majority_label"]

        correct = prediction == ground_truth
        between_correct += int(correct)
        between_total += 1
        per_persona_results.append({
            "persona_id": ep["persona_id"],
            "majority_label": ground_truth,
            "predicted": prediction,
            "proba_as": round(bandit.proba_as(final_ctx), 3),
            "correct": correct,
        })

    between_acc = between_correct / between_total if between_total > 0 else 0.0

    # ---- TEST: within-user lag ----
    lag_results = []
    for ep in episodes:
        if ep["persona_id"] not in test_ids:
            continue
        stops = ep["stops"]
        labels = [s["label"] for s in stops]
        lag = compute_preference_shift_lag(bandit, stops, labels)
        if lag is not None:
            lag_results.append(lag)

    avg_lag = sum(lag_results) / len(lag_results) if lag_results else None

    # ---- TEST: stop-level accuracy (secondary) ----
    stop_correct = 0
    stop_total = 0
    for ep in episodes:
        if ep["persona_id"] not in test_ids:
            continue
        for stop in ep["stops"]:
            ctx = get_context(stop, "cumulative_weighted")
            pred = bandit.predict(ctx)
            if pred == stop["label"]:
                stop_correct += 1
            stop_total += 1

    stop_acc = stop_correct / stop_total if stop_total > 0 else 0.0

    return {
        "between_user_accuracy": round(between_acc, 4),
        "stop_level_accuracy": round(stop_acc, 4),
        "average_within_user_lag": round(avg_lag, 2) if avg_lag is not None else None,
        "n_test_personas": between_total,
        "n_test_stops": stop_total,
        "per_persona": per_persona_results,
    }


def compute_preference_shift_lag(
    bandit: "BayesianLogisticBandit",
    stops: list[dict],
    labels: list[str],
) -> int | None:
    """
    Find first preference shift in the label trajectory, then count
    how many stops until the bandit's prediction follows.
    Returns None if no shift detected.
    """
    shift_idx = None
    for i in range(1, len(labels)):
        if labels[i] != labels[i - 1]:
            shift_idx = i
            break

    if shift_idx is None:
        return None

    new_label = labels[shift_idx]
    for lag in range(len(stops) - shift_idx):
        idx = shift_idx + lag
        if idx >= len(stops):
            break
        ctx = get_context(stops[idx], "current_stop")
        pred = bandit.predict(ctx)
        if pred == new_label:
            return lag + 1  # stops after shift until bandit follows

    return len(stops) - shift_idx  # never followed


# ---------------------------------------------------------------------------
# Leave-One-Persona-Out cross-validation (stable between-user accuracy)
# ---------------------------------------------------------------------------

def leave_one_out_eval(
    episodes: list[dict],
    alpha_ema: float = 0.67,
    lam: float = 1.0,
    seed: int = 42,
) -> dict[str, Any] | None:
    """
    Leave-One-Persona-Out CV for between-user accuracy.
    For each persona: train on all OTHER personas, predict that persona's majority label.
    Returns mean accuracy across all personas (None if <2 personas available).
    """
    persona_ids = sorted({ep["persona_id"] for ep in episodes})
    if len(persona_ids) < 2:
        return None

    correct = 0
    per_persona = []
    for test_pid in persona_ids:
        train_ids = set(persona_ids) - {test_pid}
        metrics = train_and_evaluate(
            episodes, train_ids, {test_pid}, alpha_ema=alpha_ema, lam=lam, seed=seed
        )
        r = metrics["per_persona"][0]
        per_persona.append(r)
        correct += int(r["correct"])

    return {
        "loocv_between_user_accuracy": round(correct / len(persona_ids), 4),
        "n_personas": len(persona_ids),
        "n_correct": correct,
        "per_persona": per_persona,
    }


# ---------------------------------------------------------------------------
# Sensitivity analysis
# ---------------------------------------------------------------------------

def run_sensitivity_analysis(
    episodes: list[dict],
    train_ids: set[str],
    test_ids: set[str],
    alphas: list[float] | None = None,
    lam: float = 1.0,
) -> dict[float, dict]:
    if alphas is None:
        alphas = [0.3, 0.5, 0.67, 0.8, 1.0]

    results = {}
    print("\n=== Sensitivity Analysis (EMA alpha sweep) ===")
    print(f"{'alpha':>6}  {'between_acc':>12}  {'stop_acc':>10}  {'avg_lag':>8}")
    print("-" * 45)

    for alpha in alphas:
        # Rebuild cumulative_weighted for each episode with this alpha
        patched_episodes = _patch_episodes_with_alpha(episodes, alpha)
        metrics = train_and_evaluate(patched_episodes, train_ids, test_ids, alpha_ema=alpha, lam=lam)
        results[alpha] = metrics
        lag_str = f"{metrics['average_within_user_lag']:.2f}" if metrics['average_within_user_lag'] is not None else "  N/A"
        print(f"{alpha:>6.2f}  {metrics['between_user_accuracy']:>12.4f}  {metrics['stop_level_accuracy']:>10.4f}  {lag_str:>8}")

    return results


def run_lam_sweep(
    episodes: list[dict],
    lams: list[float] | None = None,
    alpha_ema: float = 0.67,
    seed: int = 42,
) -> dict[float, float]:
    """Sweep the prior precision (regularization) lambda, reporting LOOCV accuracy."""
    if lams is None:
        lams = [0.1, 0.3, 1.0, 3.0, 10.0]

    print("\n=== Regularization Sweep (lambda) — LOOCV between-user accuracy ===")
    print(f"{'lambda':>8}  {'loocv_acc':>10}")
    print("-" * 22)
    results = {}
    for lam in lams:
        loo = leave_one_out_eval(episodes, alpha_ema=alpha_ema, lam=lam, seed=seed)
        acc = loo["loocv_between_user_accuracy"] if loo else float("nan")
        results[lam] = acc
        print(f"{lam:>8.2f}  {acc:>10.4f}")
    return results


def _patch_episodes_with_alpha(episodes: list[dict], alpha: float) -> list[dict]:
    """Recompute cumulative_weighted for all episodes with the given alpha."""
    import copy
    patched = copy.deepcopy(episodes)
    for ep in patched:
        raw_history = []
        for stop in ep["stops"]:
            current = stop["features"]["current_stop"]
            from feature_aggregator import aggregate
            new_agg = aggregate(current, raw_history, alpha=alpha)
            stop["features"]["cumulative_weighted"] = new_agg["cumulative_weighted"]
            raw_history.append(current)
    return patched


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Thompson Sampling bandit.")
    parser.add_argument("--episodes", type=str,
                        default=str(ML_DIR / "synthetic_episodes.json"))
    parser.add_argument("--alpha", type=float, default=0.67,
                        help="EMA alpha for cumulative_weighted (default 0.67).")
    parser.add_argument("--lam", type=float, default=1.0,
                        help="Prior precision / L2 regularization for the logistic model (default 1.0).")
    parser.add_argument("--test-ratio", type=float, default=0.2,
                        help="Fraction of personas held out for testing.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sensitivity", action="store_true",
                        help="Run EMA-alpha sensitivity sweep.")
    parser.add_argument("--lam-sweep", action="store_true",
                        help="Run regularization (lambda) sweep via LOOCV.")
    parser.add_argument("--loocv", action="store_true",
                        help="Leave-One-Persona-Out CV (stable between-user accuracy for small N).")
    parser.add_argument("--curve-log", type=str,
                        default=str(ML_DIR / "learning_curve.json"),
                        help="Append LOOCV accuracy at current N to this log (for convergence study).")
    parser.add_argument("--out", type=str, default=None,
                        help="Optional path to save results JSON.")
    parser.add_argument("--persona-ids", type=str, default=None,
                        help="Comma-separated persona_ids to include (default: all in file).")
    args = parser.parse_args()

    episodes = load_episodes(args.episodes)
    if args.persona_ids:
        keep = {p.strip() for p in args.persona_ids.split(",")}
        episodes = [e for e in episodes if e["persona_id"] in keep]

    # Skip episodes whose features were never extracted (post-processing failed).
    pending = [e["persona_id"] for e in episodes if e.get("features_pending")]
    if pending:
        print(f"[skip] features_pending (run reextract_features.py): {pending}")
        episodes = [e for e in episodes if not e.get("features_pending")]
    print(f"Loaded {len(episodes)} episodes.")

    # ---- Regularization sweep ----
    if args.lam_sweep:
        run_lam_sweep(episodes, alpha_ema=args.alpha, seed=args.seed)
        return

    # ---- LOOCV mode: stable between-user accuracy + learning-curve log ----
    if args.loocv:
        loo = leave_one_out_eval(episodes, alpha_ema=args.alpha, lam=args.lam, seed=args.seed)
        if loo is None:
            print("LOOCV needs >= 2 personas. Add another persona and re-run.")
            return
        print(f"\n=== Leave-One-Persona-Out CV  (N = {loo['n_personas']} personas, lambda={args.lam}) ===")
        print(f"Between-user accuracy : {loo['loocv_between_user_accuracy']:.4f}  "
              f"({loo['n_correct']}/{loo['n_personas']} personas correct)\n")
        for r in loo["per_persona"]:
            mark = "[OK]" if r["correct"] else "[X]"
            pa = r.get("proba_as")
            pa_str = f"  P(AS)={pa:.2f}" if pa is not None else ""
            print(f"  {mark} {r['persona_id']:20s}  gt={r['majority_label']}  pred={r['predicted']}{pa_str}")

        # Append to the learning-curve log (keyed by N; latest overwrites same N)
        log_path = Path(args.curve_log)
        curve = []
        if log_path.exists():
            try:
                curve = json.loads(log_path.read_text(encoding="utf-8"))
            except Exception:
                curve = []
        curve = [c for c in curve if c.get("n_personas") != loo["n_personas"]]
        curve.append({
            "n_personas": loo["n_personas"],
            "loocv_between_user_accuracy": loo["loocv_between_user_accuracy"],
            "personas": sorted({ep["persona_id"] for ep in episodes}),
        })
        curve.sort(key=lambda c: c["n_personas"])
        log_path.write_text(json.dumps(curve, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"\n--- Learning curve so far ({log_path.name}) ---")
        print(f"{'N':>3}  {'between_user_acc':>16}")
        for c in curve:
            print(f"{c['n_personas']:>3}  {c['loocv_between_user_accuracy']:>16.4f}")
        return

    # Split by persona_id (episode-level, not stop-level)
    persona_ids = list({ep["persona_id"] for ep in episodes})
    rng = random.Random(args.seed)
    rng.shuffle(persona_ids)

    n_test = max(1, int(len(persona_ids) * args.test_ratio))
    test_ids = set(persona_ids[:n_test])
    train_ids = set(persona_ids[n_test:])

    print(f"Train personas: {len(train_ids)}  |  Test personas: {len(test_ids)}")
    print(f"Test set: {test_ids}\n")

    # Main evaluation
    metrics = train_and_evaluate(episodes, train_ids, test_ids, alpha_ema=args.alpha, lam=args.lam)

    print("=== Main Results ===")
    print(f"Between-user accuracy : {metrics['between_user_accuracy']:.4f}  "
          f"({metrics['n_test_personas']} personas)")
    print(f"Stop-level accuracy   : {metrics['stop_level_accuracy']:.4f}  "
          f"({metrics['n_test_stops']} stops)")
    if metrics["average_within_user_lag"] is not None:
        print(f"Avg within-user lag   : {metrics['average_within_user_lag']:.2f} stops")
    else:
        print("Within-user lag       : N/A (no preference shifts detected)")

    print("\nPer-persona results:")
    for r in metrics["per_persona"]:
        mark = "[OK]" if r["correct"] else "[X]"
        print(f"  {mark} {r['persona_id']:20s}  gt={r['majority_label']}  pred={r['predicted']}")

    # Sensitivity analysis
    if args.sensitivity:
        sensitivity_results = run_sensitivity_analysis(episodes, train_ids, test_ids, lam=args.lam)
    else:
        sensitivity_results = None

    # Save results
    if args.out:
        out = {
            "main": metrics,
            "sensitivity": {str(k): v for k, v in sensitivity_results.items()}
            if sensitivity_results else None,
            "config": {
                "alpha": args.alpha,
                "test_ratio": args.test_ratio,
                "seed": args.seed,
                "train_personas": list(train_ids),
                "test_personas": list(test_ids),
            },
        }
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved results -> {args.out}")


if __name__ == "__main__":
    main()
