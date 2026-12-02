"""
Feature Aggregator
------------------
Computes 3 types of feature representation per stop:

  current_stop       : raw features from this stop's transcript only
  cumulative_weighted: recency-weighted EMA (alpha=0.67) → bandit context
  cumulative_simple  : running mean of all stops so far  → between-user analysis
"""

from __future__ import annotations

FEATURE_NAMES = ["sentiment_valence", "engagement", "social_orientation"]
DEFAULT_ALPHA = 0.67  # weight on current stop in EMA


def aggregate(
    current: dict[str, float],
    history: list[dict[str, float]],
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, dict[str, float]]:
    """
    Parameters
    ----------
    current : feature dict for the current stop
    history : list of raw feature dicts from all PREVIOUS stops (not including current)
    alpha   : weight on current stop for cumulative_weighted (default 0.67)

    Returns
    -------
    {
      "current_stop":        {feature: float, ...},
      "cumulative_weighted": {feature: float, ...},   # bandit context
      "cumulative_simple":   {feature: float, ...},   # between-user analysis
    }
    """
    current_stop = {k: round(float(current.get(k, 0.0)), 4) for k in FEATURE_NAMES}

    if not history:
        # First stop — all three are identical
        return {
            "current_stop": current_stop,
            "cumulative_weighted": dict(current_stop),
            "cumulative_simple": dict(current_stop),
        }

    # cumulative_weighted: EMA  prev*(1-alpha) + current*alpha
    if len(history) == 1:
        prev_weighted = history[0]
    else:
        # rebuild EMA from history
        prev_weighted = history[0]
        for h in history[1:]:
            prev_weighted = {
                k: (1 - alpha) * prev_weighted.get(k, 0.0) + alpha * h.get(k, 0.0)
                for k in FEATURE_NAMES
            }

    cumulative_weighted = {
        k: round((1 - alpha) * prev_weighted.get(k, 0.0) + alpha * current.get(k, 0.0), 4)
        for k in FEATURE_NAMES
    }

    # cumulative_simple: running mean including current stop
    all_stops = history + [current]
    cumulative_simple = {
        k: round(sum(s.get(k, 0.0) for s in all_stops) / len(all_stops), 4)
        for k in FEATURE_NAMES
    }

    return {
        "current_stop": current_stop,
        "cumulative_weighted": cumulative_weighted,
        "cumulative_simple": cumulative_simple,
    }


def sensitivity_sweep(
    raw_history: list[dict[str, float]],
    alphas: list[float] | None = None,
) -> dict[float, list[dict[str, float]]]:
    """
    Recompute cumulative_weighted for multiple alpha values.
    Used for sensitivity analysis.

    Parameters
    ----------
    raw_history : list of per-stop raw feature dicts (stop 1 → stop N)
    alphas      : list of alpha values to test (default: [0.3, 0.5, 0.67, 0.8, 1.0])

    Returns
    -------
    {alpha: [cumulative_weighted per stop, ...]}
    """
    if alphas is None:
        alphas = [0.3, 0.5, 0.67, 0.8, 1.0]

    results: dict[float, list[dict[str, float]]] = {}
    for alpha in alphas:
        trajectory = []
        for i, current in enumerate(raw_history):
            agg = aggregate(current, raw_history[:i], alpha=alpha)
            trajectory.append(agg["cumulative_weighted"])
        results[alpha] = trajectory
    return results
