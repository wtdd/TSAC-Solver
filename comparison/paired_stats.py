"""Summarize matched per-case N-R PF and TSAC measurements."""
import numpy as np
import pandas as pd


def summarize(system, nr, tsac, expected, epoch, budget):
    rows = []
    for method, data in (("N-R PF", nr), ("TSAC", tsac)):
        keys = set(zip(data["suite"], data["sample"]))
        if len(data) != len(expected) or keys != expected:
            raise ValueError(f"{method} has missing, extra or duplicate cases")
        for suite, cases in data.groupby("suite", sort=False):
            residuals = cases.residual.to_numpy()
            finite = residuals[np.isfinite(residuals)]
            successes = np.count_nonzero(np.isfinite(residuals) & (residuals <= 1e-4))
            seconds = cases.seconds.to_numpy()
            if not np.isfinite(seconds).all() or (seconds <= 0).any():
                raise ValueError(f"Invalid timing for {method} on {suite}")
            ms = 1000 * seconds
            rows.append({
                "system": system, "suite": suite, "method": method, "cases": len(cases),
                "successes": successes, "success_rate_pct": 100 * successes / len(cases),
                "finite_residuals": len(finite),
                "residual_mean_pu": finite.mean() if finite.size else np.nan,
                "residual_sd_pu": finite.std(ddof=1) if finite.size > 1 else np.nan,
                "residual_var_pu2": finite.var(ddof=1) if finite.size > 1 else np.nan,
                "residual_max_pu": finite.max() if finite.size else np.nan,
                "total_s": seconds.sum(), "mean_ms": ms.mean(), "sd_ms": ms.std(ddof=1),
                "var_ms2": ms.var(ddof=1), "checkpoint_epoch": epoch if method == "TSAC" else None,
                "max_steps": budget if method == "TSAC" else 50,
            })
    return pd.DataFrame(rows)
