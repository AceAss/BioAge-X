"""Does a model's age gap predict death?

A model trained to predict chronological age can be accurate and still say nothing about health. This module asks the harder
question on the follow-up linked to a dataset: among people of the same age and sex, do those whose predicted age is higher die
sooner? For each predictor (every trained model, from its out-of-fold predictions, and any reference clock) it fits

    Cox model: hazard ~ age + age^2 + sex            (baseline)
    Cox model: hazard ~ age + age^2 + sex + age gap  (per standard deviation of the residual age gap)

and reports the hazard ratio, the likelihood-ratio p value (Holm-adjusted across predictors), Harrell's C with and without the gap,
and a check of the proportional-hazards assumption. No model is fitted to the outcome: the outcome only judges the gaps.

Rows that share a value of the group column (repeated examinations of a person, a family) are not independent. With
``MIN_CLUSTERS`` or more groups, the intervals and p values use the cluster-robust variance and the bootstrap draws whole
groups; with fewer, that variance is itself unreliable, so the result carries a warning instead.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd
from scipy import stats as sps

from bioage.evaluation import stats as st
from bioage.evaluation import survival as sv

MIN_EVENTS = 10               # below this a hazard ratio is noise, and none is reported
EVENTS_PER_PARAMETER = 10     # the usual rule of thumb for a Cox model; below it the estimates are flagged as exploratory
SHORT_FOLLOW_UP_YEARS = 5.0
MIN_CLUSTERS = 30             # fewer groups than this and the cluster-robust variance cannot be trusted
QUESTION = "At the same age and sex, is a higher age gap associated with a higher risk of death?"


def _male(meta: pd.DataFrame) -> Optional[np.ndarray]:
    """1 for male, 0 for female, NaN otherwise; None when the dataset records no usable sex."""
    if "sex" not in meta.columns:
        return None
    values = meta["sex"].astype("object").astype(str).str.strip().str.upper()
    return np.where(values == "M", 1.0, np.where(values == "F", 0.0, np.nan))


def _design(age: np.ndarray, male: Optional[np.ndarray]) -> np.ndarray:
    a = (age - age.mean()) / 10.0                      # per decade, centred: the Cox solver works on a well-scaled problem
    cols = [a]
    if np.unique(age).size >= 3:                       # with two distinct ages the square is collinear with age
        cols.append(a ** 2)
    if male is not None and np.ptp(male) > 0:
        cols.append(male)
    return np.column_stack(cols)


def _row(time, event, age, male, gap, *, n_boot: int, seed: int, clusters: Optional[np.ndarray] = None) -> Dict[str, Any]:
    sd = float(np.std(gap, ddof=1))
    if not sd > 1e-6:          # a gap that is only rounding noise (predictions exactly linear in age) is no gap
        return {"status": "not_estimable", "detail": "The age gap is the same for every participant."}
    z = (gap - gap.mean()) / sd
    base_x = _design(age, male)
    full_x = np.column_stack([base_x, z])
    try:
        base = sv.cox_ph(time, event, base_x)
        full = sv.cox_ph(time, event, full_x)
    except ValueError as exc:
        return {"status": "not_estimable", "detail": str(exc)}
    if not (base["converged"] and full["converged"]):
        return {"status": "not_estimable", "detail": "The Cox model did not converge (usually too few events in some group)."}
    coef, se = full["coef"][-1], full["se"][-1]
    lr = max(0.0, 2.0 * (full["loglik"] - base["loglik"]))
    p_lr: Optional[float] = float(sps.chi2.sf(lr, 1))
    test, p_value, p_wald, hr_ci = "likelihood ratio", p_lr, full["p"][-1], full["ci95_hr"][-1]
    if clusters is not None:       # the likelihood-ratio test treats rows as independent, so it is not used
        se = float(sv.cluster_robust_se(time, event, full_x, full, clusters)[-1])
        p_wald = float(2.0 * sps.norm.sf(abs(coef / se))) if se > 0 else 1.0
        test, p_value, p_lr = "robust Wald", p_wald, None
        hr_ci = [float(np.exp(coef - sv.Z95 * se)), float(np.exp(coef + sv.Z95 * se))]
    conc = sv.concordance_difference(time, event, sv.linear_predictor(base, base_x), sv.linear_predictor(full, full_x),
                                     n_boot=n_boot, seed=seed, clusters=clusters)
    ph_p = _proportionality(time, event, full_x, full, clusters)
    per5 = 5.0 / sd
    return {
        "status": "ok", "sd_years": sd,
        "hr_per_sd": full["hr"][-1], "ci95": hr_ci,
        "hr_per_5_years": float(np.exp(coef * per5)),
        "ci95_per_5_years": [float(np.exp((coef - sv.Z95 * se) * per5)), float(np.exp((coef + sv.Z95 * se) * per5))],
        "p": p_value, "test": test, "p_wald": p_wald, "p_lr": p_lr,
        "c_base": conc["c_a"], "c_full": conc["c_b"], "delta_c": conc["difference"], "delta_c_ci95": conc["ci95"],
        "ph_p": ph_p, "parameters": full_x.shape[1],
    }


def _proportionality(time, event, X, fit, clusters) -> Optional[float]:
    """p value of the proportional-hazards check for the last column. The check assumes independent rows, so with grouped rows
    it uses one row per group: the one with the longest follow-up (the earliest examination), the first of equals."""
    if clusters is not None:
        order = np.lexsort((np.arange(time.size), -time))
        one = order[np.unique(clusters[order], return_index=True)[1]]
        time, event, X = time[one], event[one], X[one]
        try:
            fit = sv.cox_ph(time, event, X)
        except ValueError:
            return None
        if not fit["converged"]:
            return None
    return sv.ph_test(time, event, X, fit=fit)["p"][-1]


def reference_predictions(ds) -> List[tuple]:
    """(id, name, predicted ages) of every published formula that can be computed on ``ds`` as it is."""
    from bioage.benchmarks import clocks as ck

    out = []
    for row in ck.clock_status(ds):
        if row["state"] != "ready":
            continue
        try:
            res = ck.evaluate_clock(row["id"], ds)
        except ck.ClockUnavailable:
            continue
        preds = pd.Series({d["sample_id"]: d["predicted"] for d in res["predictions"]}, dtype=float)
        out.append((res["clock"], res.get("name", res["clock"]), preds.reindex(ds.X.index)))
    return out


def analyse(ds, predictions: Mapping[str, Any], *, labels: Optional[Mapping[str, str]] = None,
            kinds: Optional[Mapping[str, str]] = None, n_boot: int = 500, seed: int = 0,
            group_column: Optional[str] = None) -> Dict[str, Any]:
    """Mortality analysis of each predictor's residual age gap.

    ``predictions`` maps a predictor id to predicted ages, either a Series indexed by sample id or an array in the order of
    ``ds.X``. ``kinds`` marks reference clocks (``"reference"``); everything else is a trained model. ``group_column`` names the
    metadata column whose repeated values mark rows that are not independent (default: ``group``, set at import).
    """
    summary = ds.outcome_summary()
    if summary is None:
        return {"status": "no_follow_up", "question": QUESTION}
    labels, kinds = dict(labels or {}), dict(kinds or {})
    index = ds.X.index
    age = ds.y.to_numpy(dtype=float)
    time = ds.outcomes["time_months"].to_numpy(dtype=float)
    event = ds.outcomes["event"].to_numpy(dtype=float)
    known = np.isfinite(time) & np.isfinite(event)
    male = _male(ds.meta)
    use_sex = male is not None and known.any() and np.mean(np.isfinite(male[known])) >= 0.9

    warnings: List[str] = []
    notes: List[str] = [
        "Associations, not causes: the gap may mark existing illness, medication or lifestyle rather than a rate of ageing.",
    ]
    if not use_sex:
        warnings.append("Sex is not recorded for enough participants, so the models are adjusted for age only.")
    if (ds.provenance.accession or "").startswith("NHANES"):
        notes.append("NHANES survey weights and design are not used, so hazard ratios describe the examined participants, not the US population.")
    notes.extend(ds.outcome_info.get("notes", []))

    column = group_column if group_column in ds.meta.columns else ("group" if "group" in ds.meta.columns else None)
    codes = st.group_codes(ds.meta[column].to_numpy()) if column else None
    clusters = None
    if codes is not None and np.unique(codes[known]).size < known.sum():
        n_groups = int(np.unique(codes[known]).size)
        if n_groups >= MIN_CLUSTERS:
            clusters = codes
            notes.append(f"Rows that share a value of the {column} column are not treated as independent: {int(known.sum())} rows "
                         f"in {n_groups} groups. Intervals and p values use the cluster-robust variance, and at least "
                         f"{MIN_EVENTS} groups with a death are needed. The deaths column counts groups with a death, and the "
                         "proportional-hazards check uses one row of each group.")
        else:
            warnings.append(f"Rows share values of the {column} column ({n_groups} values for {int(known.sum())} rows), and the "
                            "mortality tests treat every row as independent. If a value marks one person or family, these "
                            "intervals and p values are too optimistic.")

    tests = "likelihood-ratio tests" if clusters is None else "cluster-robust Wald tests"
    notes.insert(1, f"Holm adjustment across the predictors of this table ({tests}).")

    results: List[Dict[str, Any]] = []
    for pid, values in predictions.items():
        pred = values.reindex(index).to_numpy(dtype=float) if isinstance(values, pd.Series) else np.asarray(values, dtype=float)
        gap = st.residual_acceleration(age, pred)
        keep = known & np.isfinite(gap) & (np.isfinite(male) if use_sex else True)
        row: Dict[str, Any] = {"predictor": pid, "label": labels.get(pid, pid), "kind": kinds.get(pid, "model"),
                               "n": int(keep.sum()), "events": int(event[keep].sum()) if keep.any() else 0}
        counted, unit = row["events"], "deaths"
        if clusters is not None:
            row["groups"] = int(np.unique(clusters[keep]).size)
            counted = row["groups_with_events"] = int(np.unique(clusters[keep][event[keep] == 1]).size)
            unit = "groups with a death"
        if counted < MIN_EVENTS:
            row.update(status="too_few_events", detail=f"{counted} {unit}; at least {MIN_EVENTS} are needed.")
        else:
            row.update(_row(time[keep], event[keep], age[keep], male[keep] if use_sex else None, gap[keep],
                            n_boot=min(n_boot, 500), seed=seed, clusters=None if clusters is None else clusters[keep]))
        results.append(row)

    fitted = [r for r in results if r["status"] == "ok"]
    for r, p in zip(fitted, st.holm_adjust([r["p"] for r in fitted])):
        r["p_holm"] = p
    if fitted:
        events = min(r.get("groups_with_events", r["events"]) for r in fitted)
        parameters = max(r["parameters"] for r in fitted)
        if events < EVENTS_PER_PARAMETER * parameters:
            warnings.append(f"Only {events} deaths for a model with {parameters} terms: the estimates are unstable, so read them as "
                            "exploratory.")
    if summary["median_follow_up_years"] is not None and summary["median_follow_up_years"] < SHORT_FOLLOW_UP_YEARS:
        warnings.append(f"Median follow-up is {summary['median_follow_up_years']:.1f} years. Over so short a window an association can "
                        "reflect illness already present at the examination.")
    if any(r.get("ph_p") is not None and r["ph_p"] < 0.05 for r in fitted):
        warnings.append("For at least one predictor the hazard ratio appears to change over follow-up (proportional-hazards test "
                        "p < 0.05), so a single hazard ratio summarises it poorly.")
    if any(r["kind"] == "reference" for r in fitted):
        notes.append("Reference clocks such as PhenoAge were developed to predict mortality or health, the models here to predict "
                     "chronological age; the clock is a positive control rather than a competitor on equal terms.")

    status = "ok" if fitted else ("too_few_events" if all(r["status"] == "too_few_events" for r in results) else "not_estimable")
    outcome = dict(summary)
    outcome.update({"url": ds.outcome_info.get("url"), "counts": ds.outcome_info.get("counts"),
                    "time_origin": ds.outcome_info.get("time_origin"), "sha256": ds.outcomes_sha256()})
    return {
        "status": status, "question": QUESTION if use_sex else QUESTION.replace(" and sex", ""), "outcome": outcome,
        "clustered": None if clusters is None else {"column": column, "groups": int(np.unique(clusters[known]).size)},
        "adjusted_for": ["age", "age squared"] + (["sex"] if use_sex else []),
        "min_events": MIN_EVENTS, "results": results, "warnings": warnings, "notes": notes,
    }
