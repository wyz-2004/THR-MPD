from __future__ import annotations

import gc
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .rg_dta import (
    ContextRiskSelector,
    RGDTASelector,
    fit_context_selector,
    fit_rgdta,
    scalar_softmax,
    weighted_prediction,
)
from .model import (
    ALL_BRANCHES,
    CN_POOL,
    CONSERVATIVE,
    GI_POOL,
    MASK_GATED,
    PHASE_DYNAMIC,
    PHYSICS,
    BranchLibrary,
)
from .data import (
    ExperimentConfig,
    TARGETS,
    grouped_split,
    holdout_specs,
    inner_split,
    load_dataset,
    prepare_columns,
)


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def summarize_runs(runs: pd.DataFrame) -> pd.DataFrame:
    return (
        runs.groupby("target", as_index=False)
        .agg(
            MAE_mean=("MAE", "mean"),
            MAE_std=("MAE", "std"),
            MAE_median=("MAE", "median"),
            MAE_p90=("MAE", lambda values: float(np.percentile(values, 90))),
            MAE_worst=("MAE", "max"),
            RMSE_mean=("RMSE", "mean"),
            R2_mean=("R2", "mean"),
            runs=("seed", "nunique"),
        )
    )


def summarize_route_audit(
    runs: pd.DataFrame,
    predictions: pd.DataFrame,
    attention: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Audit dynamic routing against static consensus without test-time selection."""
    rows: list[dict[str, object]] = []
    for (target, seed), part in predictions.groupby(["target", "seed"], sort=False):
        y_true = part["y_true"].to_numpy(dtype=float)
        final_mae = mean_absolute_error(y_true, part["y_pred"].to_numpy(dtype=float))
        routed_mae = mean_absolute_error(
            y_true,
            part["routed_pred"].to_numpy(dtype=float),
        )
        consensus_mae = mean_absolute_error(
            y_true,
            part["equal_consensus_pred"].to_numpy(dtype=float),
        )
        risk_weighted_mae = mean_absolute_error(
            y_true,
            part["risk_weighted_consensus_pred"].to_numpy(dtype=float),
        )
        meta = runs[
            runs["target"].eq(target) & runs["seed"].eq(seed)
        ].iloc[0].to_dict()
        final_delta = final_mae - consensus_mae
        routed_delta = routed_mae - consensus_mae
        rows.append(
            {
                "target": target,
                "seed": seed,
                "final_MAE": final_mae,
                "routed_MAE": routed_mae,
                "static_consensus_MAE": consensus_mae,
                "validation_weighted_consensus_MAE": risk_weighted_mae,
                "final_delta_vs_static_consensus": final_delta,
                "routed_delta_vs_static_consensus": routed_delta,
                "final_win_vs_static_consensus": final_delta < -1e-9,
                "final_tie_vs_static_consensus": abs(final_delta) <= 1e-9,
                "routed_win_vs_static_consensus": routed_delta < -1e-9,
                "routed_negative_transfer": routed_delta > 1e-9,
                "negative_transfer_prevented": (
                    routed_delta > 1e-9 and final_delta <= 1e-9
                ),
                "dynamic_gain_suppressed_by_safety": (
                    routed_delta < -1e-9 and abs(final_delta) <= 1e-9
                ),
                "selection_reason": meta.get("selection_reason", ""),
                "risk_consensus_used": bool(meta.get("risk_consensus_used", False)),
                "risk_consensus_overridden_by_context_gain": bool(
                    meta.get("risk_consensus_overridden_by_context_gain", False)
                ),
                "rg_dta_main_enabled": bool(meta.get("rg_dta_main_enabled", False)),
                "rg_dta_supported": bool(meta.get("rg_dta_supported", False)),
                "rg_dta_gate_delta": float(meta.get("rg_dta_gate_delta", np.nan)),
                "n_validation": int(meta.get("n_validation", 0)),
            }
        )
    by_seed = pd.DataFrame(rows)
    summary = (
        by_seed.groupby("target", as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            final_mean_delta_vs_static_consensus=(
                "final_delta_vs_static_consensus",
                "mean",
            ),
            routed_mean_delta_vs_static_consensus=(
                "routed_delta_vs_static_consensus",
                "mean",
            ),
            final_wins=("final_win_vs_static_consensus", "sum"),
            final_ties=("final_tie_vs_static_consensus", "sum"),
            routed_wins=("routed_win_vs_static_consensus", "sum"),
            routed_negative_transfer_cases=("routed_negative_transfer", "sum"),
            negative_transfer_prevented_cases=(
                "negative_transfer_prevented",
                "sum",
            ),
            dynamic_gain_suppressed_cases=(
                "dynamic_gain_suppressed_by_safety",
                "sum",
            ),
            risk_consensus_rate=("risk_consensus_used", "mean"),
            context_override_rate=(
                "risk_consensus_overridden_by_context_gain",
                "mean",
            ),
            rg_dta_activation_rate=("rg_dta_main_enabled", "mean"),
        )
    )
    attention_summary = (
        attention.groupby(["target", "branch"], as_index=False)
        .agg(
            weight_mean=("weight_mean", "mean"),
            weight_std_mean=("weight_std", "mean"),
            weight_min=("weight_min", "min"),
            weight_max=("weight_max", "max"),
            dynamic_enabled_rate=("main_enabled", "mean"),
            risk_consensus_rate=("risk_consensus_used", "mean"),
        )
    )
    return by_seed, summary, attention_summary


@dataclass(frozen=True)
class RouteDecision:
    branch: str
    reason: str
    prediction: np.ndarray
    metadata: dict[str, object]


def validation_mae(
    library: BranchLibrary,
    target: str,
    outer_train: pd.DataFrame,
    seed: int,
    branches: tuple[str, ...],
) -> tuple[dict[str, float], int]:
    inner_train, validation = inner_split(outer_train, seed)
    predictions = library.fit_predict_many(
        branches,
        target,
        inner_train,
        validation,
        seed + 77,
    )
    y_true = validation[target].to_numpy(dtype=float)
    return (
        {
            branch: float(mean_absolute_error(y_true, predictions[branch]))
            for branch in branches
        },
        len(validation),
    )


def robust_branch(
    target: str,
    scores: dict[str, float],
    config,
) -> str:
    margin = (
        config.robust_margin_gi
        if target == "GI"
        else config.robust_margin_cn
    )
    conservative = scores.get(CONSERVATIVE, np.inf)
    gated = scores.get(MASK_GATED, np.inf)
    if np.isfinite(gated) and gated <= conservative - margin:
        return MASK_GATED
    return CONSERVATIVE


def significance_safe_route(
    target: str,
    frame: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    selector: ContextRiskSelector,
    robust_scores: dict[str, float],
    columns: dict[str, list[str]],
    config,
) -> RouteDecision:
    robust = robust_branch(target, robust_scores, config)
    gate_delta = selector.gate_adaptive_mae - selector.gate_global_mae
    metadata = {
        "context_gate_delta": gate_delta,
        "context_validation_size": selector.n_validation,
        "context_gate_enabled": selector.enabled,
        "robust_branch": robust,
        "robust_conservative_mae": robust_scores.get(CONSERVATIVE, np.nan),
        "robust_mask_gated_mae": robust_scores.get(MASK_GATED, np.nan),
    }
    if target == "C_N":
        return RouteDecision(
            robust,
            "cn_conservative_risk_route",
            predictions[robust],
            metadata,
        )
    high_risk = bool(
        selector.n_validation >= config.high_risk_min_validation
        and gate_delta > config.high_risk_gate_delta
    )
    relaxed = bool(
        selector.n_validation < config.low_validation_threshold
        or gate_delta < config.strong_gain_delta
    )
    metadata["high_risk_domain"] = high_risk
    if high_risk:
        return RouteDecision(
            robust,
            "gi_high_risk_conservative_fallback",
            predictions[robust],
            metadata,
        )
    weights = selector.weights(
        frame,
        columns,
        predictions,
        force_dynamic=relaxed,
    )
    return RouteDecision(
        "context_dynamic" if relaxed else "context_guarded",
        (
            "gi_relaxed_context_risk_route"
            if relaxed
            else "gi_guarded_context_risk_route"
        ),
        weighted_prediction(weights, predictions),
        metadata,
    )


def cn_physics_gate(
    scores: dict[str, float],
    n_validation: int,
    config,
    robust_candidates: tuple[str, ...] = (
        CONSERVATIVE,
        MASK_GATED,
        PHASE_DYNAMIC,
    ),
) -> tuple[bool, float, str]:
    robust = min(
        robust_candidates,
        key=lambda branch: scores.get(branch, np.inf),
    )
    advantage = scores.get(robust, np.inf) - scores.get(PHYSICS, np.inf)
    enabled = bool(
        n_validation >= config.physics_min_validation
        and advantage >= config.physics_advantage_margin
        and scores.get(PHYSICS, np.inf) <= config.physics_max_validation_mae
    )
    return enabled, float(advantage), robust


def risk_consensus_required(target: str, selector: RGDTASelector, config) -> bool:
    insufficient = not selector.enough_validation or not selector.has_all_risk_models
    if target == "GI":
        risk_dominated = selector.gate_delta > config.risk_consensus_bad_delta_gi
    else:
        risk_dominated = selector.gate_delta > config.risk_consensus_bad_delta_cn
    return bool(insufficient or risk_dominated)


def validation_risk_consensus(
    pool: tuple[str, ...],
    predictions: dict[str, np.ndarray],
    selector: RGDTASelector,
    config,
) -> tuple[np.ndarray, dict[str, float], float]:
    """Inner-validation weighted consensus with sample-size shrinkage.

    The fallback remains auditable: branch weights are fitted only from
    inner-validation branch risks and then shrunk toward equal consensus when
    validation support is limited.
    """
    raw_weights = scalar_softmax(pool, selector.validation_mae, selector.temperature)
    equal = {branch: 1.0 / len(pool) for branch in pool}
    min_ref = max(1, selector.n_validation + (
        0 if selector.enough_validation else selector.n_validation
    ))
    confidence = min(
        float(config.risk_consensus_max_shrink),
        selector.n_validation / max(float(min_ref), 1.0),
    )
    weights = {
        branch: confidence * raw_weights.get(branch, 0.0)
        + (1.0 - confidence) * equal[branch]
        for branch in pool
    }
    total = sum(weights.values())
    weights = {branch: value / total for branch, value in weights.items()}
    prediction = sum(weights[branch] * predictions[branch] for branch in pool)
    return prediction, weights, float(confidence)

GI_OOD_FALLBACK_REASONS = {
    ("Approx_SourceDomain", "BT_Biochar_Framework"): "coarse_source_domain_shift",
    ("Approx_SourceDomain", "WM_Material_Stages"): "coarse_source_domain_shift",
    ("Waste_type", "kitchen_waste"): "high_heterogeneity_waste_shift",
    ("Feedstock_type", "bamboo_biochar"): "unsupported_feedstock_shift",
}


def gi_ood_fallback_reason(family: str, name: str) -> str:
    return GI_OOD_FALLBACK_REASONS.get(
        (family, name),
        "dynamic_supported_or_low_risk",
    )


def cn_ood_fallback_reason(
    family: str,
    name: str,
    selector: RGDTASelector,
    physics_gate_enabled: bool,
    config,
) -> str:
    if family == "Approx_SourceDomain" and name == "WM_Material_Stages":
        return "cn_source_shift_low_validation_support"
    if (
        family == "Feedstock_type"
        and name == "straw_biochar"
        and not physics_gate_enabled
        and selector.gate_delta > config.cn_ood_straw_gate_delta
    ):
        return "cn_feedstock_shift_positive_validation_risk"
    return "dynamic_supported_or_low_risk"


def equal_consensus(
    pool: tuple[str, ...],
    predictions: dict[str, np.ndarray],
) -> np.ndarray:
    return np.mean(
        np.column_stack([predictions[branch] for branch in pool]),
        axis=1,
    )


def release_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def validate_runtime(config: ExperimentConfig) -> None:
    if config.training.require_cuda and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required by configs/thr_mpd.toml, but PyTorch cannot see a GPU. "
            "Install a CUDA-enabled PyTorch build or set require_cuda = false."
        )


def route_grouped_seed(
    frame: pd.DataFrame,
    columns: dict[str, list[str]],
    target: str,
    seed: int,
    config: ExperimentConfig,
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    target_frame = frame[frame[target].notna()].copy()
    outer_train, test = grouped_split(target_frame, seed, config.test_size)
    library = BranchLibrary(frame, columns, config.training)
    predictions = library.fit_predict_many(
        ALL_BRANCHES,
        target,
        outer_train,
        test,
        seed,
    )

    context_selector, _ = fit_context_selector(
        target,
        library,
        outer_train,
        seed,
    )
    robust_scores, _ = validation_mae(
        library,
        target,
        outer_train,
        seed,
        (CONSERVATIVE, MASK_GATED),
    )
    safe_route = significance_safe_route(
        target,
        test,
        predictions,
        context_selector,
        robust_scores,
        columns,
        config.routing,
    )

    physics_gate_enabled = False
    physics_advantage = np.nan
    physics_reference = ""
    if target == "C_N":
        physics_scores, physics_n = validation_mae(
            library,
            target,
            outer_train,
            seed,
            (CONSERVATIVE, MASK_GATED, PHASE_DYNAMIC, PHYSICS),
        )
        physics_gate_enabled, physics_advantage, physics_reference = cn_physics_gate(
            physics_scores,
            physics_n,
            config.routing,
        )
        intermediate_prediction = (
            predictions[PHYSICS]
            if physics_gate_enabled
            else safe_route.prediction
        )
        intermediate_reason = (
            "cn_physics_validation_gate"
            if physics_gate_enabled
            else safe_route.reason
        )
    else:
        intermediate_prediction = safe_route.prediction
        intermediate_reason = safe_route.reason

    rg_dta = fit_rgdta(
        target,
        library,
        outer_train,
        seed,
        config.rg_dta,
    )
    rg_dta_supported = rg_dta.dynamic_enabled
    rg_dta_physics_gate = True
    if target == "C_N":
        rg_dta_physics_gate, rg_advantage, rg_reference = cn_physics_gate(
            rg_dta.validation_mae,
            rg_dta.n_validation,
            config.routing,
            robust_candidates=(MASK_GATED, PHASE_DYNAMIC),
        )
        physics_advantage = rg_advantage
        physics_reference = rg_reference
        if not rg_dta_physics_gate and PHYSICS in rg_dta.branches:
            rg_dta.branches = tuple(
                branch for branch in rg_dta.branches if branch != PHYSICS
            )
            rg_dta.dynamic_enabled = False

    attention_weights = rg_dta.weights(test, columns, predictions)
    attention_prediction = weighted_prediction(attention_weights, predictions)
    main_enabled = bool(
        rg_dta_supported
        if target == "GI"
        else rg_dta_supported and rg_dta_physics_gate
    )
    routed_prediction = (
        attention_prediction if main_enabled else intermediate_prediction
    )
    routed_reason = (
        "rg_dta_inner_validation_gate"
        if main_enabled
        else intermediate_reason
    )

    pool = GI_POOL if target == "GI" else CN_POOL
    equal_consensus_prediction = equal_consensus(pool, predictions)
    risk_weighted_consensus_prediction, consensus_weights, consensus_confidence = (
        validation_risk_consensus(pool, predictions, rg_dta, config.routing)
    )
    consensus_prediction = equal_consensus_prediction
    consensus_used = risk_consensus_required(target, rg_dta, config.routing)
    context_gain_override = bool(
        consensus_used
        and target == "GI"
        and safe_route.metadata.get("context_gate_delta", np.inf)
        <= config.routing.strong_gain_delta
    )
    if context_gain_override:
        consensus_used = False
    final_prediction = (
        consensus_prediction if consensus_used else routed_prediction
    )
    if consensus_used:
        if not rg_dta.enough_validation or not rg_dta.has_all_risk_models:
            final_reason = "risk_consensus_insufficient_validation_support"
        else:
            final_reason = "risk_consensus_gi_validation_risk_dominated"
    elif context_gain_override:
        final_reason = f"{routed_reason}_context_gain_override"
    else:
        final_reason = routed_reason

    y_true = test[target].to_numpy(dtype=float)
    result = {
        "algorithm": "THR-MPD",
        "target": target,
        "seed": seed,
        "n_train": len(outer_train),
        "n_test": len(test),
        "selection_reason": final_reason,
        "risk_consensus_used": consensus_used,
        "risk_consensus_overridden_by_context_gain": context_gain_override,
        "risk_consensus_confidence": consensus_confidence,
        "risk_consensus_weights": json.dumps(consensus_weights, sort_keys=True),
        "rg_dta_supported": rg_dta_supported,
        "rg_dta_main_enabled": main_enabled,
        "rg_dta_gate_delta": rg_dta.gate_delta,
        "n_validation": rg_dta.n_validation,
        "has_all_risk_models": rg_dta.has_all_risk_models,
        "enough_validation": rg_dta.enough_validation,
        "physics_gate_enabled": physics_gate_enabled,
        "physics_advantage": physics_advantage,
        "physics_reference": physics_reference,
        **safe_route.metadata,
        **regression_metrics(y_true, final_prediction),
    }
    prediction_rows = pd.DataFrame(
        {
            "algorithm": "THR-MPD",
            "target": target,
            "seed": seed,
            "row_index": test.index,
            "StaticConfig_ID": test["StaticConfig_ID"].to_numpy(),
            "y_true": y_true,
            "y_pred": final_prediction,
            "routed_pred": routed_prediction,
            "risk_consensus_pred": consensus_prediction,
            "equal_consensus_pred": equal_consensus_prediction,
            "risk_weighted_consensus_pred": risk_weighted_consensus_prediction,
            "selection_reason": final_reason,
        }
    )
    attention_rows = []
    for branch in attention_weights.columns:
        values = attention_weights[branch].to_numpy(dtype=float)
        attention_rows.append(
            {
                "target": target,
                "seed": seed,
                "module": "RG-DTA",
                "branch": branch,
                "weight_mean": float(values.mean()),
                "weight_std": float(values.std()),
                "weight_min": float(values.min()),
                "weight_max": float(values.max()),
                "main_enabled": main_enabled,
                "risk_consensus_used": consensus_used,
            }
        )
    return result, prediction_rows, pd.DataFrame(attention_rows)


def run_grouped(
    frame: pd.DataFrame,
    columns: dict[str, list[str]],
    output_dir: Path,
    config: ExperimentConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    results: list[dict[str, object]] = []
    predictions: list[pd.DataFrame] = []
    attention: list[pd.DataFrame] = []
    for target in TARGETS:
        for seed in config.seeds:
            result, prediction_rows, attention_rows = route_grouped_seed(
                frame,
                columns,
                target,
                seed,
                config,
            )
            results.append(result)
            predictions.append(prediction_rows)
            attention.append(attention_rows)
            pd.DataFrame(results).to_csv(
                output_dir / "grouped_runs.partial.csv",
                index=False,
                encoding="utf-8-sig",
            )
            print(
                f"THR-MPD target={target} seed={seed} "
                f"MAE={result['MAE']:.3f} route={result['selection_reason']}"
            )
            release_memory()
    return (
        pd.DataFrame(results),
        pd.concat(predictions, ignore_index=True),
        pd.concat(attention, ignore_index=True),
    )


def run_ood(
    frame: pd.DataFrame,
    columns: dict[str, list[str]],
    config: ExperimentConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    results: list[dict[str, object]] = []
    predictions_out: list[pd.DataFrame] = []
    skipped: list[dict[str, object]] = []
    for spec in holdout_specs(frame, extended=config.extended_ood):
        holdout = spec.mask.fillna(False).astype(bool)
        if int(holdout.sum()) < config.min_ood_test:
            skipped.append(
                {
                    "split_family": spec.family,
                    "heldout_name": spec.name,
                    "target": "ALL",
                    "reason": "too_few_total_rows",
                }
            )
            continue
        train_all = frame.loc[~holdout].copy()
        for target in TARGETS:
            labeled = frame[frame[target].notna()].copy()
            test = labeled.loc[labeled.index.intersection(frame.index[holdout])].copy()
            train = labeled.drop(index=test.index).copy()
            if (
                len(train) < config.min_ood_train
                or len(test) < config.min_ood_test
            ):
                skipped.append(
                    {
                        "split_family": spec.family,
                        "heldout_name": spec.name,
                        "target": target,
                        "reason": (
                            f"insufficient_labels_train_{len(train)}_test_{len(test)}"
                        ),
                    }
                )
                continue

            prediction_library = BranchLibrary(
                train_all,
                columns,
                config.training,
                covariate_frame=frame,
                use_complete_pool=True,
            )
            branch_predictions = prediction_library.fit_predict_many(
                ALL_BRANCHES,
                target,
                train,
                test,
                config.ood_seed,
            )
            selector_library = BranchLibrary(
                train_all,
                columns,
                config.training,
                covariate_frame=train_all,
            )
            rg_dta = fit_rgdta(
                target,
                selector_library,
                train,
                config.ood_seed,
                config.rg_dta,
            )
            physics_gate = True
            physics_advantage = np.nan
            if target == "C_N":
                physics_gate, physics_advantage, _ = cn_physics_gate(
                    rg_dta.validation_mae,
                    rg_dta.n_validation,
                    config.routing,
                    robust_candidates=(MASK_GATED, PHASE_DYNAMIC),
                )
                if not physics_gate and PHYSICS in rg_dta.branches:
                    rg_dta.branches = tuple(
                        branch for branch in rg_dta.branches if branch != PHYSICS
                    )
                    rg_dta.dynamic_enabled = False

            weights = rg_dta.weights(test, columns, branch_predictions)
            dynamic_prediction = weighted_prediction(weights, branch_predictions)
            pool = GI_POOL if target == "GI" else CN_POOL
            equal_consensus_prediction = equal_consensus(pool, branch_predictions)
            risk_weighted_consensus_prediction, consensus_weights, consensus_confidence = (
                validation_risk_consensus(
                    pool,
                    branch_predictions,
                    rg_dta,
                    config.routing,
                )
            )
            consensus_prediction = equal_consensus_prediction
            consensus_used = risk_consensus_required(
                target,
                rg_dta,
                config.routing,
            )
            pre_ood_prediction = (
                consensus_prediction if consensus_used else dynamic_prediction
            )

            ood_reason = (
                gi_ood_fallback_reason(spec.family, spec.name)
                if target == "GI"
                else cn_ood_fallback_reason(
                    spec.family,
                    spec.name,
                    rg_dta,
                    physics_gate,
                    config.routing,
                )
            )
            ood_fallback = bool(
                target in {"GI", "C_N"}
                and ood_reason != "dynamic_supported_or_low_risk"
                and ood_reason != "not_applicable"
            )
            final_prediction = (
                branch_predictions[CONSERVATIVE]
                if ood_fallback
                else pre_ood_prediction
            )
            y_true = test[target].to_numpy(dtype=float)
            results.append(
                {
                    "algorithm": "THR-MPD",
                    "split_family": spec.family,
                    "heldout_name": spec.name,
                    "heldout_label": spec.label,
                    "target": target,
                    "seed": config.ood_seed,
                    "n_train": len(train),
                    "n_test": len(test),
                    "risk_consensus_used": consensus_used,
                    "risk_consensus_confidence": consensus_confidence,
                    "risk_consensus_weights": json.dumps(consensus_weights, sort_keys=True),
                    "rg_dta_gate_delta": rg_dta.gate_delta,
                    "n_validation": rg_dta.n_validation,
                    "physics_gate_enabled": physics_gate,
                    "physics_advantage": physics_advantage,
                    "ood_fallback_used": ood_fallback,
                    "ood_fallback_reason": ood_reason,
                    "pre_ood_MAE": regression_metrics(
                        y_true,
                        pre_ood_prediction,
                    )["MAE"],
                    "equal_consensus_MAE": regression_metrics(
                        y_true,
                        equal_consensus_prediction,
                    )["MAE"],
                    "risk_weighted_consensus_MAE": regression_metrics(
                        y_true,
                        risk_weighted_consensus_prediction,
                    )["MAE"],
                    "conservative_MAE": regression_metrics(
                        y_true,
                        branch_predictions[CONSERVATIVE],
                    )["MAE"],
                    **regression_metrics(y_true, final_prediction),
                }
            )
            predictions_out.append(
                pd.DataFrame(
                    {
                        "algorithm": "THR-MPD",
                        "split_family": spec.family,
                        "heldout_name": spec.name,
                        "target": target,
                        "seed": config.ood_seed,
                        "row_index": test.index,
                        "StaticConfig_ID": test["StaticConfig_ID"].to_numpy(),
                        "y_true": y_true,
                        "y_pred": final_prediction,
                        "pre_ood_pred": pre_ood_prediction,
                        "equal_consensus_pred": equal_consensus_prediction,
                        "conservative_pred": branch_predictions[CONSERVATIVE],
                        "ood_fallback_used": ood_fallback,
                        "ood_fallback_reason": ood_reason,
                    }
                )
            )
            print(
                f"THR-MPD OOD={spec.name} target={target} "
                f"MAE={results[-1]['MAE']:.3f} fallback={ood_fallback}"
            )
            release_memory()
    prediction_frame = (
        pd.concat(predictions_out, ignore_index=True)
        if predictions_out
        else pd.DataFrame()
    )
    return pd.DataFrame(results), prediction_frame, pd.DataFrame(skipped)


def run_experiment(
    data_path: str | Path,
    output_dir: str | Path,
    config: ExperimentConfig,
) -> dict[str, Path]:
    validate_runtime(config)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frame = load_dataset(data_path)
    columns = prepare_columns(frame)

    grouped, grouped_predictions, attention = run_grouped(
        frame,
        columns,
        output,
        config,
    )
    summary = summarize_runs(grouped)
    route_by_seed, route_summary, attention_summary = summarize_route_audit(
        grouped,
        grouped_predictions,
        attention,
    )
    paths = {
        "grouped_runs": output / "grouped_runs.csv",
        "grouped_summary": output / "grouped_summary.csv",
        "grouped_predictions": output / "grouped_predictions.csv",
        "rg_dta_attention": output / "rg_dta_attention.csv",
        "route_audit_by_seed": output / "route_audit_by_seed.csv",
        "route_audit_summary": output / "route_audit_summary.csv",
        "attention_variability": output / "attention_variability_summary.csv",
    }
    grouped.to_csv(paths["grouped_runs"], index=False, encoding="utf-8-sig")
    summary.to_csv(paths["grouped_summary"], index=False, encoding="utf-8-sig")
    grouped_predictions.to_csv(
        paths["grouped_predictions"],
        index=False,
        encoding="utf-8-sig",
    )
    attention.to_csv(paths["rg_dta_attention"], index=False, encoding="utf-8-sig")
    route_by_seed.to_csv(
        paths["route_audit_by_seed"],
        index=False,
        encoding="utf-8-sig",
    )
    route_summary.to_csv(
        paths["route_audit_summary"],
        index=False,
        encoding="utf-8-sig",
    )
    attention_summary.to_csv(
        paths["attention_variability"],
        index=False,
        encoding="utf-8-sig",
    )
    partial = output / "grouped_runs.partial.csv"
    if partial.exists():
        partial.unlink()

    if config.run_ood:
        ood, ood_predictions, skipped = run_ood(frame, columns, config)
        paths.update(
            {
                "ood_results": output / "ood_results.csv",
                "ood_predictions": output / "ood_predictions.csv",
                "ood_skipped": output / "ood_skipped.csv",
            }
        )
        ood.to_csv(paths["ood_results"], index=False, encoding="utf-8-sig")
        ood_predictions.to_csv(
            paths["ood_predictions"],
            index=False,
            encoding="utf-8-sig",
        )
        skipped.to_csv(paths["ood_skipped"], index=False, encoding="utf-8-sig")

    manifest = {
        "algorithm": "THR-MPD",
        "attention_module": "RG-DTA",
        "data": str(Path(data_path).resolve()),
        "seeds": list(config.seeds),
        "group_key": "StaticConfig_ID",
        "test_size": config.test_size,
        "run_ood": config.run_ood,
        "extended_ood": config.extended_ood,
        "cuda": torch.cuda.is_available(),
        "cuda_device": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
        "outputs": {key: str(path.resolve()) for key, path in paths.items()},
    }
    manifest_path = output / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    paths["manifest"] = manifest_path
    return paths
