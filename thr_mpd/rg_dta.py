from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from .model import (
    CN_POOL,
    CONSERVATIVE,
    GI_CONTEXT_POOL,
    GI_POOL,
    MASK_GATED,
    PHASE_DYNAMIC,
    PHYSICS,
    TEMPORAL,
    BranchLibrary,
)
from .data import (
    DYNAMIC_VALUE_COLUMNS,
    RGDTAConfig,
    STATIC_VALUE_COLUMNS,
    inner_split,
    selector_split,
)


LEGACY_SEED_LENGTH = {
    CONSERVATIVE: 29,
    MASK_GATED: 22,
    PHASE_DYNAMIC: 33,
    TEMPORAL: 15,
    PHYSICS: 15,
}


def branch_seed_length(branch: str) -> int:
    """Return a stable random-stream offset for each branch."""
    return LEGACY_SEED_LENGTH[branch]


def row_softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.nanmax(values, axis=1, keepdims=True)
    raw = np.exp(np.clip(shifted, -60, 60))
    denominator = raw.sum(axis=1, keepdims=True)
    return raw / np.where(denominator <= 0, 1.0, denominator)


def weighted_prediction(
    weights: pd.DataFrame,
    predictions: dict[str, np.ndarray],
) -> np.ndarray:
    output = np.zeros(len(weights), dtype=float)
    for branch in weights.columns:
        output += weights[branch].to_numpy(dtype=float) * predictions[branch]
    return output


def prediction_features(
    branches: tuple[str, ...] | list[str],
    predictions: dict[str, np.ndarray],
) -> pd.DataFrame:
    output = pd.DataFrame(
        {f"pred__{branch}": np.asarray(predictions[branch], dtype=float) for branch in branches}
    )
    values = output.to_numpy(dtype=float)
    output["pred_mean"] = np.nanmean(values, axis=1)
    output["pred_std"] = np.nanstd(values, axis=1)
    output["pred_range"] = np.nanmax(values, axis=1) - np.nanmin(values, axis=1)
    return output


def context_features(
    frame: pd.DataFrame,
    columns: dict[str, list[str]],
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    output = pd.DataFrame(index=frame.index)
    day = frame["Compost_time_day"].astype(float).fillna(0.0).clip(lower=0.0)
    output["time"] = day
    output["log_time"] = np.log1p(day)
    output["mask_density"] = (
        frame[columns["miss_cols"]].astype(float).mean(axis=1).fillna(0.0)
    )
    dynamic_miss = [
        f"miss_{column}"
        for column in DYNAMIC_VALUE_COLUMNS
        if f"miss_{column}" in frame
    ]
    static_miss = [
        f"miss_{column}"
        for column in STATIC_VALUE_COLUMNS
        if f"miss_{column}" in frame
    ]
    output["dynamic_mask_density"] = (
        frame[dynamic_miss].astype(float).mean(axis=1).fillna(0.0)
        if dynamic_miss else 0.0
    )
    output["static_mask_density"] = (
        frame[static_miss].astype(float).mean(axis=1).fillna(0.0)
        if static_miss else 0.0
    )
    for column in (
        "SourceConfidence",
        "Amendment_rate_pct",
        "Pyrolysis_temperature_C",
        "Initial_C_N",
        "Initial_pH",
        "Initial_moisture_pct",
    ):
        if column in frame:
            output[column] = frame[column].astype(float).fillna(0.0)
    aligned = predictions.copy()
    aligned.index = frame.index
    return pd.concat([output, aligned], axis=1).replace(
        [np.inf, -np.inf], 0.0
    ).fillna(0.0)


def rgdta_context_features(
    frame: pd.DataFrame,
    columns: dict[str, list[str]],
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    output = context_features(frame, columns, predictions)
    day = frame["Compost_time_day"].astype(float).fillna(0.0).clip(lower=0.0)
    phase = (np.log1p(day) / np.log1p(90.0)).clip(0.0, 1.2)
    output["phase_proxy"] = phase
    output["phase_early"] = (phase <= 0.33).astype(float)
    output["phase_active"] = ((phase > 0.33) & (phase <= 0.70)).astype(float)
    output["phase_late"] = (phase > 0.70).astype(float)
    if "SourceConfidence" in frame:
        output["source_confidence"] = frame["SourceConfidence"].astype(float).fillna(0.0)
    return output.replace([np.inf, -np.inf], 0.0).fillna(0.0)


def candidate_features(
    context: pd.DataFrame,
    predictions: pd.DataFrame,
    branch: str,
) -> pd.DataFrame:
    output = context.copy()
    candidate = predictions[f"pred__{branch}"].to_numpy(dtype=float)
    branch_columns = [c for c in predictions.columns if c.startswith("pred__")]
    median = predictions[branch_columns].median(axis=1).to_numpy(dtype=float)
    output["candidate_pred"] = candidate
    output["candidate_abs_dev_from_median"] = np.abs(candidate - median)
    output["candidate_signed_dev_from_mean"] = (
        candidate - predictions["pred_mean"].to_numpy(dtype=float)
    )
    return output.replace([np.inf, -np.inf], 0.0).fillna(0.0)


def fit_error_model(
    features: pd.DataFrame,
    residual: np.ndarray,
    seed: int,
) -> HistGradientBoostingRegressor | None:
    if len(features) < 100 or np.nanstd(residual) < 1e-9:
        return None
    model = HistGradientBoostingRegressor(
        max_iter=90,
        learning_rate=0.04,
        max_leaf_nodes=7,
        min_samples_leaf=max(12, min(40, len(features) // 12)),
        l2_regularization=0.10,
        random_state=seed,
    )
    model.fit(features, residual)
    return model


def subset_predictions(
    predictions: dict[str, np.ndarray],
    frame: pd.DataFrame,
    subset: pd.DataFrame,
) -> dict[str, np.ndarray]:
    positions = frame.index.get_indexer(subset.index)
    return {branch: values[positions] for branch, values in predictions.items()}


def scalar_softmax(
    branches: tuple[str, ...] | list[str],
    validation_mae: dict[str, float],
    temperature: float,
) -> dict[str, float]:
    values = np.array([validation_mae.get(branch, np.inf) for branch in branches])
    finite = np.isfinite(values)
    if not finite.any():
        return {branch: 1.0 / len(branches) for branch in branches}
    values = np.where(finite, values, values[finite].max() + 5.0)
    raw = np.exp(-(values - values.min()) / max(temperature, 1e-6))
    return {branch: float(weight) for branch, weight in zip(branches, raw / raw.sum())}


def capped_global_weights(
    target: str,
    validation_mae: dict[str, float],
) -> dict[str, float]:
    branches = GI_CONTEXT_POOL if target == "GI" else (MASK_GATED, PHASE_DYNAMIC)
    temperature = 0.90 if target == "GI" else 0.18
    output = scalar_softmax(branches, validation_mae, temperature)
    if target == "C_N":
        best = min(branches, key=lambda branch: validation_mae.get(branch, np.inf))
        return {branch: float(branch == best) for branch in branches}
    output[PHASE_DYNAMIC] = min(output.get(PHASE_DYNAMIC, 0.0), 0.18)
    remaining = 1.0 - output[PHASE_DYNAMIC]
    neural_total = output.get(PHYSICS, 0.0) + output.get(TEMPORAL, 0.0)
    if neural_total <= 1e-9:
        output[PHYSICS], output[TEMPORAL] = remaining, 0.0
    else:
        output[PHYSICS] = remaining * output[PHYSICS] / neural_total
        output[TEMPORAL] = remaining * output[TEMPORAL] / neural_total
    total = sum(output.values())
    return {branch: value / total for branch, value in output.items()}


@dataclass
class ContextRiskSelector:
    """GI-side context-risk attention used by the target-heterogeneous RG-DTA route."""

    target: str
    branches: tuple[str, ...]
    global_weights: dict[str, float]
    risk_models: dict[str, HistGradientBoostingRegressor | None]
    constant_risks: dict[str, float]
    feature_columns: list[str]
    global_mix: float
    temperature: float
    enabled: bool
    gate_global_mae: float
    gate_adaptive_mae: float
    n_validation: int
    has_all_risk_models: bool

    def weights(
        self,
        frame: pd.DataFrame,
        columns: dict[str, list[str]],
        predictions: dict[str, np.ndarray],
        force_dynamic: bool = False,
        force_static: bool = False,
    ) -> pd.DataFrame:
        enabled = False if force_static else self.enabled or force_dynamic
        global_vector = np.array(
            [self.global_weights.get(branch, 0.0) for branch in self.branches]
        )
        global_vector = (
            global_vector / global_vector.sum()
            if global_vector.sum() > 0
            else np.full(len(self.branches), 1.0 / len(self.branches))
        )
        if not enabled:
            return pd.DataFrame(
                np.tile(global_vector, (len(frame), 1)),
                columns=self.branches,
                index=frame.index,
            )
        prediction_frame = prediction_features(self.branches, predictions)
        context = context_features(frame, columns, prediction_frame)
        risks = []
        for branch in self.branches:
            features = candidate_features(context, prediction_frame, branch).reindex(
                columns=self.feature_columns, fill_value=0.0
            )
            fallback = self.constant_risks[branch]
            model = self.risk_models.get(branch)
            if model is None:
                risk = np.full(len(frame), fallback)
            else:
                risk = np.asarray(model.predict(features), dtype=float)
                risk = np.maximum(np.where(np.isfinite(risk), risk, fallback), 0.0)
                risk = 0.70 * risk + 0.30 * fallback
            risks.append(risk)
        local = row_softmax(-np.vstack(risks).T / self.temperature)
        weights = self.global_mix * global_vector + (1 - self.global_mix) * local
        weights /= weights.sum(axis=1, keepdims=True)
        return pd.DataFrame(weights, columns=self.branches, index=frame.index)


def fit_context_selector(
    target: str,
    library: BranchLibrary,
    outer_train: pd.DataFrame,
    seed: int,
) -> tuple[ContextRiskSelector, dict[str, float]]:
    inner_train, validation = inner_split(outer_train, seed)
    branches = GI_CONTEXT_POOL if target == "GI" else (MASK_GATED, PHASE_DYNAMIC)
    predictions = library.fit_predict_many(
        branches, target, inner_train, validation, seed + 77
    )
    y = validation[target].to_numpy(dtype=float)
    validation_mae = {
        branch: float(mean_absolute_error(y, predictions[branch]))
        for branch in branches
    }
    global_weights = capped_global_weights(target, validation_mae)
    selector_fit, selector_gate = selector_split(validation, seed)
    fit_predictions = subset_predictions(predictions, validation, selector_fit)
    gate_predictions = subset_predictions(predictions, validation, selector_gate)
    prediction_frame = prediction_features(branches, fit_predictions)
    context = context_features(selector_fit, library.columns, prediction_frame)
    risk_models: dict[str, HistGradientBoostingRegressor | None] = {}
    constant_risks: dict[str, float] = {}
    feature_columns: list[str] | None = None
    fit_y = selector_fit[target].to_numpy(dtype=float)
    for branch in branches:
        residual = np.abs(fit_predictions[branch] - fit_y)
        features = candidate_features(context, prediction_frame, branch)
        if feature_columns is None:
            feature_columns = list(features.columns)
        features = features.reindex(columns=feature_columns, fill_value=0.0)
        constant_risks[branch] = float(np.nanmean(residual))
        risk_models[branch] = fit_error_model(
            features,
            residual,
            seed + 330 + branch_seed_length(branch),
        )
    provisional = ContextRiskSelector(
        target=target,
        branches=tuple(branches),
        global_weights=global_weights,
        risk_models=risk_models,
        constant_risks=constant_risks,
        feature_columns=feature_columns or [],
        global_mix=0.58 if target == "GI" else 0.70,
        temperature=1.25 if target == "GI" else 0.35,
        enabled=True,
        gate_global_mae=np.nan,
        gate_adaptive_mae=np.nan,
        n_validation=len(validation),
        has_all_risk_models=all(model is not None for model in risk_models.values()),
    )
    global_prediction = sum(
        global_weights.get(branch, 0.0) * gate_predictions[branch]
        for branch in branches
    )
    adaptive_prediction = weighted_prediction(
        provisional.weights(
            selector_gate, library.columns, gate_predictions, force_dynamic=True
        ),
        gate_predictions,
    )
    gate_y = selector_gate[target].to_numpy(dtype=float)
    global_mae = float(mean_absolute_error(gate_y, global_prediction))
    adaptive_mae = float(mean_absolute_error(gate_y, adaptive_prediction))
    min_gain = 0.05 if target == "GI" else 0.01
    enabled = bool(
        len(validation) >= 300
        and provisional.has_all_risk_models
        and adaptive_mae <= global_mae - min_gain
    )
    if enabled:
        full_prediction_frame = prediction_features(branches, predictions)
        full_context = context_features(
            validation,
            library.columns,
            full_prediction_frame,
        )
        feature_columns = None
        for branch in branches:
            residual = np.abs(predictions[branch] - y)
            features = candidate_features(
                full_context,
                full_prediction_frame,
                branch,
            )
            if feature_columns is None:
                feature_columns = list(features.columns)
            features = features.reindex(columns=feature_columns, fill_value=0.0)
            constant_risks[branch] = float(np.nanmean(residual))
            risk_models[branch] = fit_error_model(
                features,
                residual,
                seed + 19 + 330 + branch_seed_length(branch),
            )
        provisional.risk_models = risk_models
        provisional.constant_risks = constant_risks
        provisional.feature_columns = feature_columns or []
    provisional.enabled = enabled
    provisional.gate_global_mae = global_mae
    provisional.gate_adaptive_mae = adaptive_mae
    return provisional, validation_mae


@dataclass
class RGDTASelector:
    """Branch-risk attention used by the target-heterogeneous RG-DTA route."""

    target: str
    branches: tuple[str, ...]
    validation_mae: dict[str, float]
    risk_models: dict[str, HistGradientBoostingRegressor | None]
    constant_risks: dict[str, float]
    feature_columns: list[str]
    beta: float
    gamma: float
    temperature: float
    dynamic_enabled: bool
    n_validation: int
    gate_dynamic_mae: float
    gate_fixed_mae: float
    has_all_risk_models: bool
    enough_validation: bool

    @property
    def gate_delta(self) -> float:
        return self.gate_dynamic_mae - self.gate_fixed_mae

    def weights(
        self,
        frame: pd.DataFrame,
        columns: dict[str, list[str]],
        predictions: dict[str, np.ndarray],
    ) -> pd.DataFrame:
        if not self.dynamic_enabled:
            fixed = scalar_softmax(self.branches, self.validation_mae, self.temperature)
            vector = np.array([fixed[branch] for branch in self.branches])
            return pd.DataFrame(
                np.tile(vector, (len(frame), 1)),
                columns=self.branches,
                index=frame.index,
            )
        prediction_frame = prediction_features(self.branches, predictions)
        context = rgdta_context_features(frame, columns, prediction_frame)
        branch_values = prediction_frame[
            [f"pred__{branch}" for branch in self.branches]
        ].to_numpy()
        median = np.nanmedian(branch_values, axis=1)
        risks = []
        for branch in self.branches:
            features = candidate_features(context, prediction_frame, branch).reindex(
                columns=self.feature_columns, fill_value=0.0
            )
            fallback = self.constant_risks.get(
                branch, self.validation_mae.get(branch, 1.0)
            )
            model = self.risk_models.get(branch)
            if model is None:
                local = np.full(len(frame), fallback)
            else:
                local = np.asarray(model.predict(features), dtype=float)
                local = np.maximum(np.where(np.isfinite(local), local, fallback), 0.0)
                local = 0.65 * local + 0.35 * fallback
            uncertainty = np.abs(
                prediction_frame[f"pred__{branch}"].to_numpy() - median
            )
            risk = (
                local
                + self.beta * self.validation_mae.get(branch, fallback)
                + self.gamma * uncertainty
            )
            risks.append(risk)
        return pd.DataFrame(
            row_softmax(-np.vstack(risks).T / self.temperature),
            columns=self.branches,
            index=frame.index,
        )


def fit_rgdta(
    target: str,
    library: BranchLibrary,
    outer_train: pd.DataFrame,
    seed: int,
    config: RGDTAConfig,
) -> RGDTASelector:
    inner_train, validation = inner_split(outer_train, seed)
    branches = GI_POOL if target == "GI" else CN_POOL
    predictions = library.fit_predict_many(
        branches, target, inner_train, validation, seed + 77
    )
    y = validation[target].to_numpy(dtype=float)
    validation_mae = {
        branch: float(mean_absolute_error(y, predictions[branch]))
        for branch in branches
    }
    fit_frame, gate_frame = selector_split(validation, seed)
    fit_predictions = subset_predictions(predictions, validation, fit_frame)
    gate_predictions = subset_predictions(predictions, validation, gate_frame)
    prediction_frame = prediction_features(branches, fit_predictions)
    context = rgdta_context_features(fit_frame, library.columns, prediction_frame)
    risk_models: dict[str, HistGradientBoostingRegressor | None] = {}
    constant_risks: dict[str, float] = {}
    feature_columns: list[str] | None = None
    fit_y = fit_frame[target].to_numpy(dtype=float)
    for branch in branches:
        residual = np.abs(fit_predictions[branch] - fit_y)
        features = candidate_features(context, prediction_frame, branch)
        if feature_columns is None:
            feature_columns = list(features.columns)
        features = features.reindex(columns=feature_columns, fill_value=0.0)
        constant_risks[branch] = float(np.nanmean(residual))
        risk_models[branch] = fit_error_model(
            features,
            residual,
            seed + 901 + branch_seed_length(branch),
        )
    beta = config.gi_beta if target == "GI" else config.cn_beta
    gamma = config.gi_gamma if target == "GI" else config.cn_gamma
    temperature = (
        config.gi_temperature if target == "GI" else config.cn_temperature
    )
    provisional = RGDTASelector(
        target=target,
        branches=tuple(branches),
        validation_mae=validation_mae,
        risk_models=risk_models,
        constant_risks=constant_risks,
        feature_columns=feature_columns or [],
        beta=beta,
        gamma=gamma,
        temperature=temperature,
        dynamic_enabled=True,
        n_validation=len(validation),
        gate_dynamic_mae=np.nan,
        gate_fixed_mae=np.nan,
        has_all_risk_models=all(model is not None for model in risk_models.values()),
        enough_validation=len(validation) >= (
            config.gi_min_validation if target == "GI" else config.cn_min_validation
        ),
    )
    dynamic = weighted_prediction(
        provisional.weights(gate_frame, library.columns, gate_predictions),
        gate_predictions,
    )
    fixed_weights = scalar_softmax(branches, validation_mae, temperature)
    fixed = sum(
        fixed_weights[branch] * gate_predictions[branch] for branch in branches
    )
    gate_y = gate_frame[target].to_numpy(dtype=float)
    dynamic_mae = float(mean_absolute_error(gate_y, dynamic))
    fixed_mae = float(mean_absolute_error(gate_y, fixed))
    min_gain = config.gi_min_gain if target == "GI" else config.cn_min_gain
    provisional.gate_dynamic_mae = dynamic_mae
    provisional.gate_fixed_mae = fixed_mae
    provisional.dynamic_enabled = bool(
        provisional.enough_validation
        and provisional.has_all_risk_models
        and dynamic_mae <= fixed_mae - min_gain
    )
    return provisional
