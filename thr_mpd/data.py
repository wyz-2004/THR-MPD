from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


TARGETS = ("GI", "C_N")
TARGET_COLUMNS = ("GI", "C_N", "GI_train_flag", "CN_train_flag")
METADATA_COLUMNS = (
    "StaticConfig_ID",
    "MaskPattern_ID",
    "Approx_Treatment_ID",
    "Approx_SourceDomain",
    "SourceConfidence",
)
STATIC_VALUE_COLUMNS = (
    "Pyrolysis_temperature_C",
    "Raw_C_N",
    "Surface_area_m2_g",
    "Pore_volume_cm3_g",
    "Amendment_rate_pct",
    "Initial_pH",
    "Initial_C_N",
    "Initial_moisture_pct",
)
DYNAMIC_VALUE_COLUMNS = (
    "Compost_time_day",
    "Temperature_C",
    "Moisture_pct",
    "pH",
    "EC",
    "OM",
    "NH4_N_g_kg",
    "NO3_N_g_kg",
    "TN",
    "TOC",
    "CO2_g_kg",
    "CH4_g_kg",
    "N2O_g_kg",
    "NH3_g_kg",
)


@dataclass(frozen=True)
class TrainingConfig:
    sequence_length: int = 8
    epochs: int = 140
    batch_size: int = 96
    require_cuda: bool = True


@dataclass(frozen=True)
class RGDTAConfig:
    gi_beta: float = 0.28
    cn_beta: float = 0.42
    gi_gamma: float = 0.04
    cn_gamma: float = 0.08
    gi_temperature: float = 1.20
    cn_temperature: float = 0.45
    gi_min_gain: float = 1.25
    cn_min_gain: float = 0.02
    gi_min_validation: int = 300
    cn_min_validation: int = 500


@dataclass(frozen=True)
class RoutingConfig:
    robust_margin_gi: float = 0.10
    robust_margin_cn: float = 0.10
    high_risk_min_validation: int = 600
    high_risk_gate_delta: float = -0.20
    strong_gain_delta: float = -0.50
    low_validation_threshold: int = 300
    physics_advantage_margin: float = 0.65
    physics_min_validation: int = 500
    physics_max_validation_mae: float = 3.00
    risk_consensus_bad_delta_gi: float = 0.0
    risk_consensus_bad_delta_cn: float = 0.30
    risk_consensus_max_shrink: float = 0.75
    cn_ood_straw_gate_delta: float = 0.25


@dataclass(frozen=True)
class ExperimentConfig:
    seeds: tuple[int, ...] = tuple(range(2026, 2036))
    test_size: float = 0.20
    run_ood: bool = True
    extended_ood: bool = False
    ood_seed: int = 2026
    min_ood_train: int = 180
    min_ood_test: int = 45
    training: TrainingConfig = field(default_factory=TrainingConfig)
    rg_dta: RGDTAConfig = field(default_factory=RGDTAConfig)
    routing: RoutingConfig = field(default_factory=RoutingConfig)


def load_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("rb") as handle:
        raw = tomllib.load(handle)
    experiment = raw.get("experiment", {})
    return ExperimentConfig(
        seeds=tuple(int(v) for v in experiment.get("seeds", range(2026, 2036))),
        test_size=float(experiment.get("test_size", 0.20)),
        run_ood=bool(experiment.get("run_ood", True)),
        extended_ood=bool(experiment.get("extended_ood", False)),
        ood_seed=int(experiment.get("ood_seed", 2026)),
        min_ood_train=int(experiment.get("min_ood_train", 180)),
        min_ood_test=int(experiment.get("min_ood_test", 45)),
        training=TrainingConfig(**raw.get("training", {})),
        rg_dta=RGDTAConfig(**raw.get("rg_dta", {})),
        routing=RoutingConfig(**raw.get("routing", {})),
    )


@dataclass(frozen=True)
class HoldoutSpec:
    family: str
    name: str
    label: str
    mask: pd.Series


def load_dataset(path: str | Path) -> pd.DataFrame:
    frame = pd.read_excel(Path(path), sheet_name="ML_All_Std")
    required = {"StaticConfig_ID", "GI", "C_N", "Compost_time_day"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return frame


def prepare_columns(frame: pd.DataFrame) -> dict[str, list[str]]:
    excluded = set(TARGET_COLUMNS + METADATA_COLUMNS)
    miss_cols = [c for c in frame.columns if c.startswith("miss_")]
    numeric_cols = [
        c for c in frame.columns
        if c not in excluded and pd.api.types.is_numeric_dtype(frame[c])
    ]
    values_only = [c for c in numeric_cols if c not in miss_cols]
    one_hot_static = [
        c for c in values_only
        if c.startswith("Feedstock_type__") or c.startswith("Waste_type__")
    ]
    static_cols = [c for c in STATIC_VALUE_COLUMNS if c in values_only] + one_hot_static
    miss_by_value = {c.removeprefix("miss_"): c for c in miss_cols}
    maskable = [
        c for c in DYNAMIC_VALUE_COLUMNS + STATIC_VALUE_COLUMNS
        if c in values_only and c in miss_by_value
    ]
    return {
        "miss_cols": miss_cols,
        "values_only": values_only,
        "values_plus_mask": values_only + miss_cols,
        "static_cols": static_cols,
        "maskable_value_cols": maskable,
    }


def grouped_split(
    frame: pd.DataFrame,
    seed: int,
    test_size: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    indices = frame.index.to_numpy()
    groups = frame["StaticConfig_ID"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_pos, test_pos = next(splitter.split(frame, groups=groups))
    return frame.loc[indices[train_pos]].copy(), frame.loc[indices[test_pos]].copy()


def inner_split(frame: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if frame["StaticConfig_ID"].nunique() < 8 or len(frame) < 50:
        return frame.copy(), frame.copy()
    return grouped_split(frame, seed + 5101)


def selector_split(frame: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if frame["StaticConfig_ID"].nunique() < 8 or len(frame) < 120:
        shuffled = frame.sample(frac=1.0, random_state=seed)
        midpoint = max(1, len(shuffled) // 2)
        return shuffled.iloc[:midpoint].copy(), shuffled.iloc[midpoint:].copy()
    fit_frame, gate_frame = grouped_split(frame, seed + 9101)
    if len(fit_frame) < 40 or len(gate_frame) < 30:
        shuffled = frame.sample(frac=1.0, random_state=seed)
        midpoint = max(1, len(shuffled) // 2)
        return shuffled.iloc[:midpoint].copy(), shuffled.iloc[midpoint:].copy()
    return fit_frame, gate_frame


def group_ids(frame: pd.DataFrame) -> set:
    return set(frame["StaticConfig_ID"].dropna().unique())


def _append_spec(
    specs: list[HoldoutSpec],
    seen: set[tuple[str, str]],
    family: str,
    name: str,
    label: str,
    mask: pd.Series,
) -> None:
    key = (family, name)
    if key not in seen:
        specs.append(HoldoutSpec(family, name, label, mask))
        seen.add(key)


def holdout_specs(frame: pd.DataFrame, extended: bool = False) -> list[HoldoutSpec]:
    specs: list[HoldoutSpec] = []
    seen: set[tuple[str, str]] = set()
    for domain in ("BT_Biochar_Framework", "WM_Material_Stages"):
        _append_spec(
            specs,
            seen,
            "Approx_SourceDomain",
            domain,
            f"leave source-domain: {domain}",
            frame["Approx_SourceDomain"].astype(str).eq(domain),
        )
    for name in ("livestock_manure", "kitchen_waste"):
        column = f"Waste_type__{name}"
        if column in frame:
            _append_spec(
                specs,
                seen,
                "Waste_type",
                name,
                f"leave waste type: {name}",
                frame[column].fillna(0).astype(float).gt(0.5),
            )
    for name in ("straw_biochar", "bamboo_biochar"):
        column = f"Feedstock_type__{name}"
        if column in frame:
            _append_spec(
                specs,
                seen,
                "Feedstock_type",
                name,
                f"leave feedstock type: {name}",
                frame[column].fillna(0).astype(float).gt(0.5),
            )
    if not extended:
        return specs

    min_rows = 45
    for domain, count in frame["Approx_SourceDomain"].astype(str).value_counts().items():
        if count >= min_rows:
            _append_spec(
                specs,
                seen,
                "Approx_SourceDomain",
                str(domain),
                f"leave source-domain: {domain}",
                frame["Approx_SourceDomain"].astype(str).eq(str(domain)),
            )
    for prefix, family in (
        ("Waste_type__", "Waste_type"),
        ("Feedstock_type__", "Feedstock_type"),
    ):
        columns = [
            column for column in frame.columns
            if column.startswith(prefix)
        ]
        scored = []
        for column in columns:
            mask = frame[column].fillna(0).astype(float).gt(0.5)
            scored.append((int(mask.sum()), column, mask))
        for _, column, mask in sorted(scored, reverse=True)[:8]:
            if int(mask.sum()) >= min_rows:
                name = column.removeprefix(prefix)
                _append_spec(
                    specs,
                    seen,
                    family,
                    name,
                    f"leave {family.lower().replace('_', ' ')}: {name}",
                    mask,
                )
    for pattern, count in frame["MaskPattern_ID"].astype(str).value_counts().head(8).items():
        if count >= min_rows:
            _append_spec(
                specs,
                seen,
                "MaskPattern_ID",
                str(pattern),
                f"leave mask pattern: {pattern}",
                frame["MaskPattern_ID"].astype(str).eq(str(pattern)),
            )
    for treatment, count in frame["Approx_Treatment_ID"].astype(str).value_counts().head(10).items():
        if count >= min_rows:
            _append_spec(
                specs,
                seen,
                "Approx_Treatment_ID",
                str(treatment),
                f"leave treatment: {treatment}",
                frame["Approx_Treatment_ID"].astype(str).eq(str(treatment)),
            )
    time = frame["Compost_time_day"].astype(float)
    quantiles = time.quantile([0.25, 0.50, 0.75]).to_numpy(dtype=float)
    intervals = [
        ("time_q1", time.le(quantiles[0])),
        ("time_q2", time.gt(quantiles[0]) & time.le(quantiles[1])),
        ("time_q3", time.gt(quantiles[1]) & time.le(quantiles[2])),
        ("time_q4", time.gt(quantiles[2])),
    ]
    for name, mask in intervals:
        if int(mask.sum()) >= min_rows:
            _append_spec(
                specs,
                seen,
                "Temporal_quantile",
                name,
                f"leave standardized time quartile: {name}",
                mask,
            )
    return specs
