"""Independent, label-free support checks; never replace numerical predictions."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


CONTEXT = (
    "SourceConfidence", "Amendment_rate_pct", "Pyrolysis_temperature_C",
    "Initial_C_N", "Initial_pH", "Initial_moisture_pct",
)


@dataclass(frozen=True)
class SupportReference:
    mask_columns: tuple[str, ...]
    context_columns: tuple[str, ...]
    mask_mean: pd.Series
    context_mean: pd.Series
    context_std: pd.Series
    eps_m: float
    eps_x: float
    n_validation: int
    percentile: float

    @classmethod
    def fit(cls, validation, columns, percentile=0.95):
        if validation.empty or not 0 < percentile < 1:
            raise ValueError("Nonempty validation and a percentile in (0, 1) required")
        masks = tuple(columns["miss_cols"])
        context = tuple(c for c in CONTEXT if c in validation) + tuple(
            c for c in columns["static_cols"]
            if c.startswith(("Feedstock_type__", "Waste_type__"))
        )
        if not masks or not context:
            raise ValueError("Both missingness and context features are required")
        vm = validation[list(masks)].astype(float).fillna(1)
        vx = validation[list(context)].astype(float).replace([np.inf, -np.inf], np.nan).fillna(0)
        std = vx.std().replace(0, 1).fillna(1)
        dm = (vm - vm.mean()).abs().mean(axis=1)
        dx = ((vx - vx.mean()).abs() / std).mean(axis=1)
        return cls(masks, context, vm.mean(), vx.mean(), std,
                   float(np.quantile(dm, percentile)),
                   float(np.quantile(dx, percentile)), len(validation), percentile)

    def distances(self, query):
        missing_schema = bool((set(self.mask_columns) | set(self.context_columns)) - set(query))
        masks = query.reindex(columns=self.mask_columns).astype(float).fillna(1)
        context = query.reindex(columns=self.context_columns).astype(float)
        context = context.replace([np.inf, -np.inf], np.nan).fillna(0)
        dm = (masks - self.mask_mean).abs().mean(axis=1)
        dx = ((context - self.context_mean).abs() / self.context_std).mean(axis=1)
        return pd.DataFrame({
            "row_index": query.index,
            "mask_distance": dm.to_numpy(), "feature_distance": dx.to_numpy(),
            "mask_accept": (dm <= self.eps_m).to_numpy(),
            "feature_accept": (dx <= self.eps_x).to_numpy(),
            "schema_supported": not missing_schema,
        })

    def screen(self, query, target, risk_models_ready, min_validation=None):
        if target not in ("GI", "C_N"):
            raise ValueError(f"Unknown target: {target}")
        minimum = min_validation if min_validation is not None else {"GI": 300, "C_N": 500}[target]
        result = self.distances(query)
        enough = self.n_validation >= minimum
        accepted = result.mask_accept & result.feature_accept & result.schema_supported
        accepted &= bool(risk_models_ready) and enough
        result["support_accept"] = accepted
        result["measurement_request"] = ~accepted
        result["screening_action"] = np.where(accepted, "accept", "M")
        reasons = []
        for row in result.itertuples(index=False):
            failures = []
            if not enough:
                failures.append("insufficient_validation")
            if not risk_models_ready:
                failures.append("risk_models_unavailable")
            if not row.schema_supported:
                failures.append("missing_input_columns")
            if not row.mask_accept:
                failures.append("mask_shift")
            if not row.feature_accept:
                failures.append("feature_shift")
            reasons.append(";".join(failures) or "supported")
        result["support_reason"] = reasons
        result["eps_m"], result["eps_x"] = self.eps_m, self.eps_x
        result["support_n_validation"] = self.n_validation
        result["support_risk_ready"] = bool(risk_models_ready)
        return result
