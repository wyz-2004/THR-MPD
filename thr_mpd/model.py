from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import DYNAMIC_VALUE_COLUMNS, STATIC_VALUE_COLUMNS, TrainingConfig, group_ids


CONSERVATIVE = "conservative"
MASK_GATED = "mask_gated"
PHASE_DYNAMIC = "phase_dynamic"
TEMPORAL = "temporal"
PHYSICS = "physics"

ALL_BRANCHES = (CONSERVATIVE, MASK_GATED, PHASE_DYNAMIC, TEMPORAL, PHYSICS)
GI_POOL = (PHASE_DYNAMIC, TEMPORAL, PHYSICS)
GI_CONTEXT_POOL = (PHYSICS, TEMPORAL, PHASE_DYNAMIC)
CN_POOL = (MASK_GATED, PHASE_DYNAMIC, PHYSICS)


@dataclass(frozen=True)
class TableConfig:
    use_rho: bool
    use_target_specific_rho: bool
    monotonic_rho: bool
    use_mask: bool
    use_gated: bool
    use_mtl_constraint: bool
    cn_base_uses_rho: bool = True


TABLE_CONFIGS = {
    CONSERVATIVE: TableConfig(False, False, False, True, False, False),
    MASK_GATED: TableConfig(False, False, False, True, True, False),
    PHASE_DYNAMIC: TableConfig(True, True, True, True, True, True, False),
}


def make_hgb(seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        l2_regularization=0.01,
        min_samples_leaf=15,
        random_state=seed,
    )


def stage_target(frame: pd.DataFrame, target: str) -> pd.Series:
    if target == "GI":
        return ((frame["GI"].astype(float) - 20.0) / 80.0).clip(0.0, 1.0)
    return ((35.0 - frame["C_N"].astype(float)) / 25.0).clip(0.0, 1.0)


def shared_stage_target(frame: pd.DataFrame) -> pd.Series:
    return pd.concat(
        [stage_target(frame, "GI"), stage_target(frame, "C_N")],
        axis=1,
    ).mean(axis=1, skipna=True)


def rho_inputs(frame: pd.DataFrame, columns: dict[str, list[str]]) -> pd.DataFrame:
    out = frame[columns["static_cols"]].astype(float).copy()
    day = frame["Compost_time_day"].astype(float).fillna(0.0).clip(lower=0.0)
    log_day = np.log1p(day)
    out["log_time"] = log_day
    out["time"] = day
    for column in columns["static_cols"]:
        if column.startswith(("Feedstock_type__", "Waste_type__")):
            out[f"{column}__log_time"] = out[column] * log_day
        elif column in {
            "Initial_C_N",
            "Initial_pH",
            "Initial_moisture_pct",
            "Amendment_rate_pct",
        }:
            out[f"{column}__log_time"] = out[column] * log_day
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


class RhoRegressor:
    def __init__(self, seed: int, monotonic: bool) -> None:
        self.seed = seed
        self.monotonic = monotonic
        self.model: HistGradientBoostingRegressor | None = None
        self.fallback = 0.5

    def fit(
        self,
        frame: pd.DataFrame,
        target: pd.Series,
        columns: dict[str, list[str]],
    ) -> "RhoRegressor":
        valid = target.notna()
        self.fallback = float(target.loc[valid].mean()) if valid.any() else 0.5
        if valid.sum() < 30:
            return self
        features = rho_inputs(frame.loc[valid], columns)
        params: dict[str, object] = {}
        if self.monotonic:
            params["monotonic_cst"] = [
                1 if c in {"log_time", "time"} else 0 for c in features.columns
            ]
        self.model = HistGradientBoostingRegressor(
            max_iter=220,
            learning_rate=0.04,
            l2_regularization=0.04,
            min_samples_leaf=18,
            random_state=self.seed,
            **params,
        )
        self.model.fit(features, target.loc[valid].to_numpy())
        return self

    def predict(self, frame: pd.DataFrame, columns: dict[str, list[str]]) -> pd.Series:
        if self.model is None:
            return pd.Series(np.full(len(frame), self.fallback), index=frame.index)
        values = self.model.predict(rho_inputs(frame, columns))
        return pd.Series(np.clip(values, 0.0, 1.0), index=frame.index)


def project_monotonic(frame: pd.DataFrame, rho: pd.Series) -> pd.Series:
    output = rho.copy()
    tmp = pd.DataFrame(
        {
            "group": frame["StaticConfig_ID"],
            "time": frame["Compost_time_day"].astype(float).fillna(0.0),
            "rho": rho,
        },
        index=frame.index,
    )
    for _, part in tmp.groupby("group", sort=False):
        ordered = part.sort_values("time")
        output.loc[ordered.index] = np.maximum.accumulate(ordered["rho"].to_numpy())
    return output.clip(0.0, 1.0)


class MaturityPhase:
    def __init__(self, seed: int, target_specific: bool = True, monotonic: bool = True) -> None:
        self.target_specific = target_specific
        self.monotonic = monotonic
        self.shared = RhoRegressor(seed, monotonic)
        self.gi = RhoRegressor(seed + 17, monotonic)
        self.cn = RhoRegressor(seed + 31, monotonic)

    def fit(self, train_pool: pd.DataFrame, columns: dict[str, list[str]]) -> "MaturityPhase":
        self.shared.fit(train_pool, shared_stage_target(train_pool), columns)
        gi = train_pool[train_pool["GI"].notna()]
        cn = train_pool[train_pool["C_N"].notna()]
        self.gi.fit(gi, stage_target(gi, "GI"), columns)
        self.cn.fit(cn, stage_target(cn, "C_N"), columns)
        return self

    def components(self, frame: pd.DataFrame, columns: dict[str, list[str]]) -> pd.DataFrame:
        shared = self.shared.predict(frame, columns)
        gi_branch = self.gi.predict(frame, columns) if self.target_specific else shared
        cn_branch = self.cn.predict(frame, columns) if self.target_specific else shared
        gi = 0.55 * shared + 0.45 * gi_branch
        cn = 0.55 * shared + 0.45 * cn_branch
        if self.monotonic:
            shared = project_monotonic(frame, shared)
            gi = project_monotonic(frame, gi)
            cn = project_monotonic(frame, cn)
        return pd.DataFrame(
            {
                "rho_shared": shared,
                "rho_GI": gi,
                "rho_C_N": cn,
                "rho_gap_GI_minus_CN": gi - cn,
            },
            index=frame.index,
        ).clip(0.0, 1.0)


def phase_features(
    frame: pd.DataFrame,
    columns: dict[str, list[str]],
    phase: MaturityPhase,
    target: str,
) -> pd.DataFrame:
    components = phase.components(frame, columns)
    other = "C_N" if target == "GI" else "GI"
    rho = components[f"rho_{target}"]
    return pd.DataFrame(
        {
            "rho_shared": components["rho_shared"],
            "rho_target": rho,
            "rho_other": components[f"rho_{other}"],
            "rho_gap": rho - components[f"rho_{other}"],
            "rho_target_sq": rho * rho,
            "rho_early": (rho <= 0.33).astype(float),
            "rho_mid": ((rho > 0.33) & (rho <= 0.66)).astype(float),
            "rho_late": (rho > 0.66).astype(float),
        },
        index=frame.index,
    )


def table_features(
    frame: pd.DataFrame,
    columns: dict[str, list[str]],
    config: TableConfig,
    target: str,
    phase: MaturityPhase | None,
) -> pd.DataFrame:
    if config == TABLE_CONFIGS[CONSERVATIVE]:
        return frame[columns["values_plus_mask"]].astype(float).fillna(0.0)
    parts = [frame[columns["values_only"]].astype(float).copy()]
    rho_frame: pd.DataFrame | None = None
    use_rho = config.use_rho and not (target == "C_N" and not config.cn_base_uses_rho)
    if use_rho:
        if phase is None:
            raise ValueError("Maturity phase model is required.")
        rho_frame = phase_features(frame, columns, phase, target)
        parts.append(rho_frame)
    if config.use_mask:
        parts.append(frame[columns["miss_cols"]].astype(float).copy())
        parts.append(
            pd.DataFrame(
                {
                    "mask_density": frame[columns["miss_cols"]]
                    .astype(float)
                    .mean(axis=1)
                    .fillna(0.0)
                },
                index=frame.index,
            )
        )
    if config.use_gated:
        miss_by_value = {c.removeprefix("miss_"): c for c in columns["miss_cols"]}
        gated = pd.DataFrame(index=frame.index)
        rho = (
            rho_frame["rho_target"]
            if rho_frame is not None
            else pd.Series(1.0, index=frame.index)
        )
        for value_col in columns["maskable_value_cols"]:
            miss_col = miss_by_value[value_col]
            observed = 1.0 - frame[miss_col].astype(float).fillna(1.0)
            value = frame[value_col].astype(float).fillna(0.0)
            gated[f"{value_col}__observed"] = value * observed
            gated[f"{value_col}__rho_obs"] = observed * rho
            gated[f"{value_col}__rho_value"] = value * observed * rho
        parts.append(gated)
    return pd.concat(parts, axis=1).replace([np.inf, -np.inf], np.nan).fillna(0.0)


class TableTargetModel:
    def __init__(
        self,
        target: str,
        config: TableConfig,
        seed: int,
        phase: MaturityPhase | None,
    ) -> None:
        self.target = target
        self.config = config
        self.phase = phase
        self.model = make_hgb(seed)

    def fit(self, frame: pd.DataFrame, columns: dict[str, list[str]]) -> "TableTargetModel":
        self.model.fit(
            table_features(frame, columns, self.config, self.target, self.phase),
            frame[self.target].to_numpy(),
        )
        return self

    def predict(self, frame: pd.DataFrame, columns: dict[str, list[str]]) -> np.ndarray:
        return self.model.predict(
            table_features(frame, columns, self.config, self.target, self.phase)
        )


class JointBoundaryHead:
    def __init__(self) -> None:
        self.theta: np.ndarray | None = None
        self.feature_count = 0

    @staticmethod
    def features(
        frame: pd.DataFrame,
        columns: dict[str, list[str]],
        phase: MaturityPhase | None,
        gi_base: np.ndarray,
        cn_base: np.ndarray,
    ) -> np.ndarray:
        if phase is None:
            shared = gi_rho = cn_rho = np.full(len(frame), 0.5)
        else:
            components = phase.components(frame, columns)
            shared = components["rho_shared"].to_numpy()
            gi_rho = components["rho_GI"].to_numpy()
            cn_rho = components["rho_C_N"].to_numpy()
        mask_density = (
            frame[columns["miss_cols"]].astype(float).mean(axis=1).fillna(0.0).to_numpy()
        )
        day = frame["Compost_time_day"].astype(float).fillna(0.0).clip(lower=0.0)
        day_norm = np.log1p(day) / max(float(np.log1p(day).max()), 1.0)
        boundary = np.clip((gi_base - 80.0) / 20.0 + (20.0 - cn_base) / 10.0, -6, 6)
        return np.column_stack(
            [np.ones(len(frame)), shared, gi_rho, cn_rho, gi_rho - cn_rho,
             mask_density, day_norm, boundary]
        )

    def fit(
        self,
        frame: pd.DataFrame,
        columns: dict[str, list[str]],
        phase: MaturityPhase | None,
        gi_base: np.ndarray,
        cn_base: np.ndarray,
    ) -> "JointBoundaryHead":
        if len(frame) < 35:
            return self
        features = self.features(frame, columns, phase, gi_base, cn_base)
        self.feature_count = features.shape[1]
        gi_true = frame["GI"].to_numpy(dtype=float)
        cn_true = frame["C_N"].to_numpy(dtype=float)
        mature = ((gi_true >= 80.0) & (cn_true <= 20.0)).astype(float)

        def unpack(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            weights = theta.reshape(self.feature_count, 2)
            return gi_base + features @ weights[:, 0], cn_base + features @ weights[:, 1]

        def objective(theta: np.ndarray) -> float:
            gi_pred, cn_pred = unpack(theta)
            gi_loss = np.mean(((gi_pred - gi_true) / 25.0) ** 2)
            cn_loss = np.mean(((cn_pred - cn_true) / 8.0) ** 2)
            logits = (gi_pred - 80.0) / 15.0 + (20.0 - cn_pred) / 5.0
            probability = np.clip(expit(logits), 1e-6, 1 - 1e-6)
            bce = -np.mean(
                mature * np.log(probability) + (1 - mature) * np.log(1 - probability)
            )
            hinge = np.mean(
                mature
                * (
                    (np.maximum(80.0 - gi_pred, 0.0) / 25.0) ** 2
                    + (np.maximum(cn_pred - 20.0, 0.0) / 8.0) ** 2
                )
            )
            return gi_loss + cn_loss + 0.10 * bce + 0.12 * hinge + 0.010 * np.sum(theta**2)

        result = minimize(
            objective,
            np.zeros(self.feature_count * 2),
            method="L-BFGS-B",
            options={"maxiter": 350},
        )
        self.theta = (
            result.x.astype(float)
            if result.success
            else np.zeros(self.feature_count * 2, dtype=float)
        )
        return self

    def predict(
        self,
        frame: pd.DataFrame,
        columns: dict[str, list[str]],
        phase: MaturityPhase | None,
        gi_base: np.ndarray,
        cn_base: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.theta is None:
            return gi_base, cn_base
        features = self.features(frame, columns, phase, gi_base, cn_base)
        weights = self.theta.reshape(self.feature_count, 2)
        return gi_base + features @ weights[:, 0], cn_base + features @ weights[:, 1]


@dataclass
class TableBundle:
    config: TableConfig
    gi: TableTargetModel
    cn: TableTargetModel
    phase: MaturityPhase | None
    joint: JointBoundaryHead | None

    def predict(
        self,
        target: str,
        frame: pd.DataFrame,
        columns: dict[str, list[str]],
    ) -> np.ndarray:
        gi_base = self.gi.predict(frame, columns)
        cn_base = self.cn.predict(frame, columns)
        if self.joint is not None:
            gi_base, cn_base = self.joint.predict(
                frame, columns, self.phase, gi_base, cn_base
            )
        return gi_base if target == "GI" else cn_base


def fit_table_bundle(
    branch: str,
    full_frame: pd.DataFrame,
    train_group_ids: set,
    columns: dict[str, list[str]],
    seed: int,
) -> TableBundle:
    config = TABLE_CONFIGS[branch]
    train_pool = full_frame[full_frame["StaticConfig_ID"].isin(train_group_ids)].copy()
    phase = None
    if config.use_rho:
        phase = MaturityPhase(
            seed,
            target_specific=config.use_target_specific_rho,
            monotonic=config.monotonic_rho,
        ).fit(train_pool, columns)
    gi_train = train_pool[train_pool["GI"].notna()]
    cn_train = train_pool[train_pool["C_N"].notna()]
    gi = TableTargetModel("GI", config, seed, phase).fit(gi_train, columns)
    cn = TableTargetModel("C_N", config, seed, phase).fit(cn_train, columns)
    joint = None
    if config.use_mtl_constraint:
        dual = train_pool[train_pool["GI"].notna() & train_pool["C_N"].notna()]
        if len(dual) >= 35:
            joint = JointBoundaryHead().fit(
                dual,
                columns,
                phase,
                gi.predict(dual, columns),
                cn.predict(dual, columns),
            )
    return TableBundle(config, gi, cn, phase, joint)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_target(values: np.ndarray, mean: float, std: float) -> np.ndarray:
    return (np.asarray(values, dtype=np.float32) - mean) / std


def denormalize_target(values: np.ndarray, mean: float, std: float) -> np.ndarray:
    return np.asarray(values, dtype=float) * std + mean


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_sequences(
    frame: pd.DataFrame,
    source_frame: pd.DataFrame,
    feature_cols: list[str],
    scaler: StandardScaler,
    length: int,
) -> np.ndarray:
    feature_cols = list(dict.fromkeys(feature_cols))
    metadata = source_frame[["StaticConfig_ID", "Compost_time_day"]].copy()
    values = source_frame[feature_cols].astype(float).replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0.0)
    scaled = pd.DataFrame(
        scaler.transform(values),
        index=metadata.index,
        columns=feature_cols,
    )
    scaled["StaticConfig_ID"] = metadata["StaticConfig_ID"].to_numpy()
    scaled["Compost_time_day"] = metadata["Compost_time_day"].fillna(0.0).to_numpy()
    output = np.zeros((len(frame), length, len(feature_cols)), dtype=np.float32)
    for position, (index, row) in enumerate(frame.iterrows()):
        current_day = (
            float(row["Compost_time_day"])
            if pd.notna(row["Compost_time_day"])
            else 0.0
        )
        history = scaled[
            scaled["StaticConfig_ID"].eq(row["StaticConfig_ID"])
            & scaled["Compost_time_day"].le(current_day)
        ].sort_values("Compost_time_day")
        if history.empty and index in scaled.index:
            history = scaled.loc[[index]]
        sequence = history[feature_cols].tail(length).to_numpy(dtype=np.float32)
        if len(sequence):
            output[position, -len(sequence):] = sequence
    return output


class LSTMRegressor(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_dim, 64, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(64),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(32, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(inputs)
        return self.head(output[:, -1]).squeeze(-1)


@dataclass
class TemporalModel:
    target: str
    feature_cols: list[str]
    scaler: StandardScaler
    model: LSTMRegressor
    y_mean: float
    y_std: float
    training: TrainingConfig

    @classmethod
    def fit(
        cls,
        target: str,
        train_pool: pd.DataFrame,
        train_frame: pd.DataFrame,
        columns: dict[str, list[str]],
        seed: int,
        training: TrainingConfig,
    ) -> "TemporalModel":
        set_seed(seed)
        feature_cols = columns["values_plus_mask"]
        scaler = StandardScaler().fit(
            train_pool[feature_cols].astype(float).replace(
                [np.inf, -np.inf], np.nan
            ).fillna(0.0)
        )
        train = train_frame[train_frame[target].notna()]
        y = train[target].to_numpy(dtype=float)
        mean = float(np.mean(y))
        std = max(float(np.std(y)), 1e-6)
        sequences = build_sequences(
            train, train_pool, feature_cols, scaler, training.sequence_length
        )
        loader = DataLoader(
            TensorDataset(
                torch.tensor(sequences, dtype=torch.float32),
                torch.tensor(
                    normalize_target(y, mean, std),
                    dtype=torch.float32,
                ),
            ),
            batch_size=training.batch_size,
            shuffle=True,
        )
        model = LSTMRegressor(len(feature_cols)).to(device())
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0025, weight_decay=0.002)
        loss_fn = nn.SmoothL1Loss()
        best_state = None
        best_loss = float("inf")
        stale = 0
        for _ in range(training.epochs):
            model.train()
            total = count = 0
            for x_batch, y_batch in loader:
                x_batch, y_batch = x_batch.to(device()), y_batch.to(device())
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(x_batch), y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                total += float(loss.detach().cpu()) * len(x_batch)
                count += len(x_batch)
            epoch_loss = total / max(count, 1)
            if epoch_loss < best_loss - 1e-4:
                best_loss = epoch_loss
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                stale = 0
            else:
                stale += 1
            if stale >= 18:
                break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        return cls(target, feature_cols, scaler, model, mean, std, training)

    def predict(self, frame: pd.DataFrame, source_frame: pd.DataFrame) -> np.ndarray:
        sequences = build_sequences(
            frame,
            source_frame,
            self.feature_cols,
            self.scaler,
            self.training.sequence_length,
        )
        batches = []
        self.model.eval()
        with torch.no_grad():
            step = self.training.batch_size * 4
            for start in range(0, len(sequences), step):
                inputs = torch.tensor(
                    sequences[start:start + step], dtype=torch.float32, device=device()
                )
                batches.append(self.model(inputs).cpu().numpy())
        return denormalize_target(
            np.concatenate(batches),
            self.y_mean,
            self.y_std,
        )


class PhysicsRegressor(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 96),
            nn.Tanh(),
            nn.LayerNorm(96),
            nn.Linear(96, 48),
            nn.Tanh(),
            nn.Linear(48, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs).squeeze(-1)


def adjacent_pairs(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    ordered = frame.reset_index(drop=True).sort_values(
        ["StaticConfig_ID", "Compost_time_day"]
    )
    positions = ordered.index.to_numpy()
    groups = ordered["StaticConfig_ID"].to_numpy()
    same = groups[1:] == groups[:-1]
    return positions[:-1][same].astype(np.int64), positions[1:][same].astype(np.int64)


@dataclass
class PhysicsModel:
    target: str
    scaler: StandardScaler
    model: PhysicsRegressor
    y_mean: float
    y_std: float
    phase: MaturityPhase
    training: TrainingConfig

    @classmethod
    def fit(
        cls,
        target: str,
        train_pool: pd.DataFrame,
        train_frame: pd.DataFrame,
        columns: dict[str, list[str]],
        seed: int,
        training: TrainingConfig,
    ) -> "PhysicsModel":
        set_seed(seed + 101)
        phase = MaturityPhase(seed, True, True).fit(train_pool, columns)
        config = TABLE_CONFIGS[PHASE_DYNAMIC]
        pool_features = table_features(train_pool, columns, config, target, phase)
        scaler = StandardScaler().fit(pool_features)
        train = train_frame[train_frame[target].notna()]
        x_label = scaler.transform(
            table_features(train, columns, config, target, phase)
        ).astype(np.float32)
        x_pool = scaler.transform(pool_features).astype(np.float32)
        y = train[target].to_numpy(dtype=float)
        mean = float(np.mean(y))
        std = max(float(np.std(y)), 1e-6)
        previous, following = adjacent_pairs(train_pool)
        x_label_t = torch.tensor(x_label, dtype=torch.float32, device=device())
        y_t = torch.tensor(
            normalize_target(y, mean, std),
            dtype=torch.float32,
            device=device(),
        )
        x_pool_t = torch.tensor(x_pool, dtype=torch.float32, device=device())
        previous_t = torch.tensor(previous, dtype=torch.long, device=device())
        following_t = torch.tensor(following, dtype=torch.long, device=device())
        model = PhysicsRegressor(x_label.shape[1]).to(device())
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.003)
        loss_fn = nn.SmoothL1Loss()
        direction = 1.0 if target == "GI" else -1.0
        physics_weight = 0.10 if target == "GI" else 0.06
        best_state = None
        best_loss = float("inf")
        stale = 0
        for _ in range(training.epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            data_loss = loss_fn(model(x_label_t), y_t)
            pool_pred = model(x_pool_t)
            if len(previous):
                differences = pool_pred[following_t] - pool_pred[previous_t]
                physics_loss = torch.mean(torch.relu(-direction * differences) ** 2)
            else:
                physics_loss = torch.tensor(0.0, device=device())
            loss = data_loss + physics_weight * physics_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            value = float(loss.detach().cpu())
            if value < best_loss - 1e-4:
                best_loss = value
                best_state = {
                    key: weight.detach().cpu().clone()
                    for key, weight in model.state_dict().items()
                }
                stale = 0
            else:
                stale += 1
            if stale >= 24:
                break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        return cls(target, scaler, model, mean, std, phase, training)

    def predict(self, frame: pd.DataFrame, columns: dict[str, list[str]]) -> np.ndarray:
        features = table_features(
            frame, columns, TABLE_CONFIGS[PHASE_DYNAMIC], self.target, self.phase
        )
        scaled = self.scaler.transform(features).astype(np.float32)
        batches = []
        self.model.eval()
        with torch.no_grad():
            step = self.training.batch_size * 8
            for start in range(0, len(scaled), step):
                inputs = torch.tensor(
                    scaled[start:start + step], dtype=torch.float32, device=device()
                )
                batches.append(self.model(inputs).cpu().numpy())
        return denormalize_target(
            np.concatenate(batches),
            self.y_mean,
            self.y_std,
        )


@dataclass
class BranchBundle:
    name: str
    model: object


class BranchLibrary:
    def __init__(
        self,
        full_frame: pd.DataFrame,
        columns: dict[str, list[str]],
        training: TrainingConfig,
        covariate_frame: pd.DataFrame | None = None,
        use_complete_pool: bool = False,
    ) -> None:
        self.full_frame = full_frame
        self.covariate_frame = (
            covariate_frame if covariate_frame is not None else full_frame
        )
        self.columns = columns
        self.training = training
        self.use_complete_pool = use_complete_pool
        self._cache: dict[tuple[object, ...], BranchBundle] = {}

    def fit(
        self,
        name: str,
        target: str,
        train_frame: pd.DataFrame,
        seed: int,
    ) -> BranchBundle:
        groups = group_ids(train_frame)
        group_key = tuple(sorted(str(value) for value in groups))
        cache_key = (name, target, seed, group_key)
        if cache_key in self._cache:
            return self._cache[cache_key]
        train_pool = (
            self.full_frame.copy()
            if self.use_complete_pool and name in {TEMPORAL, PHYSICS}
            else self.full_frame[
                self.full_frame["StaticConfig_ID"].isin(groups)
            ].copy()
        )
        if name in TABLE_CONFIGS:
            model = fit_table_bundle(
                name, self.full_frame, groups, self.columns, seed
            )
        elif name == TEMPORAL:
            model = TemporalModel.fit(
                target, train_pool, train_frame, self.columns, seed, self.training
            )
        elif name == PHYSICS:
            model = PhysicsModel.fit(
                target, train_pool, train_frame, self.columns, seed, self.training
            )
        else:
            raise ValueError(f"Unknown branch: {name}")
        bundle = BranchBundle(name, model)
        self._cache[cache_key] = bundle
        return bundle

    def predict(
        self,
        bundle: BranchBundle,
        target: str,
        frame: pd.DataFrame,
    ) -> np.ndarray:
        if bundle.name in TABLE_CONFIGS:
            return bundle.model.predict(target, frame, self.columns)
        if bundle.name == TEMPORAL:
            return bundle.model.predict(frame, self.covariate_frame)
        if bundle.name == PHYSICS:
            return bundle.model.predict(frame, self.columns)
        raise ValueError(f"Unknown branch: {bundle.name}")

    def fit_predict_many(
        self,
        branches: tuple[str, ...] | list[str],
        target: str,
        train_frame: pd.DataFrame,
        predict_frame: pd.DataFrame,
        seed: int,
    ) -> dict[str, np.ndarray]:
        output: dict[str, np.ndarray] = {}
        for branch in branches:
            bundle = self.fit(branch, target, train_frame, seed)
            output[branch] = self.predict(bundle, target, predict_frame)
        return output
