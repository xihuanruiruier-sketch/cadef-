from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

DEFAULT_DATA_PATH = r"D:\默认存储（桌面）\心如止水\研究生教育创新基金项目\碳排放实验3.0广东版\广东碳市场_预处理完成.csv"
TARGET_COL = "carbon_price"
FEATURE_COLS = [
    "carbon_price",
    "oil_price",
    "coal_price",
    "gas_price",
    "eua_price",
    "csi300",
    "sp500",
    "usd_cny",
    "aqi",
]


@dataclass
class RunConfig:
    data_path: str = DEFAULT_DATA_PATH
    lookback: int = 60
    horizon: int = 1
    train_window: int = 1000
    val_window: int = 180
    test_window: int = 100
    max_blocks: int = 0
    epochs: int = 80
    batch_size: int = 64
    lr: float = 4e-4
    weight_decay: float = 3e-4
    patience: int = 12
    seed: int = 42
    target_mode: str = "diff"
    device: str = "cuda"
    output_root: str = "paper_results_3"
    save_predictions: str = ""
    ablation: str = "full"
    max_causal_vars: int = 5
    run_tag: str = ""
    # C2ADE3 specific
    use_causal_screen: bool = True
    use_complexity_decomp: bool = True
    use_component_routing: bool = True
    use_evo_fusion: bool = True
    use_residual_correction: bool = True
    complexity_threshold_high: float = 0.30
    complexity_threshold_low: float = 0.12
    se_m: int = 2
    se_r: float = 0.2
    evo_population: int = 36
    evo_iterations: int = 80
    evo_f: float = 0.65
    evo_cr: float = 0.85
    trend_min_weight: float = 0.45
    xgb_estimators: int = 300
    xgb_lr: float = 0.03
    xgb_max_depth: int = 4
    residual_window: int = 3
    ridge_alpha: float = 1.0
    rmse_weight: float = 0.10
    use_mtgcn: bool = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, prev_y: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    prev_y = np.asarray(prev_y, dtype=float).reshape(-1)
    err = y_true - y_pred
    denom = np.clip(np.abs(y_true), 1e-8, None)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    mape = float(np.mean(np.abs(err) / denom) * 100.0)
    rmspe = float(math.sqrt(np.mean((err / denom) ** 2)) * 100.0)
    smape = float(np.mean(2.0 * np.abs(err) / np.clip(np.abs(y_true) + np.abs(y_pred), 1e-8, None)) * 100.0)
    r2 = r2_score(y_true, y_pred)
    da = float(np.mean(np.sign(y_true - prev_y) == np.sign(y_pred - prev_y)) * 100.0)
    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MAPE": mape,
        "RMSPE": rmspe,
        "sMAPE": smape,
        "R2": float(r2),
        "Directional_Accuracy": da,
    }


def print_metrics(prefix: str, metrics: dict[str, float]) -> None:
    print(
        f"{prefix} | MAE={metrics['MAE']:.6f} | RMSE={metrics['RMSE']:.6f} | "
        f"MAPE={metrics['MAPE']:.4f}% | sMAPE={metrics['sMAPE']:.4f}% | "
        f"R2={metrics['R2']:.6f} | DA={metrics['Directional_Accuracy']:.2f}%"
    )


def load_dataframe(data_path: str) -> pd.DataFrame:
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    df = pd.read_csv(path)
    missing = [c for c in ["date", *FEATURE_COLS] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df[["date", *FEATURE_COLS]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").dropna().reset_index(drop=True)
    return df


def make_blocks(num_rows: int, cfg: RunConfig) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    valid_positions = np.arange(cfg.lookback, num_rows - cfg.horizon + 1)
    total = cfg.train_window + cfg.val_window + cfg.test_window
    blocks = []
    start = 0
    while start + total <= len(valid_positions):
        train_pos = valid_positions[start : start + cfg.train_window]
        val_pos = valid_positions[start + cfg.train_window : start + cfg.train_window + cfg.val_window]
        test_pos = valid_positions[start + cfg.train_window + cfg.val_window : start + total]
        blocks.append((train_pos, val_pos, test_pos))
        start += cfg.test_window
        if cfg.max_blocks > 0 and len(blocks) >= cfg.max_blocks:
            break
    if not blocks:
        raise ValueError("No rolling blocks. Reduce lookback/train/val/test windows.")
    return blocks


def build_samples(values: np.ndarray, prices: np.ndarray, dates: np.ndarray, positions: np.ndarray, cfg: RunConfig):
    x = np.stack([values[p - cfg.lookback : p] for p in positions], axis=0).astype(np.float32)
    target_idx = positions + cfg.horizon - 1
    y_price = prices[target_idx].astype(np.float32)
    prev_y = prices[positions - 1].astype(np.float32)
    y = y_price - prev_y if cfg.target_mode == "diff" else y_price
    return x, y.astype(np.float32), y_price, prev_y, dates[target_idx], positions


def scale_samples(x_train, x_val, x_test):
    scaler = StandardScaler()
    scaler.fit(x_train.reshape(-1, x_train.shape[-1]))
    return (
        scaler.transform(x_train.reshape(-1, x_train.shape[-1])).reshape(x_train.shape).astype(np.float32),
        scaler.transform(x_val.reshape(-1, x_val.shape[-1])).reshape(x_val.shape).astype(np.float32),
        scaler.transform(x_test.reshape(-1, x_test.shape[-1])).reshape(x_test.shape).astype(np.float32),
        scaler,
    )


def inverse_label(label: np.ndarray, prev_y: np.ndarray, cfg: RunConfig) -> np.ndarray:
    return prev_y + label if cfg.target_mode == "diff" else label


# =============================================================================
# Sample Entropy (complexity measure)
# =============================================================================
def sample_entropy(signal: np.ndarray, m: int = 2, r: float = 0.2) -> float:
    """Compute sample entropy of a 1D signal."""
    signal = np.asarray(signal, dtype=float).reshape(-1)
    N = len(signal)
    if N < m + 2:
        return 0.0
    std = np.std(signal)
    if std < 1e-12:
        return 0.0
    r = r * std

    # Build templates
    templates_m = np.array([signal[i : i + m] for i in range(N - m)])
    templates_m1 = np.array([signal[i : i + m + 1] for i in range(N - m - 1)])

    def _count_matches(templates):
        count = 0
        n = len(templates)
        for i in range(n - 1):
            dists = np.max(np.abs(templates[i + 1 :] - templates[i]), axis=1)
            count += np.sum(dists <= r)
        return count

    B = _count_matches(templates_m)
    A = _count_matches(templates_m1)

    if B == 0 or A == 0:
        return 0.0
    return -np.log(A / B)


# =============================================================================
# Causal Screening: Granger-inspired + Mutual Information approximation
# =============================================================================
def causal_screen(x_train: np.ndarray, y_train: np.ndarray, cfg: RunConfig) -> list[int]:
    """
    Block-wise causal feature screening.
    Returns indices of selected features sorted by importance.
    """
    if not cfg.use_causal_screen:
        return list(range(len(FEATURE_COLS)))

    scores = []
    for j, name in enumerate(FEATURE_COLS):
        feat = x_train[:, -1, j]  # latest value of feature j
        if np.std(feat) < 1e-8 or np.std(y_train) < 1e-8:
            scores.append((j, 0.0, name))
            continue

        # Pearson correlation (proxy for linear Granger causality)
        try:
            corr, _ = pearsonr(feat, y_train)
            corr = abs(corr) if not np.isnan(corr) else 0.0
        except Exception:
            corr = 0.0

        # Mutual information approximation via histogram
        try:
            mi = _approx_mutual_info(feat, y_train, bins=20)
        except Exception:
            mi = 0.0

        # Lag-1 autocorrelation of feature (persistence)
        feat_flat = x_train[:, :, j].reshape(-1)
        if len(feat_flat) > 1 and np.std(feat_flat) > 1e-8:
            auto_corr = abs(np.corrcoef(feat_flat[:-1], feat_flat[1:])[0, 1])
            if np.isnan(auto_corr):
                auto_corr = 0.0
        else:
            auto_corr = 0.0

        score = 0.4 * corr + 0.5 * mi + 0.1 * auto_corr
        scores.append((j, score, name))

    scores.sort(key=lambda item: item[1], reverse=True)
    selected = [0]  # always include carbon_price (target itself)
    for j, _, _ in scores:
        if j not in selected:
            selected.append(j)
        if len(selected) >= cfg.max_causal_vars:
            break
    return selected


def _approx_mutual_info(x: np.ndarray, y: np.ndarray, bins: int = 20) -> float:
    """Approximate mutual information via 2D histogram."""
    c_xy, _, _ = np.histogram2d(x, y, bins=bins)
    c_xy += 1e-10
    p_xy = c_xy / np.sum(c_xy)
    p_x = np.sum(p_xy, axis=1)
    p_y = np.sum(p_xy, axis=0)
    h_xy = -np.sum(p_xy * np.log(p_xy))
    h_x = -np.sum(p_x * np.log(p_x))
    h_y = -np.sum(p_y * np.log(p_y))
    mi = h_x + h_y - h_xy
    return max(0.0, float(mi))


# =============================================================================
# Adaptive Decomposition based on complexity
# =============================================================================
def adaptive_decompose(price_series: np.ndarray, cfg: RunConfig) -> tuple[list[np.ndarray], str]:
    """
    Decompose price series based on sample entropy complexity.
    Returns list of components and strategy name.
    """
    if not cfg.use_complexity_decomp:
        # No decomposition: return original as single component
        return [price_series.copy()], "none"

    se = sample_entropy(price_series, m=cfg.se_m, r=cfg.se_r)

    if se > cfg.complexity_threshold_high:
        # High complexity: use multi-scale decomposition (mov avg + residuals)
        return _multi_scale_decompose(price_series, windows=[5, 10, 20]), "multi_scale"
    elif se > cfg.complexity_threshold_low:
        # Medium complexity: FEDformer-style trend + seasonal
        return _fedformer_decompose(price_series, window=5), "fedformer_style"
    else:
        # Low complexity: simple trend + residual
        return _simple_decompose(price_series, window=5), "simple"


def _simple_decompose(series: np.ndarray, window: int = 5) -> list[np.ndarray]:
    """Simple moving average decomposition into trend and residual."""
    pad = window // 2
    trend = np.convolve(series, np.ones(window) / window, mode="same")
    # Fix edges
    if pad > 0:
        for i in range(pad):
            trend[i] = np.mean(series[: i + pad + 1])
            trend[-(i + 1)] = np.mean(series[-(i + pad + 1) :])
    residual = series - trend
    return [trend, residual]


def _fedformer_decompose(series: np.ndarray, window: int = 5) -> list[np.ndarray]:
    """FEDformer-style trend + seasonal decomposition."""
    pad = window // 2
    trend = np.convolve(series, np.ones(window) / window, mode="same")
    if pad > 0:
        for i in range(pad):
            trend[i] = np.mean(series[: i + pad + 1])
            trend[-(i + 1)] = np.mean(series[-(i + pad + 1) :])
    seasonal = series - trend
    # Further decompose seasonal into short and long cycles
    short_window = max(2, window // 2)
    short_pad = short_window // 2
    short_trend = np.convolve(seasonal, np.ones(short_window) / short_window, mode="same")
    if short_pad > 0:
        for i in range(short_pad):
            short_trend[i] = np.mean(seasonal[: i + short_pad + 1])
            short_trend[-(i + 1)] = np.mean(seasonal[-(i + short_pad + 1) :])
    short_cycle = seasonal - short_trend
    return [trend, short_trend, short_cycle]


def _multi_scale_decompose(series: np.ndarray, windows: list[int]) -> list[np.ndarray]:
    """Multi-scale decomposition with multiple moving average windows."""
    components = []
    remaining = series.copy()
    for w in windows:
        pad = w // 2
        trend = np.convolve(remaining, np.ones(w) / w, mode="same")
        if pad > 0:
            for i in range(pad):
                trend[i] = np.mean(remaining[: i + pad + 1])
                trend[-(i + 1)] = np.mean(remaining[-(i + pad + 1) :])
        components.append(trend)
        remaining = remaining - trend
    components.append(remaining)  # final residual
    return components


# =============================================================================
# Neural Network Models
# =============================================================================
class ITransformerModel(nn.Module):
    def __init__(self, lookback: int, features: int, d_model: int = 64, heads: int = 4, layers: int = 2, ff: int = 160, dropout: float = 0.12):
        super().__init__()
        self.value_embedding = nn.Linear(lookback, d_model)
        self.var_embedding = nn.Parameter(torch.zeros(1, features, d_model))
        enc = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.LayerNorm(features * d_model), nn.Linear(features * d_model, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, 1))
        self.short = nn.Linear(features * 3, 1)
        nn.init.zeros_(self.short.weight)
        nn.init.zeros_(self.short.bias)

    def forward(self, x, adj=None):
        tokens = self.value_embedding(x.transpose(1, 2)) + self.var_embedding
        if adj is not None:
            tokens = torch.einsum("ij,bjd->bid", adj, tokens)
        enc = self.encoder(tokens)
        raw = torch.cat([x[:, -1], x.mean(1), x.std(1, unbiased=False)], dim=1)
        return self.head(enc.flatten(1)) + self.short(raw)


class FEDformerLite(nn.Module):
    def __init__(self, lookback: int, features: int, d_model: int = 64, heads: int = 4, layers: int = 2, ff: int = 160, dropout: float = 0.12):
        super().__init__()
        self.trend = nn.AvgPool1d(kernel_size=5, stride=1, padding=2)
        self.proj = nn.Linear(features * 2, d_model)
        enc = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, 1))

    def forward(self, x, adj=None):
        trend = self.trend(x.transpose(1, 2)).transpose(1, 2)
        seasonal = x - trend
        z = self.proj(torch.cat([trend, seasonal], dim=-1))
        return self.head(self.encoder(z)[:, -1])


# =============================================================================
# Training helper
# =============================================================================
def train_torch_model(
    model: nn.Module,
    x_train,
    y_train,
    x_val,
    y_val,
    x_test,
    y_test,
    cfg: RunConfig,
    adj: np.ndarray | None = None,
):
    device = torch.device(cfg.device)
    target_scaler = StandardScaler()
    target_scaler.fit(y_train.reshape(-1, 1))
    y_train_s = target_scaler.transform(y_train.reshape(-1, 1)).reshape(-1).astype(np.float32)
    y_val_s = target_scaler.transform(y_val.reshape(-1, 1)).reshape(-1).astype(np.float32)
    y_test_s = target_scaler.transform(y_test.reshape(-1, 1)).reshape(-1).astype(np.float32)
    train_loader = DataLoader(TensorDataset(torch.tensor(x_train), torch.tensor(y_train_s).unsqueeze(-1)), batch_size=cfg.batch_size, shuffle=True)
    val_x = torch.tensor(x_val, dtype=torch.float32).to(device)
    val_y = torch.tensor(y_val_s, dtype=torch.float32).unsqueeze(-1).to(device)
    test_x = torch.tensor(x_test, dtype=torch.float32).to(device)
    adj_t = None if adj is None else torch.tensor(adj, dtype=torch.float32).to(device)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.SmoothL1Loss(beta=0.35)
    best_state, best_val, wait = None, float("inf"), 0
    max_epochs = max(1, cfg.epochs)
    for _ in range(max_epochs):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb, adj_t), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(val_x, adj_t), val_y).item()
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device).eval()
    with torch.no_grad():
        train_pred_s = model(torch.tensor(x_train, dtype=torch.float32).to(device), adj_t).cpu().numpy().reshape(-1)
        val_pred_s = model(val_x, adj_t).cpu().numpy().reshape(-1)
        test_pred_s = model(test_x, adj_t).cpu().numpy().reshape(-1)
    return (
        target_scaler.inverse_transform(train_pred_s.reshape(-1, 1)).reshape(-1),
        target_scaler.inverse_transform(val_pred_s.reshape(-1, 1)).reshape(-1),
        target_scaler.inverse_transform(test_pred_s.reshape(-1, 1)).reshape(-1),
    )


# =============================================================================
# XGBoost Expert
# =============================================================================
def train_xgb_expert(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, cfg: RunConfig):
    """Train XGBoost on flattened last-timestep features."""
    x_tr = x_train.reshape(x_train.shape[0], -1)
    x_va = x_val.reshape(x_val.shape[0], -1)
    target_scaler = StandardScaler()
    target_scaler.fit(y_train.reshape(-1, 1))
    y_tr_s = target_scaler.transform(y_train.reshape(-1, 1)).reshape(-1)
    y_va_s = target_scaler.transform(y_val.reshape(-1, 1)).reshape(-1)

    model = XGBRegressor(
        n_estimators=cfg.xgb_estimators,
        learning_rate=cfg.xgb_lr,
        max_depth=cfg.xgb_max_depth,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=cfg.seed,
        n_jobs=1,
        verbosity=0,
    )
    model.fit(x_tr, y_tr_s, eval_set=[(x_va, y_va_s)], verbose=False)
    return model, target_scaler


def predict_xgb(model, target_scaler, x: np.ndarray) -> np.ndarray:
    x_flat = x.reshape(x.shape[0], -1)
    pred_s = model.predict(x_flat)
    return target_scaler.inverse_transform(pred_s.reshape(-1, 1)).reshape(-1)


# =============================================================================
# Adjacency (causal graph)
# =============================================================================
def make_adjacency(x_train: np.ndarray, selected: list[int]) -> np.ndarray:
    n = len(FEATURE_COLS)
    adj = np.eye(n, dtype=np.float32)
    if len(selected) <= 1:
        return adj
    data = x_train[:, :, :].reshape(-1, n)
    corr = np.corrcoef(data, rowvar=False)
    corr = np.nan_to_num(np.abs(corr), nan=0.0, posinf=0.0, neginf=0.0)
    mask = np.zeros_like(corr)
    for i in selected:
        for j in selected:
            mask[i, j] = 1.0
    adj = corr * mask + np.eye(n)
    adj = adj / np.clip(adj.sum(axis=1, keepdims=True), 1e-8, None)
    return adj.astype(np.float32)


# =============================================================================
# Differential Evolution Fusion
# =============================================================================
def constrained_simplex(vec: np.ndarray) -> np.ndarray:
    v = np.clip(np.asarray(vec, dtype=float), 1e-10, None)
    return v / v.sum()


def de_fusion_objective(w: np.ndarray, preds: list[np.ndarray], y_true: np.ndarray, prev_y: np.ndarray, rmse_weight: float = 0.10) -> float:
    w = constrained_simplex(w)
    y_pred = sum(w[i] * preds[i] for i in range(len(w)))
    m = compute_metrics(y_true, y_pred, prev_y)
    # Entropy regularization to encourage diversity
    entropy = -np.sum(w * np.log(np.maximum(w, 1e-12)))
    max_entropy = np.log(len(w))
    entropy_bonus = 0.001 * (max_entropy - entropy)  # small penalty for extreme weights
    return (1.0 - rmse_weight) * m["MAE"] + rmse_weight * m["RMSE"] + entropy_bonus


def differential_evolution_fusion(preds: list[np.ndarray], y_true: np.ndarray, prev_y: np.ndarray, cfg: RunConfig, rng: np.random.Generator, complexity_level: str = "high") -> tuple[np.ndarray, np.ndarray]:
    """Optimize fusion weights on validation set using DE."""
    if not cfg.use_evo_fusion or len(preds) < 2:
        # Simple average or single prediction
        if len(preds) == 1:
            return preds[0], np.array([1.0])
        w = np.ones(len(preds)) / len(preds)
        return sum(w[i] * preds[i] for i in range(len(w))), w

    dim = len(preds)
    # Seed with complexity-aware priors (soft routing)
    # Expert order: ets, ml, freq, seq
    seeds = []
    if complexity_level == "low":
        # Strong bias toward ETS (trend anchor)
        if dim >= 2:
            seeds.append([0.85, 0.15] + [0.0] * (dim - 2))
            seeds.append([0.80, 0.20] + [0.0] * (dim - 2))
        if dim >= 3:
            seeds.append([0.70, 0.20, 0.10] + [0.0] * (dim - 3))
        if dim >= 4:
            seeds.append([0.65, 0.20, 0.10, 0.05] + [0.0] * (dim - 4))
    elif complexity_level == "medium":
        # Balanced bias toward FEDformer (freq domain)
        if dim >= 2:
            seeds.append([0.35, 0.15] + [0.0] * (dim - 2))
            seeds.append([0.40, 0.20] + [0.0] * (dim - 2))
        if dim >= 3:
            seeds.append([0.30, 0.10, 0.60] + [0.0] * (dim - 3))
            seeds.append([0.35, 0.15, 0.50] + [0.0] * (dim - 3))
        if dim >= 4:
            seeds.append([0.25, 0.10, 0.45, 0.20] + [0.0] * (dim - 4))
    else:  # high
        # Open ensemble, equal-ish start
        if dim >= 2:
            seeds.append([0.45, 0.25] + [0.0] * (dim - 2))
            seeds.append([0.40, 0.30] + [0.0] * (dim - 2))
        if dim >= 3:
            seeds.append([0.35, 0.20, 0.45] + [0.0] * (dim - 3))
            seeds.append([0.30, 0.25, 0.45] + [0.0] * (dim - 3))
        if dim >= 4:
            seeds.append([0.25, 0.15, 0.35, 0.25] + [0.0] * (dim - 4))
    seeds.append([1.0 / dim] * dim)  # equal-weight fallback

    pop = np.vstack([rng.random((cfg.evo_population, dim)), np.array(seeds, dtype=float)])
    pop_w = np.vstack([constrained_simplex(v) for v in pop])
    scores = np.array([de_fusion_objective(w, preds, y_true, prev_y, cfg.rmse_weight) for w in pop_w])

    f, cr = cfg.evo_f, cfg.evo_cr
    for _ in range(cfg.evo_iterations):
        for i in range(len(pop_w)):
            idx = rng.choice(len(pop_w), 3, replace=False)
            a, b, c = pop_w[idx]
            mutant = np.clip(a + f * (b - c), 1e-10, 1.0)
            cross = rng.random(dim) < cr
            if not cross.any():
                cross[rng.integers(0, dim)] = True
            trial = np.where(cross, mutant, pop_w[i])
            trial_w = constrained_simplex(trial)
            trial_score = de_fusion_objective(trial_w, preds, y_true, prev_y, cfg.rmse_weight)
            if trial_score < scores[i]:
                pop_w[i] = trial_w
                scores[i] = trial_score

    best = int(np.argmin(scores))
    w = pop_w[best]
    y_pred = sum(w[i] * preds[i] for i in range(len(w)))
    return y_pred, w


# =============================================================================
# Residual Correction (online meta-learning)
# =============================================================================
def online_residual_correction(
    historical_residuals: list[np.ndarray],
    historical_prev_y: list[np.ndarray],
    current_residual: np.ndarray,
    current_prev_y: np.ndarray,
    cfg: RunConfig,
) -> np.ndarray:
    """
    Use historical block residuals to learn a simple correction pattern.
    If no history, return zeros.
    """
    if not cfg.use_residual_correction or len(historical_residuals) < cfg.residual_window:
        return np.zeros_like(current_residual)

    # Use last N blocks of residuals to fit a ridge regression on prev_y
    X = np.concatenate([r.reshape(-1, 1) for r in historical_residuals[-cfg.residual_window:]], axis=0)
    y = np.concatenate([p.reshape(-1, 1) for p in historical_prev_y[-cfg.residual_window:]], axis=0)
    # Simple approach: use rolling mean of recent residuals
    recent = np.concatenate(historical_residuals[-cfg.residual_window:])
    correction = np.mean(recent) * np.ones_like(current_residual)
    # Shrink correction
    return 0.3 * correction


# =============================================================================
# Main Block Runner
# =============================================================================
def _ets_holt_predict(prices: np.ndarray, train_pos: np.ndarray, val_pos: np.ndarray, test_pos: np.ndarray, cfg: RunConfig):
    """ETS Holt rolling forecast as the anchor expert.
    Uses point-by-point prediction with periodic refitting (every 20 steps).
    """
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    positions = np.concatenate([val_pos, test_pos])
    preds = []
    cache_pred = None
    refit_every = 20
    for i, p in enumerate(positions):
        if i % max(1, refit_every) == 0 or cache_pred is None:
            history = prices[:p].astype(float)
            try:
                fitted = ExponentialSmoothing(history, trend="add", damped_trend=True, seasonal=None).fit(optimized=True)
                cache_pred = float(fitted.forecast(1)[0])
            except Exception:
                cache_pred = float(history[-1])
        preds.append(cache_pred)
        cache_pred = None
    val_pred = np.asarray(preds[:len(val_pos)], dtype=float)
    test_pred = np.asarray(preds[len(val_pos):], dtype=float)
    return val_pred, test_pred


def _load_mtgcn_predictions(cfg: RunConfig, block_id: int, n_val: int, n_test: int):
    """Load pre-computed MTGCN predictions for current block by index order."""
    mtgcn_path = Path(cfg.output_root) / "graph_convolution" / "MTGCN" / "predictions.csv"
    if not mtgcn_path.exists():
        return None, None
    try:
        df = pd.read_csv(mtgcn_path)
        block_df = df[df["block"] == block_id].sort_values("date").reset_index(drop=True)
        if len(block_df) != n_val + n_test:
            return None, None
        return block_df["y_pred"].values[:n_val].astype(float), block_df["y_pred"].values[n_val:].astype(float)
    except Exception:
        return None, None


def run_block(df: pd.DataFrame, block, cfg: RunConfig, block_id: int, hist_resid: list, hist_prev: list, rng: np.random.Generator):
    set_seed(cfg.seed + block_id)
    train_pos, val_pos, test_pos = block
    values = df[FEATURE_COLS].astype(float).values
    prices = df[TARGET_COL].astype(float).values
    dates = df["date"].values

    x_train, y_train, y_price_train, prev_train, _, _ = build_samples(values, prices, dates, train_pos, cfg)
    x_val, y_val, y_price_val, prev_val, val_dates, _ = build_samples(values, prices, dates, val_pos, cfg)
    x_test, y_test, y_price_test, prev_test, test_dates, _ = build_samples(values, prices, dates, test_pos, cfg)

    # ---- Layer 1: Causal Screening ----
    selected = causal_screen(x_train, y_train, cfg)
    x_train_s, x_val_s, x_test_s, _ = scale_samples(x_train, x_val, x_test)
    adj = make_adjacency(x_train_s, selected)

    extra = {
        "selected_features": "|".join(FEATURE_COLS[i] for i in selected),
        "n_selected": len(selected),
    }

    # ---- Layer 2: Complexity Assessment ----
    train_prices_for_complexity = prices[train_pos]
    se = sample_entropy(train_prices_for_complexity, cfg.se_m, cfg.se_r)
    extra["complexity_se"] = se

    # Ablation branches
    if cfg.ablation == "base":
        model = ITransformerModel(cfg.lookback, len(FEATURE_COLS), d_model=64, ff=160)
        _, va_label, te_label = train_torch_model(model, x_train_s, y_train, x_val_s, y_val, x_test_s, y_test, cfg)
        val_price_pred = inverse_label(va_label, prev_val, cfg)
        test_price_pred = inverse_label(te_label, prev_test, cfg)
        extra.update({"w_ets": 0.0, "w_freq": 0.0, "w_seq": 1.0, "w_ml": 0.0, "complexity_level": "na"})
        metrics = compute_metrics(y_price_test, test_price_pred, prev_test)
        val_metrics = compute_metrics(y_price_val, val_price_pred, prev_val)
        pred_df = pd.DataFrame({
            "block": block_id, "date": pd.to_datetime(test_dates),
            "y_true": y_price_test, "y_pred": test_price_pred, "prev_y": prev_test,
            "error": y_price_test - test_price_pred,
        })
        log = {"block": block_id, **metrics, "val_MAE": val_metrics["MAE"], **extra}
        return metrics, pred_df, log, (y_price_test - test_price_pred), prev_test

    elif cfg.ablation == "causal_graph":
        model = ITransformerModel(cfg.lookback, len(FEATURE_COLS), d_model=64, ff=160)
        _, va_label, te_label = train_torch_model(model, x_train_s, y_train, x_val_s, y_val, x_test_s, y_test, cfg, adj)
        val_price_pred = inverse_label(va_label, prev_val, cfg)
        test_price_pred = inverse_label(te_label, prev_test, cfg)
        extra.update({"w_ets": 0.0, "w_freq": 0.0, "w_seq": 1.0, "w_ml": 0.0, "complexity_level": "na"})
        metrics = compute_metrics(y_price_test, test_price_pred, prev_test)
        val_metrics = compute_metrics(y_price_val, val_price_pred, prev_val)
        pred_df = pd.DataFrame({
            "block": block_id, "date": pd.to_datetime(test_dates),
            "y_true": y_price_test, "y_pred": test_price_pred, "prev_y": prev_test,
            "error": y_price_test - test_price_pred,
        })
        log = {"block": block_id, **metrics, "val_MAE": val_metrics["MAE"], **extra}
        return metrics, pred_df, log, (y_price_test - test_price_pred), prev_test

    elif cfg.ablation == "fedformer":
        model = FEDformerLite(cfg.lookback, len(FEATURE_COLS), d_model=64, ff=160)
        _, va_label, te_label = train_torch_model(model, x_train_s, y_train, x_val_s, y_val, x_test_s, y_test, cfg)
        val_price_pred = inverse_label(va_label, prev_val, cfg)
        test_price_pred = inverse_label(te_label, prev_test, cfg)
        extra.update({"w_trend": 0.0, "w_freq": 1.0, "w_seq": 0.0, "w_ml": 0.0, "complexity_level": "na"})
        metrics = compute_metrics(y_price_test, test_price_pred, prev_test)
        val_metrics = compute_metrics(y_price_val, val_price_pred, prev_val)
        pred_df = pd.DataFrame({
            "block": block_id, "date": pd.to_datetime(test_dates),
            "y_true": y_price_test, "y_pred": test_price_pred, "prev_y": prev_test,
            "error": y_price_test - test_price_pred,
        })
        log = {"block": block_id, **metrics, "val_MAE": val_metrics["MAE"], **extra}
        return metrics, pred_df, log, (y_price_test - test_price_pred), prev_test

    # ---- Full C2ADE3 Pipeline ----
    # Determine complexity level and build expert pool
    if not cfg.use_complexity_decomp:
        complexity_level = "high"  # force full ensemble
    elif se > cfg.complexity_threshold_high:
        complexity_level = "high"
    elif se > cfg.complexity_threshold_low:
        complexity_level = "medium"
    else:
        complexity_level = "low"
    extra["complexity_level"] = complexity_level

    # Build expert pool based on complexity and ablation settings
    # Strategy: always include ETS_Holt (strongest single model for carbon price)
    # and optionally add XGBoost, FEDformer, iTransformer based on complexity
    experts_val = []
    experts_test = []
    expert_names = []

    # Expert 1: ETS_Holt (trend anchor - strongest baseline for carbon markets)
    if cfg.ablation not in {"no_routing"}:
        va_ets, te_ets = _ets_holt_predict(prices, train_pos, val_pos, test_pos, cfg)
        experts_val.append(va_ets)
        experts_test.append(te_ets)
        expert_names.append("ets")

    # Expert 2: XGBoost (structured feature expert with causal-screened inputs)
    if cfg.ablation not in {"no_routing"}:
        xgb_model, xgb_scaler = train_xgb_expert(x_train_s, y_train, x_val_s, y_val, cfg)
        va_xgb = predict_xgb(xgb_model, xgb_scaler, x_val_s)
        te_xgb = predict_xgb(xgb_model, xgb_scaler, x_test_s)
        experts_val.append(va_xgb)
        experts_test.append(te_xgb)
        expert_names.append("ml")

    # Expert 3: MTGCN (graph convolution expert - pre-computed)
    if cfg.use_mtgcn:
        va_mtgcn, te_mtgcn = _load_mtgcn_predictions(cfg, block_id, len(y_price_val), len(y_price_test))
        if va_mtgcn is not None:
            experts_val.append(va_mtgcn)
            experts_test.append(te_mtgcn)
            expert_names.append("mtgcn")

    # Expert 4: FEDformer (frequency-domain decomposition expert)
    # Include for all complexity levels when not using routing, or for medium/high
    include_fed = not cfg.use_component_routing or complexity_level in {"medium", "high"}
    if include_fed:
        fed_model = FEDformerLite(cfg.lookback, len(FEATURE_COLS), d_model=64, ff=160)
        _, va_fed, te_fed = train_torch_model(fed_model, x_train_s, y_train, x_val_s, y_val, x_test_s, y_test, cfg)
        experts_val.append(inverse_label(va_fed, prev_val, cfg))
        experts_test.append(inverse_label(te_fed, prev_test, cfg))
        expert_names.append("freq")

    # Expert 4: iTransformer + Causal Graph (sequential expert)
    include_itrans = not cfg.use_component_routing or complexity_level == "high"
    if include_itrans:
        itrans_model = ITransformerModel(cfg.lookback, len(FEATURE_COLS), d_model=64, ff=160)
        _, va_itrans, te_itrans = train_torch_model(itrans_model, x_train_s, y_train, x_val_s, y_val, x_test_s, y_test, cfg, adj)
        experts_val.append(inverse_label(va_itrans, prev_val, cfg))
        experts_test.append(inverse_label(te_itrans, prev_test, cfg))
        expert_names.append("seq")

    # ---- Layer 3+4: DE Fusion ----
    if len(experts_test) == 1:
        val_price_pred = experts_val[0]
        test_price_pred = experts_test[0]
        w = np.array([1.0])
    else:
        val_price_pred, w = differential_evolution_fusion(experts_val, y_price_val, prev_val, cfg, rng, complexity_level)
        test_price_pred = sum(w[i] * experts_test[i] for i in range(len(w)))

    # ---- Layer 5: Online Residual Correction ----
    if cfg.use_residual_correction and len(hist_resid) >= cfg.residual_window:
        # Compute rolling mean bias from recent blocks
        recent_residuals = hist_resid[-cfg.residual_window:]
        # Check if each block's mean residual has the same sign (persistent bias)
        block_means = [float(np.mean(r)) for r in recent_residuals]
        mean_bias = np.mean(block_means)
        # Adaptive: only apply when recent block-level biases are consistent
        if all(m > 0 for m in block_means) or all(m < 0 for m in block_means):
            test_price_pred = test_price_pred + 0.15 * mean_bias
            extra["residual_correction"] = 0.15 * mean_bias
        else:
            extra["residual_correction"] = 0.0
    else:
        extra["residual_correction"] = 0.0

    # Store weights
    weight_dict = {"w_ets": 0.0, "w_freq": 0.0, "w_seq": 0.0, "w_ml": 0.0, "w_mtgcn": 0.0}
    for i, name in enumerate(expert_names):
        key = f"w_{name}"
        if key in weight_dict:
            weight_dict[key] = float(w[i]) if i < len(w) else 0.0
    extra.update(weight_dict)

    metrics = compute_metrics(y_price_test, test_price_pred, prev_test)
    val_metrics = compute_metrics(y_price_val, val_price_pred, prev_val)
    pred_df = pd.DataFrame({
        "block": block_id, "date": pd.to_datetime(test_dates),
        "y_true": y_price_test, "y_pred": test_price_pred, "prev_y": prev_test,
        "error": y_price_test - test_price_pred,
    })
    log = {"block": block_id, **metrics, "val_MAE": val_metrics["MAE"], **extra}
    return metrics, pred_df, log, (y_price_test - test_price_pred), prev_test


# =============================================================================
# Argument Parsing
# =============================================================================
def parse_args() -> RunConfig:
    parser = argparse.ArgumentParser(description="C2ADE3: Causal-Complexity-Adaptive Decomposition-Differential Evolutionary Ensemble for Carbon Price Forecasting")
    parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("--lookback", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--train_window", type=int, default=1000)
    parser.add_argument("--val_window", type=int, default=180)
    parser.add_argument("--test_window", type=int, default=100)
    parser.add_argument("--max_blocks", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight_decay", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target_mode", type=str, default="diff", choices=["price", "diff"])
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_root", type=str, default="paper_results_3")
    parser.add_argument("--save_predictions", type=str, default="")
    parser.add_argument("--ablation", type=str, default="full",
                        choices=["base", "causal_graph", "fedformer", "no_causal", "no_complexity", "no_routing", "no_evo", "no_residual", "equal_avg_all", "de_all_nocausal", "full"])
    parser.add_argument("--max_causal_vars", type=int, default=5)
    parser.add_argument("--run_tag", type=str, default="")
    # C2ADE3 args
    parser.add_argument("--use_causal_screen", action="store_true", default=True)
    parser.add_argument("--no_causal_screen", action="store_false", dest="use_causal_screen")
    parser.add_argument("--use_complexity_decomp", action="store_true", default=True)
    parser.add_argument("--no_complexity_decomp", action="store_false", dest="use_complexity_decomp")
    parser.add_argument("--use_component_routing", action="store_true", default=True)
    parser.add_argument("--no_component_routing", action="store_false", dest="use_component_routing")
    parser.add_argument("--use_evo_fusion", action="store_true", default=True)
    parser.add_argument("--no_evo_fusion", action="store_false", dest="use_evo_fusion")
    parser.add_argument("--use_residual_correction", action="store_true", default=True)
    parser.add_argument("--no_residual_correction", action="store_false", dest="use_residual_correction")
    parser.add_argument("--complexity_threshold_high", type=float, default=1.2)
    parser.add_argument("--complexity_threshold_low", type=float, default=0.6)
    parser.add_argument("--evo_population", type=int, default=36)
    parser.add_argument("--evo_iterations", type=int, default=80)
    parser.add_argument("--trend_min_weight", type=float, default=0.45)
    parser.add_argument("--xgb_estimators", type=int, default=300)
    parser.add_argument("--xgb_lr", type=float, default=0.03)
    parser.add_argument("--xgb_max_depth", type=int, default=4)
    parser.add_argument("--residual_window", type=int, default=3)
    parser.add_argument("--rmse_weight", type=float, default=0.10)
    parser.add_argument("--use_mtgcn", action="store_true", default=True)
    parser.add_argument("--no_use_mtgcn", action="store_false", dest="use_mtgcn")
    ns = parser.parse_args()
    cfg = RunConfig(**vars(ns))

    # Ablation mapping
    ablation_map = {
        "base": {"use_causal_screen": False, "use_complexity_decomp": False, "use_component_routing": False, "use_evo_fusion": False, "use_residual_correction": False},
        "causal_graph": {"use_causal_screen": True, "use_complexity_decomp": False, "use_component_routing": False, "use_evo_fusion": False, "use_residual_correction": False},
        "fedformer": {"use_causal_screen": False, "use_complexity_decomp": False, "use_component_routing": False, "use_evo_fusion": False, "use_residual_correction": False},
        "no_causal": {"use_causal_screen": False, "use_complexity_decomp": True, "use_component_routing": True, "use_evo_fusion": True, "use_residual_correction": True},
        "no_complexity": {"use_causal_screen": True, "use_complexity_decomp": False, "use_component_routing": True, "use_evo_fusion": True, "use_residual_correction": True},
        "no_routing": {"use_causal_screen": True, "use_complexity_decomp": True, "use_component_routing": False, "use_evo_fusion": True, "use_residual_correction": True},
        "no_evo": {"use_causal_screen": True, "use_complexity_decomp": True, "use_component_routing": True, "use_evo_fusion": False, "use_residual_correction": True},
        "no_residual": {"use_causal_screen": True, "use_complexity_decomp": True, "use_component_routing": True, "use_evo_fusion": True, "use_residual_correction": False},
        "equal_avg_all": {"use_causal_screen": False, "use_complexity_decomp": False, "use_component_routing": False, "use_evo_fusion": False, "use_residual_correction": False},
        "de_all_nocausal": {"use_causal_screen": False, "use_complexity_decomp": False, "use_component_routing": False, "use_evo_fusion": True, "use_residual_correction": False},
        "full": {},
    }
    if cfg.ablation in ablation_map:
        for k, v in ablation_map[cfg.ablation].items():
            setattr(cfg, k, v)

    if cfg.device == "cuda" and not torch.cuda.is_available():
        cfg.device = "cpu"
    return cfg


# =============================================================================
# Main
# =============================================================================
def run_single_model(cfg: RunConfig) -> dict[str, float]:
    start = time.time()
    df = load_dataframe(cfg.data_path)
    blocks = make_blocks(len(df), cfg)
    tag = cfg.run_tag if cfg.run_tag else cfg.ablation
    out_name = f"C2ADE3__{tag}"
    out_dir = Path(cfg.output_root) / "proposed" / out_name
    out_dir.mkdir(parents=True, exist_ok=True)

    model_name = "C2ADE3-CausalComplexityAdaptiveDecompositionEvolutionaryEnsemble"
    print(f"Model: {model_name} | ablation={cfg.ablation} | category=proposed | device={cfg.device} | blocks={len(blocks)}")
    print(f"Data: {cfg.data_path}")
    print(f"C2ADE3 config: causal={cfg.use_causal_screen}, complexity={cfg.use_complexity_decomp}, "
          f"routing={cfg.use_component_routing}, evo={cfg.use_evo_fusion}, residual={cfg.use_residual_correction}")

    rng = np.random.default_rng(cfg.seed)
    logs, pred_frames = [], []
    hist_resid, hist_prev = [], []

    for block_id, block in enumerate(blocks, 1):
        train_pos, val_pos, test_pos = block
        dates = df["date"].values
        print(
            f"[Block {block_id:03d}] train {str(dates[train_pos[0]])[:10]}..{str(dates[train_pos[-1]])[:10]} | "
            f"val {str(dates[val_pos[0]])[:10]}..{str(dates[val_pos[-1]])[:10]} | "
            f"test {str(dates[test_pos[0]])[:10]}..{str(dates[test_pos[-1]])[:10]}"
        )
        metrics, pred_df, log, resid, prev = run_block(df, block, cfg, block_id, hist_resid, hist_prev, rng)
        print_metrics(f"BLOCK {block_id:03d}", metrics)
        logs.append(log)
        pred_frames.append(pred_df)
        hist_resid.append(resid)
        hist_prev.append(prev)

    predictions = pd.concat(pred_frames, ignore_index=True)
    summary = compute_metrics(predictions["y_true"].values, predictions["y_pred"].values, predictions["prev_y"].values)
    summary.update({
        "model_key": "c2ade3",
        "model_name": model_name,
        "category": "proposed",
        "ablation": cfg.ablation,
        "block_count": len(blocks),
        "prediction_count": len(predictions),
        "elapsed_sec": time.time() - start,
        "device": cfg.device,
        "output_dir": str(out_dir),
    })
    print_metrics("PAPER-STYLE ROLLING TEST", summary)
    predictions.to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(logs).to_csv(out_dir / "block_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([summary]).to_csv(out_dir / "summary.csv", index=False, encoding="utf-8-sig")
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)
    if cfg.save_predictions:
        Path(cfg.save_predictions).parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(cfg.save_predictions, index=False, encoding="utf-8-sig")
    return summary


if __name__ == "__main__":
    cfg = parse_args()
    run_single_model(cfg)
