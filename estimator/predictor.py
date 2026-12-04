"""Random Forest prediction of training energy; CO2 = predicted kWh x grid intensity.

Energy (not CO2) is the target because the grid factor is a known multiplier.
Target is log-transformed since energy spans several orders of magnitude.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from . import energy

MODEL_TYPES = ["Linear / Logistic", "Tree ensemble", "MLP", "CNN", "RNN / LSTM", "Transformer", "Other"]
NUMERIC = ["dataset_size", "parameters_m", "epochs", "batch_size", "hours", "cpu_tdp_w",
           "cpu_util", "gpu_tdp_w", "gpu_count", "gpu_util", "ram_gb", "pue"]
CATEGORICAL = ["model_type", "precision"]
FEATURES = NUMERIC + CATEGORICAL
ENGINEERED = "rated_kwh"   # rated chip power x hours x PUE: known before training starts
MIN_REAL_RUNS = 30


def synthetic_runs(n=3000, seed=42):
    """Simulated runs from the physics model plus 8% noise, used until real history exists."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        gpu_tdp = float(rng.choice([0, 70, 115, 170, 250, 350, 450, 700]))
        r = {
            "model_type": str(rng.choice(MODEL_TYPES)), "precision": str(rng.choice(["fp32", "mixed"])),
            "dataset_size": int(10 ** rng.uniform(3, 7)), "parameters_m": float(10 ** rng.uniform(-2, 3)),
            "epochs": int(rng.integers(1, 101)), "batch_size": int(2 ** rng.integers(3, 10)),
            "hours": float(10 ** rng.uniform(-2, 2)), "cpu_tdp_w": float(rng.uniform(15, 280)),
            "cpu_util": float(rng.uniform(0.1, 1)), "gpu_tdp_w": gpu_tdp,
            "gpu_count": int(rng.choice([1, 1, 1, 2, 4, 8])) if gpu_tdp else 0,
            "gpu_util": float(rng.uniform(0.15, 1)) if gpu_tdp else 0.0,
            "ram_gb": float(rng.choice([8, 16, 32, 64, 128, 256])),
            "pue": float(rng.choice([1.0, 1.2, 1.6])),
        }
        kwh = energy.energy_from_specs(r["hours"], r["cpu_tdp_w"], r["cpu_util"], r["ram_gb"],
                                       r["gpu_tdp_w"], r["gpu_count"], r["gpu_util"], r["pue"])
        r["energy_kwh"] = kwh["energy_kwh"] * float(rng.lognormal(0, 0.08))
        rows.append(r)
    return pd.DataFrame(rows)


def _with_rated(frame):
    X = frame[FEATURES].copy()
    watts = X["cpu_tdp_w"] + X["gpu_tdp_w"] * X["gpu_count"]
    X[ENGINEERED] = np.log1p((watts * X["hours"] * X["pue"]).astype(float) / 1000)
    return X


def _pipeline():
    prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
                             remainder="passthrough")
    forest = RandomForestRegressor(n_estimators=150, min_samples_leaf=2, max_features=0.8,
                                   random_state=42, n_jobs=-1)
    return Pipeline([("prep", prep), ("rf", forest)])


def _score(y_log, pred_log):
    actual, pred = np.expm1(y_log), np.expm1(pred_log)
    return {
        "r2_log": r2_score(y_log, pred_log),
        "r2_kwh": r2_score(actual, pred),
        "mae_kwh": mean_absolute_error(actual, pred),
        "median_error_pct": float(np.median(np.abs(pred - actual) / np.maximum(actual, 1e-9)) * 100),
    }


class CarbonPredictor:
    def fit(self, history=None):
        usable = pd.DataFrame()
        if history is not None and len(history):
            # Demo rows are simulated, so they never count as real history.
            real = history[history["source"] != "demo"]
            usable = real.dropna(subset=FEATURES + ["energy_kwh"])
            usable = usable[usable["energy_kwh"] > 0]
        if len(usable) >= MIN_REAL_RUNS:
            data, self.data_source = usable, f"{len(usable)} of your recorded runs"
        else:
            data, self.data_source = synthetic_runs(), "3,000 simulated runs"
        self.real_runs = len(usable)

        X, y = _with_rated(data), np.log1p(data["energy_kwh"].astype(float))
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        self.model = _pipeline().fit(X_train, y_train)
        pred = self.model.predict(X_test)
        self.metrics = _score(y_test, pred)
        self.test_points = pd.DataFrame({"actual_kwh": np.expm1(y_test), "predicted_kwh": np.expm1(pred)})
        folds = KFold(5, shuffle=True, random_state=42).split(X)
        scores = [r2_score(y.iloc[te], _pipeline().fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te]))
                  for tr, te in folds]
        self.metrics["cv_r2_log"] = float(np.mean(scores))

        names = self.model.named_steps["prep"].get_feature_names_out()
        weights = pd.Series(self.model.named_steps["rf"].feature_importances_, index=names)
        self.importance = pd.Series(
            {f: weights[[n for n in names if n.split("__", 1)[1].startswith(f)]].sum() for f in FEATURES + [ENGINEERED]}
        ).sort_values()
        return self

    def predict(self, run, intensity):
        X = _with_rated(pd.DataFrame([{f: run[f] for f in FEATURES}]))
        encoded = self.model.named_steps["prep"].transform(X)
        trees = np.array([np.expm1(t.predict(encoded)[0])
                          for t in self.model.named_steps["rf"].estimators_])
        kwh = float(np.expm1(self.model.predict(X)[0]))
        low, high = (float(v) for v in np.percentile(trees, [10, 90]))
        return {"energy_kwh": kwh, "low_kwh": min(low, kwh), "high_kwh": max(high, kwh),
                "co2_kg": energy.co2_kg(kwh, intensity)}
