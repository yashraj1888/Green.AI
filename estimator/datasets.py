"""User-supplied data: train models on an uploaded dataset, or import past training runs."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import energy, storage
from .tracker import CarbonTracker

MODELS = {  # label: (model type, classifier factory, regressor factory)
    "Linear / Logistic": ("Linear / Logistic", lambda: LogisticRegression(max_iter=1000), Ridge),
    "Random forest": ("Tree ensemble", lambda: RandomForestClassifier(n_jobs=-1, random_state=0),
                      lambda: RandomForestRegressor(n_jobs=-1, random_state=0)),
    "Gradient boosting": ("Tree ensemble", lambda: HistGradientBoostingClassifier(random_state=0),
                          lambda: HistGradientBoostingRegressor(random_state=0)),
    "Neural network (MLP)": ("MLP", lambda: MLPClassifier(max_iter=200, early_stopping=False,
                                                          random_state=0),
                             lambda: MLPRegressor(max_iter=200, random_state=0)),
}


def detect_task(y):
    if pd.api.types.is_numeric_dtype(y) and not pd.api.types.is_bool_dtype(y) and y.nunique() > 20:
        return "regression"
    return "classification"


def prepare(df, target):
    """Clean the table. Returns X, y, task, preprocessor, ignored column names."""
    df = df.dropna(subset=[target])
    if len(df) < 20:
        raise ValueError("Need at least 20 rows with a value in the target column.")
    y, X = df[target], df.drop(columns=[target])
    task = detect_task(y)
    if task == "classification":
        y = y.astype(str)
        if y.nunique() < 2:
            raise ValueError("The target column has only one value.")
        if y.nunique() > 100:
            raise ValueError("The target has over 100 different labels. It looks like an ID or free text.")
    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and X[c].notna().any()]
    categorical = [c for c in X.columns if c not in numeric and 0 < X[c].nunique() <= 50]
    ignored = [c for c in X.columns if c not in numeric + categorical]
    if not numeric + categorical:
        raise ValueError("No usable feature columns.")
    X = X[numeric + categorical].copy()
    X[categorical] = X[categorical].astype(object).where(X[categorical].notna(), "missing").astype(str)
    X[numeric] = X[numeric].replace([np.inf, -np.inf], np.nan)
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])
    return X, y, task, prep, ignored


def train_and_track(df, target, models, region, dataset_name="dataset", pue=1.0, db_path=None):
    """Train each chosen model on df while tracking energy. Saves every run to history."""
    X, y, task, prep, ignored = prepare(df, target)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
    results = []
    for label in models:
        model_type, classifier, regressor = MODELS[label]
        pipe = make_pipeline(prep, (classifier if task == "classification" else regressor)())
        with CarbonTracker(f"{dataset_name}: {label}", model_type=model_type, region=region,
                           dataset_size=len(X_train), batch_size=min(200, len(X_train)),
                           epochs=1, pue=pue, interval=0.5, db_path=db_path, save=False) as tracker:
            pipe.fit(X_train, y_train)
        run = tracker.result
        if label == "Neural network (MLP)":
            run["epochs"] = int(pipe[-1].n_iter_)
        score = float(pipe.score(X_test, y_test))
        run["accuracy"] = score if task == "classification" else None
        storage.add_run(run, db_path)
        results.append({"model": label, "score": score, "seconds": run["hours"] * 3600,
                        "energy_kwh": run["energy_kwh"], "co2_kg": run["co2_kg"]})
    return pd.DataFrame(results), task, ignored


TEMPLATE = pd.DataFrame([{
    "name": "example-run", "model_type": "CNN", "hours": 2.0, "dataset_size": 50000,
    "parameters_m": 5.0, "epochs": 20, "batch_size": 64, "precision": "fp32", "accuracy": 0.9,
    "cpu_tdp_w": 65, "cpu_util": 0.5, "gpu_count": 1, "gpu_tdp_w": 170, "gpu_util": 0.7,
    "ram_gb": 16, "pue": 1.0, "region": "India", "energy_kwh": None,
}])


def import_runs(df, db_path=None):
    """Import past runs. Only name and hours are required. All rows are checked before any is saved."""
    missing = {"name", "hours"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing column(s): {', '.join(sorted(missing))}")
    defaults = TEMPLATE.iloc[0].to_dict()
    defaults.update(model_type="Other", dataset_size=0, parameters_m=0.0, epochs=0, batch_size=0,
                    accuracy=None, gpu_count=0, gpu_tdp_w=0, gpu_util=0.0)
    rows = []
    for number, record in enumerate(df.to_dict("records"), start=2):   # row 1 is the header
        run = {**defaults, **{k: v for k, v in record.items() if pd.notna(v)}}
        try:
            if pd.isna(record.get("name")) or pd.isna(record.get("hours")):
                raise ValueError("name and hours cannot be blank")
            for key in ("hours", "cpu_tdp_w", "cpu_util", "gpu_count", "gpu_tdp_w", "gpu_util",
                        "ram_gb", "pue", "dataset_size", "parameters_m", "epochs", "batch_size"):
                run[key] = float(run[key])
                if not np.isfinite(run[key]) or run[key] < 0:
                    raise ValueError(f"{key} must be zero or more")
            for key in ("cpu_util", "gpu_util"):
                if run[key] > 1:
                    raise ValueError(f"{key} must be between 0 and 1")
            if run["region"] not in energy.GRID_INTENSITY:
                raise ValueError(f"unknown region '{run['region']}'")
            for key in ("gpu_count", "dataset_size", "epochs", "batch_size"):
                run[key] = int(run[key])
            parts = energy.energy_from_specs(run["hours"], run["cpu_tdp_w"], run["cpu_util"],
                                             run["ram_gb"], run["gpu_tdp_w"], run["gpu_count"],
                                             run["gpu_util"], run["pue"])
            measured = record.get("energy_kwh")
            if pd.notna(measured):
                # A measured total replaces the formula; the component split is then unknown.
                parts = {"energy_kwh": float(measured), "cpu_kwh": None, "gpu_kwh": None, "ram_kwh": None}
            run.update(parts)
            run["intensity"] = energy.GRID_INTENSITY[run["region"]]
            run["co2_kg"] = energy.co2_kg(run["energy_kwh"], run["intensity"])
            run["source"] = "imported" if pd.notna(measured) else "imported (estimated)"
        except (ValueError, TypeError) as error:
            raise ValueError(f"Row {number}: {error}") from None
        rows.append(run)
    for run in rows:
        storage.add_run(run, db_path)
    return len(rows)
