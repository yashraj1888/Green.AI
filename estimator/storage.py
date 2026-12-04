"""SQLite history of training experiments."""
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pandas as pd

COLUMNS = {
    "created_at": "TEXT", "name": "TEXT", "model_type": "TEXT", "region": "TEXT",
    "dataset_size": "INTEGER", "parameters_m": "REAL", "epochs": "INTEGER",
    "batch_size": "INTEGER", "precision": "TEXT", "accuracy": "REAL", "hours": "REAL",
    "cpu_name": "TEXT", "cpu_tdp_w": "REAL", "gpu_name": "TEXT", "gpu_count": "INTEGER",
    "gpu_tdp_w": "REAL", "ram_gb": "REAL", "cpu_util": "REAL", "gpu_util": "REAL",
    "pue": "REAL", "cpu_kwh": "REAL", "gpu_kwh": "REAL", "ram_kwh": "REAL",
    "energy_kwh": "REAL", "intensity": "REAL", "co2_kg": "REAL", "source": "TEXT",
}


def default_path():
    return Path(os.environ.get("CARBON_DB", Path(__file__).resolve().parents[1] / "experiments.db"))


def _connect(path):
    con = sqlite3.connect(path or default_path())
    cols = ", ".join(f'"{k}" {v}' for k, v in COLUMNS.items())
    con.execute(f"CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY AUTOINCREMENT, {cols})")
    return con


def add_run(run, path=None):
    row = {k: run.get(k) for k in COLUMNS}
    row["created_at"] = row["created_at"] or datetime.now().isoformat(timespec="seconds")
    names = ", ".join(f'"{k}"' for k in row)
    marks = ", ".join("?" * len(row))
    with closing(_connect(path)) as con, con:
        return con.execute(f"INSERT INTO runs ({names}) VALUES ({marks})", list(row.values())).lastrowid


def load_runs(path=None):
    with closing(_connect(path)) as con:
        return pd.read_sql("SELECT * FROM runs ORDER BY created_at, id", con)


def delete_runs(ids, path=None):
    with closing(_connect(path)) as con, con:
        con.executemany("DELETE FROM runs WHERE id = ?", [(int(i),) for i in ids])
