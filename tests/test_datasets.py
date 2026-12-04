import numpy as np
import pandas as pd
import pytest

from estimator import storage
from estimator.datasets import TEMPLATE, import_runs, train_and_track


def frame(n=200):
    rng = np.random.default_rng(0)
    x = rng.normal(size=n)
    return pd.DataFrame({"x": x, "city": rng.choice(["a", "b", None], n),
                         "label": np.where(x > 0, "yes", "no"), "value": x * 3})


@pytest.mark.parametrize("target,task", [("label", "classification"), ("value", "regression")])
def test_train_on_uploaded_data(tmp_path, target, task):
    db = tmp_path / "d.db"
    table, found, _ = train_and_track(frame(), target, ["Linear / Logistic", "Random forest"],
                                      "India", db_path=db)
    assert found == task and len(table) == 2 and len(storage.load_runs(db)) == 2


def test_too_small(tmp_path):
    with pytest.raises(ValueError):
        train_and_track(frame(5), "label", ["Random forest"], "India", db_path=tmp_path / "d.db")


def test_import(tmp_path):
    db = tmp_path / "d.db"
    assert import_runs(TEMPLATE, db) == 1
    assert import_runs(pd.DataFrame({"name": ["m"], "hours": [1], "energy_kwh": [2.0]}), db) == 1
    runs = storage.load_runs(db)
    assert set(runs["source"]) == {"imported", "imported (estimated)"}
    assert runs.loc[runs["name"] == "m", "co2_kg"].iloc[0] == pytest.approx(1.34)


def test_bad_import_saves_nothing(tmp_path):
    db = tmp_path / "d.db"
    with pytest.raises(ValueError, match="Row 3"):
        import_runs(pd.DataFrame({"name": ["a", "b"], "hours": [1, -1]}), db)
    assert storage.load_runs(db).empty
