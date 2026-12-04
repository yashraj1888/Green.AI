import time

import pytest

from estimator import energy, hardware, storage
from estimator.demo import load_demo
from estimator.predictor import FEATURES, CarbonPredictor, synthetic_runs
from estimator.recommender import recommend
from estimator.tracker import CarbonTracker


def test_energy_hand_calculation():
    # CPU 100 W full load 2 h = 0.2; GPU 2 x 200 W 2 h = 0.8; RAM 32 GB x 0.375 W x 2 h = 0.024
    r = energy.energy_from_specs(2, 100, 1.0, 32, 200, 2, 1.0, pue=1.5)
    assert r["energy_kwh"] == pytest.approx(1.024 * 1.5)
    assert energy.co2_kg(r["energy_kwh"], 670) == pytest.approx(1.536 * 0.67)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        energy.energy_from_specs(-1, 100, 1, 8)
    with pytest.raises(ValueError):
        energy.co2_kg(1, -5)


def test_hardware_detection():
    hw = hardware.detect()
    assert hw["cpu_cores"] >= 1 and hw["ram_gb"] > 0 and hw["cpu_tdp_w"] > 0
    assert hardware.gpu_tdp("NVIDIA GeForce RTX 4090") == 450
    assert hardware.gpu_tdp("NVIDIA GeForce RTX 4090 Laptop GPU") == 100


def test_tracker_saves_run(tmp_path):
    db = tmp_path / "t.db"
    with CarbonTracker("t", interval=0.05, db_path=db) as t:
        time.sleep(0.2)
    assert t.result["energy_kwh"] > 0
    assert len(storage.load_runs(db)) == 1


def test_tracker_keeps_failed_run(tmp_path):
    db = tmp_path / "t.db"
    with pytest.raises(RuntimeError):
        with CarbonTracker("boom", interval=0.05, db_path=db):
            raise RuntimeError("training crashed")
    assert storage.load_runs(db)["name"][0] == "boom (failed)"


def test_history_and_demo_not_counted_as_real(tmp_path):
    db = tmp_path / "t.db"
    load_demo(db)
    runs = storage.load_runs(db)
    assert len(runs) == 8
    model = CarbonPredictor().fit(runs)
    assert model.real_runs == 0
    storage.delete_runs(runs["id"], db)
    assert storage.load_runs(db).empty


def test_predictor_accuracy():
    model = CarbonPredictor().fit()
    assert model.metrics["r2_log"] > 0.9
    sample = synthetic_runs(1, seed=7).iloc[0]
    out = model.predict({f: sample[f] for f in FEATURES}, 670)
    assert out["low_kwh"] <= out["energy_kwh"] <= out["high_kwh"]
    print(model.metrics)


def test_recommendations(tmp_path):
    db = tmp_path / "t.db"
    load_demo(db)
    run = storage.load_runs(db).iloc[3].to_dict()
    tips = recommend(run)
    assert any("mixed-precision" in t["title"] for t in tips)
    assert all(0 <= t["saving_pct"] <= 100 for t in tips)
    assert tips == sorted(tips, key=lambda t: t["saving_kg"], reverse=True)
