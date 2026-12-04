"""Tracks a real scikit-learn training run.  Run from the project folder:
    python examples/train_example.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from estimator.tracker import CarbonTracker

X, y = make_classification(n_samples=40_000, n_features=30, random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

for trees in (50, 200):
    with CarbonTracker(f"forest-{trees}-trees", model_type="Tree ensemble", region="India",
                       dataset_size=len(X_train), parameters_m=0.5, epochs=1,
                       batch_size=len(X_train), interval=0.5) as tracker:
        model = RandomForestClassifier(n_estimators=trees, n_jobs=-1, random_state=0)
        model.fit(X_train, y_train)
        tracker.meta["accuracy"] = float(model.score(X_test, y_test))
    r = tracker.result
    print(f"{r['name']}: {r['hours'] * 3600:.1f}s  {r['energy_kwh']:.6f} kWh  "
          f"{r['co2_kg']:.6f} kg CO2e  accuracy {r['accuracy']:.3f}  [{r['source']}]")
