# Green AI: Carbon Footprint Estimator for ML Training

## Run it (Python 3.10+)
Windows: double-click `START.bat`. Or type the commands below.

    python -m venv .venv
    .venv\Scripts\activate            # Windows
    source .venv/bin/activate         # macOS / Linux
    pip install -r requirements.txt
    streamlit run app.py

Open http://localhost:8501. Click "Load demo data" to explore (demo runs are simulated).

    python examples/train_example.py  # tracks two real training runs into the history
    python -m pytest -q               # tests

Run it on the machine you train on, so hardware detection describes the right computer.

## Features
| Requirement | Where |
|---|---|
| Data collection | `estimator/tracker.py` (automatic), Estimate page (manual) |
| Automatic hardware detection | `estimator/hardware.py`, My hardware page |
| Your own dataset (CSV upload) and past-run import | `estimator/datasets.py`, My dataset page |
| Energy and CO2 | `estimator/energy.py` |
| Random Forest prediction | `estimator/predictor.py`, Predict page |
| Comparison | Compare page |
| Recommendations | `estimator/recommender.py` |
| History, CSV export, delete | `estimator/storage.py` (SQLite, `experiments.db`) |

## Using your own data
- **Train on my dataset:** upload a CSV, pick the column to predict, pick models. Classification or
  regression is chosen automatically (numeric target with over 20 values means regression).
- **Import past runs:** download the template, fill it in, upload it. Importing the same file
  twice creates duplicates.

## Method
    chip power (W) = TDP x (0.10 + 0.90 x utilisation)
    energy (kWh)   = (CPU + GPUs + RAM at 0.375 W/GB) x hours / 1000 x PUE
    CO2 (kg)       = energy x grid intensity (g/kWh) / 1000

The tracker uses NVIDIA's power sensor for the GPU when available.

## Limitations (state these in any report)
- CPU and RAM power are estimates, not measurements. CPU TDP is guessed from the CPU name.
- Disk, network, screen and cooling fans are not measured; PUE only approximates facility overhead.
- The tracker reads whole-machine load, so close other heavy programs.
- AMD and Intel GPUs are not auto-detected, and the tracker does not count them.
- The Random Forest starts on **simulated** data generated from the formula above. Its scores
  are not evidence of real-world accuracy. After 30 non-demo runs it retrains on your history.
  Manual and estimated-power runs also come from the formula; to validate for real, compare
  against a wall-socket power meter.
- Grid factors are annual averages. Most are Ember life-cycle values (2025 or latest year);
  "India (CEA)" is CO2 only. Their bases differ, so do not mix them in one comparison.
- Recommendation percentages marked "assumed" are rules of thumb, not measurements.

## Emission factor sources (checked December 2026)
- https://projetcelsius.com/en/ai/maps/electricity-carbon-intensity/ (compiles Ember data)
- https://senseible.earth/answers/cea-co2-baseline-database-version-22 (summary of CEA v22.0;
  verify against cea.nic.in before citing)
