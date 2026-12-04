"""Clearly labelled simulated history, so the dashboard can be explored straight away."""
from datetime import datetime, timedelta

from . import energy, storage

# name, type, dataset, params(M), epochs, batch, precision, accuracy, hours, gpu_util, gpus
DEMO = [
    ("Logistic baseline", "Linear / Logistic", 50_000, 0.01, 1, 256, "fp32", 0.842, 0.05, 0.0, 0),
    ("Random forest", "Tree ensemble", 50_000, 0.5, 1, 256, "fp32", 0.881, 0.2, 0.0, 0),
    ("MLP v1", "MLP", 60_000, 1.2, 30, 64, "fp32", 0.893, 0.8, 0.35, 1),
    ("ResNet-50 from scratch", "CNN", 600_000, 25.6, 90, 64, "fp32", 0.921, 14, 0.45, 1),
    ("ResNet-50 mixed precision", "CNN", 600_000, 25.6, 60, 128, "mixed", 0.923, 7, 0.78, 1),
    ("MobileNet fine-tune", "CNN", 600_000, 3.5, 15, 128, "mixed", 0.917, 1.6, 0.82, 1),
    ("BERT full fine-tune", "Transformer", 120_000, 110, 5, 32, "fp32", 0.941, 5, 0.7, 1),
    ("DistilBERT LoRA", "Transformer", 120_000, 66, 4, 32, "mixed", 0.934, 1.4, 0.75, 1),
]


def load_demo(path=None):
    start = datetime.now() - timedelta(days=len(DEMO) * 3)
    for i, (name, kind, size, params, epochs, batch, prec, acc, hours, gpu_u, gpus) in enumerate(DEMO):
        parts = energy.energy_from_specs(hours, 65, 0.5, 32, 170 if gpus else 0, gpus, gpu_u, 1.0)
        storage.add_run({
            "created_at": (start + timedelta(days=i * 3)).isoformat(timespec="seconds"),
            "name": f"[demo] {name}", "model_type": kind, "region": "India", "dataset_size": size,
            "parameters_m": params, "epochs": epochs, "batch_size": batch, "precision": prec,
            "accuracy": acc, "hours": hours, "cpu_name": "Demo CPU", "cpu_tdp_w": 65,
            "gpu_name": "RTX 3060" if gpus else "None", "gpu_count": gpus,
            "gpu_tdp_w": 170 if gpus else 0, "ram_gb": 32, "cpu_util": 0.5, "gpu_util": gpu_u,
            "pue": 1.0, **parts, "intensity": energy.GRID_INTENSITY["India"],
            "co2_kg": energy.co2_kg(parts["energy_kwh"], energy.GRID_INTENSITY["India"]),
            "source": "demo",
        }, path)
