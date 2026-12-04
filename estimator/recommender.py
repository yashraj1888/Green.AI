"""Rule-based recommendations with quantified savings where the physics allows it."""
from . import energy

CLEAN_REGIONS = ["France", "Sweden", "Norway"]


def recommend(run):
    """Return recommendations sorted by estimated CO2 saving (largest first).

    saving_pct values marked 'calculated' come from this run's own numbers; those marked
    'assumed' use a typical figure that you should confirm by measuring.
    """
    tips = []

    def add(title, detail, saving_pct, basis):
        tips.append({"title": title, "detail": detail, "saving_pct": saving_pct,
                     "saving_kg": run["co2_kg"] * saving_pct / 100, "basis": basis})

    gpus = run.get("gpu_count") or 0
    gpu_util = run.get("gpu_util") or 0
    cpu_util = run.get("cpu_util") or 0

    if run["intensity"] > 200:
        best = min(CLEAN_REGIONS, key=energy.GRID_INTENSITY.get)
        saving = (1 - energy.GRID_INTENSITY[best] / run["intensity"]) * 100
        add("Train in a lower-carbon region",
            f"Your grid is {run['intensity']:.0f} g/kWh. A cloud region in {best} is about "
            f"{energy.GRID_INTENSITY[best]} g/kWh. Check data-residency rules first.",
            saving, "calculated")
        add("Schedule jobs for cleaner hours",
            "Run long jobs when solar and wind supply is high (often midday). "
            "Check your grid operator's live mix.", 10, "assumed")
    if gpus and gpu_util < 0.6 and run.get("gpu_kwh"):   # needs the GPU energy split
        # Same work at 80% utilisation takes proportionally less time.
        new_power = energy.chip_power(run["gpu_tdp_w"], 0.8)
        old_power = energy.chip_power(run["gpu_tdp_w"], gpu_util)
        gpu_share = (run.get("gpu_kwh") or 0) * run.get("pue", 1) / max(run["energy_kwh"], 1e-12)
        time_ratio = max(gpu_util, 0.05) / 0.8
        saving = gpu_share * (1 - time_ratio * new_power / old_power) * 100
        add("Fix the GPU data bottleneck",
            f"Average GPU use was {gpu_util:.0%}. Add data-loader workers, pin memory, cache "
            "pre-processing and try a larger batch.", max(saving, 0), "calculated")
    if gpus > 1 and gpu_util < 0.5:
        add("Use fewer GPUs", f"{gpus} GPUs averaging {gpu_util:.0%} suggests the job does not "
            "scale that far. Try half as many.", 15, "assumed")
    if gpus and run.get("precision") == "fp32":
        add("Enable mixed-precision training",
            "Use torch.autocast or Keras mixed_float16. It usually shortens training on recent GPUs.",
            25, "assumed")
    if (run.get("epochs") or 0) > 20:
        add("Add early stopping",
            f"You ran {run['epochs']} epochs. Stop when validation loss stops improving.", 20, "assumed")
    if (run.get("parameters_m") or 0) > 10:
        add("Start from a pre-trained or smaller model",
            "Fine-tune with frozen layers or LoRA, or try a distilled architecture, "
            "before training this size from scratch.", 40, "assumed")
    if (run.get("dataset_size") or 0) > 500_000:
        add("Tune on a data subset",
            "Search hyperparameters on 10-20% of the data and train on the full set once.", 15, "assumed")
    if (run.get("pue") or 1) > 1.3:
        add("Move to a more efficient facility",
            f"PUE {run['pue']:.2f} means heavy cooling overhead. A site near 1.2 avoids much of it.",
            (1 - 1.2 / run["pue"]) * 100, "calculated")
    if not gpus and run.get("model_type") in ("CNN", "Transformer") and run.get("hours", 0) > 1:
        add("Consider a GPU for this model",
            "Deep networks often finish far faster on a GPU, using less total energy. "
            "Measure a short run on both.", 30, "assumed")
    if gpus and run.get("model_type") in ("Linear / Logistic", "Tree ensemble"):
        add("Try CPU-only for this model",
            "Small classical models often do not need a GPU. Compare one tracked run of each.",
            30, "assumed")
    if cpu_util < 0.25 and not gpus:
        add("Use idle CPU cores", "CPU use is low. Set n_jobs=-1 or increase worker threads "
            "so the job finishes sooner.", 15, "assumed")
    add("Track every run and drop wasted ones",
        "Smoke-test on a tiny sample, save checkpoints and use pruning (e.g. Optuna) so "
        "weak trials stop early.", 5, "assumed")
    return sorted(tips, key=lambda t: t["saving_kg"], reverse=True)
