"""Green AI: carbon footprint estimator dashboard.  Run: streamlit run app.py"""
import math

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import streamlit as st

from estimator import energy, hardware, storage
from estimator.datasets import MODELS, TEMPLATE, import_runs, train_and_track
from estimator.demo import load_demo
from estimator.predictor import FEATURES, MIN_REAL_RUNS, MODEL_TYPES, CarbonPredictor
from estimator.recommender import recommend

st.set_page_config(page_title="Green AI Carbon Estimator", page_icon="🌱", layout="wide")
st.markdown("""<style>
[data-testid="stMetric"]{background:#fff;border:1px solid #d5e3da;border-radius:12px;padding:14px 16px}
.block-container{padding-top:3.5rem}
</style>""", unsafe_allow_html=True)

GREEN, TEAL, AMBER, GREY = "#15803d", "#0e7490", "#b45309", "#94a3b8"


@st.cache_data
def get_hardware():
    return hardware.detect()


@st.cache_resource(show_spinner="Training the Random Forest...")
def get_predictor(signature):
    return CarbonPredictor().fit(storage.load_runs())


def fmt(value, unit):
    return f"{value:,.4f} {unit}" if value < 1 else f"{value:,.2f} {unit}"


def chart(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=45, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#ffffff")
    st.plotly_chart(fig, width="stretch")


def show_tips(run, limit=5):
    for tip in recommend(run)[:limit]:
        with st.container(border=True):
            left, right = st.columns([4, 1])
            left.markdown(f"**{tip['title']}**  \n{tip['detail']}")
            right.metric(f"Up to ({tip['basis']})", f"{tip['saving_pct']:.0f}%",
                         help=f"About {tip['saving_kg']:.4f} kg CO2e on this run")
    st.caption("Savings overlap, so do not add them together. 'Assumed' figures are typical "
               "values: confirm them with a tracked before/after run.")


def training_inputs(key):
    """Form fields shared by the estimator and predictor pages."""
    hw = get_hardware()
    st.subheader("Training job")
    a, b, c = st.columns(3)
    name = a.text_input("Experiment name", "my-experiment", key=f"{key}name")
    model_type = b.selectbox("Model type", MODEL_TYPES, index=3, key=f"{key}type")
    precision = c.selectbox("Precision", ["fp32", "mixed"], key=f"{key}prec")
    dataset = a.number_input("Dataset size (samples)", 1, 10**10, 50_000, key=f"{key}data")
    params = b.number_input("Parameters (millions)", 0.0, 1e6, 5.0, key=f"{key}par")
    epochs = c.number_input("Epochs", 1, 100_000, 20, key=f"{key}ep")
    batch = a.number_input("Batch size", 1, 100_000, 64, key=f"{key}bs")
    hours = b.number_input("Training time (hours)", 0.01, 10_000.0, 2.0, key=f"{key}hrs")
    accuracy = c.number_input("Accuracy (0-1, optional)", 0.0, 1.0, None, key=f"{key}acc")

    st.subheader("Hardware and location")
    st.caption("Pre-filled from this computer. Edit if you train somewhere else (cloud, Colab).")
    a, b, c = st.columns(3)
    cpu_tdp = a.number_input("CPU TDP (W)", 1.0, 1000.0, float(hw["cpu_tdp_w"]), key=f"{key}ct")
    cpu_util = b.slider("Average CPU use %", 0, 100, 50, key=f"{key}cu") / 100
    ram = c.number_input("RAM (GB)", 1.0, 4096.0, float(hw["ram_gb"]), key=f"{key}ram")
    gpu_count = a.number_input("Number of GPUs", 0, 64, hw["gpu_count"], key=f"{key}gc")
    gpu_tdp = b.number_input("TDP per GPU (W)", 0.0, 1500.0, float(hw["gpu_tdp_w"] or 170),
                             key=f"{key}gt")
    gpu_util = c.slider("Average GPU use %", 0, 100, 70, key=f"{key}gu") / 100
    region = a.selectbox("Electricity grid", list(energy.GRID_INTENSITY), key=f"{key}reg")
    site = b.selectbox("Where it runs", list(energy.DEFAULT_PUE), key=f"{key}site")
    price = c.number_input("Electricity price per kWh (optional)", 0.0, 1000.0, 8.0, key=f"{key}price",
                           help="In your own currency; 8 is a placeholder, check your bill.")
    return {
        "name": name, "model_type": model_type, "precision": precision, "dataset_size": int(dataset),
        "parameters_m": params, "epochs": int(epochs), "batch_size": int(batch), "hours": hours,
        "accuracy": accuracy, "cpu_name": hw["cpu_name"], "cpu_tdp_w": cpu_tdp, "cpu_util": cpu_util,
        "ram_gb": ram, "gpu_count": int(gpu_count), "gpu_tdp_w": gpu_tdp if gpu_count else 0.0,
        "gpu_util": gpu_util if gpu_count else 0.0,
        "gpu_name": hw["gpu_name"] if gpu_count else "None", "region": region,
        "pue": energy.DEFAULT_PUE[site], "intensity": energy.GRID_INTENSITY[region],
    }, price


def overview(runs):
    st.title("Overview")
    if runs.empty:
        st.info("No experiments yet. Estimate or track a run, or load clearly labelled demo data.")
        if st.button("Load demo data", type="primary"):
            load_demo()
            st.rerun()
        return
    if (runs["source"] == "demo").any():
        st.warning("Includes simulated [demo] runs. Remove them on the History page.")
    top = runs.loc[runs["co2_kg"].idxmax()]
    a, b, c, d = st.columns(4)
    a.metric("Experiments", len(runs))
    b.metric("Energy (kWh)", fmt(runs["energy_kwh"].sum(), ""))
    c.metric("Emissions (kg CO2e)", fmt(runs["co2_kg"].sum(), ""))
    d.metric("Highest run (kg CO2e)", fmt(top["co2_kg"], ""), help=top["name"])

    left, right = st.columns([3, 2])
    with left:
        trend = runs.assign(total=runs["co2_kg"].cumsum(), order=range(1, len(runs) + 1))
        fig = px.line(trend, x="order", y="total", markers=True, hover_name="name",
                      title="Cumulative emissions (kg CO2e)",
                      labels={"order": "Experiment number", "total": "kg CO2e"})
        fig.update_traces(line_color=GREEN)
        chart(fig)
    with right:
        parts = runs[["cpu_kwh", "gpu_kwh", "ram_kwh"]].sum()
        fig = go.Figure(go.Pie(labels=["CPU", "GPU", "RAM"], values=parts, hole=0.6,
                               marker_colors=[TEAL, GREEN, AMBER]))
        fig.update_layout(title="Energy by component (before facility overhead)")
        chart(fig)

    st.subheader("High-energy runs")
    limit = runs["energy_kwh"].quantile(0.75)
    high = runs[runs["energy_kwh"] >= limit].sort_values("energy_kwh", ascending=False)
    st.caption(f"Top quarter of your runs (at least {limit:.3f} kWh).")
    st.dataframe(high[["name", "model_type", "hours", "energy_kwh", "co2_kg"]],
                 hide_index=True, width="stretch")
    st.subheader("Equivalent of your total emissions (approximate)")
    for col, (label, value) in zip(st.columns(3), energy.equivalents(runs["co2_kg"].sum()).items()):
        col.metric(label, f"{value:,.2f}")


def system_page():
    st.title("Your hardware")
    st.caption("Detected automatically on the computer running this dashboard.")
    if st.button("Re-scan"):
        get_hardware.clear()
        st.rerun()
    hw = get_hardware()
    a, b, c = st.columns(3)
    a.metric("CPU cores (logical)", hw["cpu_cores"])
    b.metric("RAM", f"{hw['ram_gb']} GB")
    c.metric("NVIDIA / Apple GPUs", hw["gpu_count"])
    st.markdown(f"**Operating system:** {hw['os']}  \n**CPU:** {hw['cpu_name']}  \n"
                f"**Estimated CPU TDP:** {hw['cpu_tdp_w']} W (check your CPU's spec sheet)")
    if hw["gpus"]:
        st.dataframe(hw["gpus"], hide_index=True, width="stretch")
    else:
        st.info("No NVIDIA or Apple Silicon GPU detected. AMD and Intel GPUs are not auto-detected; "
                "enter their TDP by hand on the Estimate page.")
    st.subheader("Track a real training run")
    st.code('''from estimator.tracker import CarbonTracker

with CarbonTracker("my-model-v1", model_type="CNN", region="India",
                   dataset_size=50000, parameters_m=5, epochs=20, batch_size=64) as t:
    model.fit(X_train, y_train)      # your training code

print(t.result["energy_kwh"], t.result["co2_kg"])''', language="python")


def dataset_page():
    st.title("My dataset")
    train_tab, import_tab = st.tabs(["Train on my dataset", "Import past training runs"])
    with train_tab:
        st.caption("Upload a CSV with a header row. Models train on this computer while energy is measured.")
        upload = st.file_uploader("Dataset (CSV)", type="csv", key="dataset")
        if upload:
            try:
                df = pd.read_csv(upload)
            except (ValueError, UnicodeDecodeError) as error:
                st.error(f"Could not read that CSV: {error}")
                df = None
            if df is not None:
                st.write(f"{len(df):,} rows, {df.shape[1]} columns")
                st.dataframe(df.head(10), hide_index=True, width="stretch")
                a, b = st.columns(2)
                target = a.selectbox("Column to predict", df.columns, index=len(df.columns) - 1)
                region = b.selectbox("Electricity grid", list(energy.GRID_INTENSITY))
                models = st.multiselect("Models to compare", list(MODELS), default=list(MODELS)[:3])
                if st.button("Train and measure", type="primary", disabled=not models):
                    try:
                        with st.spinner("Training..."):
                            table, task, ignored = train_and_track(
                                df, target, models, region, upload.name.rsplit(".", 1)[0])
                    except (ValueError, MemoryError) as error:
                        st.error(str(error))
                    else:
                        metric = "accuracy" if task == "classification" else "R²"
                        st.success(f"Done ({task}). Runs are saved to history.")
                        st.dataframe(table.rename(columns={"score": metric}), hide_index=True,
                                     width="stretch", column_config={
                                         "energy_kwh": st.column_config.NumberColumn(format="%.8f"),
                                         "co2_kg": st.column_config.NumberColumn(format="%.8f")})
                        best = table[table["score"] >= table["score"].max() - 0.01]
                        pick = best.loc[best["energy_kwh"].idxmin()]
                        st.info(f"Greenest choice within 0.01 of the best {metric}: **{pick['model']}**")
                        if ignored:
                            st.caption(f"Ignored columns (text or empty): {', '.join(map(str, ignored))}")
                        if table["seconds"].min() < 5:
                            st.caption("Runs under a few seconds give rough readings. Use more data "
                                       "for a reliable comparison.")
    with import_tab:
        st.caption("Only name and hours are required. cpu_util and gpu_util run from 0 to 1. "
                   "Fill energy_kwh if you measured it; otherwise it is calculated.")
        st.download_button("Download CSV template", TEMPLATE.to_csv(index=False),
                           "runs_template.csv", "text/csv")
        upload = st.file_uploader("Training runs (CSV)", type="csv", key="runs")
        if upload and st.button("Import runs", type="primary"):
            try:
                count = import_runs(pd.read_csv(upload))
            except (ValueError, UnicodeDecodeError) as error:
                st.error(str(error))
            else:
                st.success(f"Imported {count} runs.")


def estimate_page():
    st.title("Estimate and record")
    run, price = training_inputs("e")
    parts = energy.energy_from_specs(run["hours"], run["cpu_tdp_w"], run["cpu_util"], run["ram_gb"],
                                     run["gpu_tdp_w"], run["gpu_count"], run["gpu_util"], run["pue"])
    run.update(parts, co2_kg=energy.co2_kg(parts["energy_kwh"], run["intensity"]), source="manual")
    st.subheader("Result")
    a, b, c = st.columns(3)
    a.metric("Energy", fmt(run["energy_kwh"], "kWh"))
    b.metric("Emissions (kg CO2e)", fmt(run["co2_kg"], ""))
    c.metric("Electricity cost", f"{run['energy_kwh'] * price:,.2f}")
    st.caption(f"{run['region']}: {run['intensity']} g/kWh, PUE {run['pue']}.")
    if st.button("Save to history", type="primary"):
        storage.add_run(run)
        st.success(f"Saved '{run['name']}'.")
    st.subheader("How to reduce it")
    show_tips(run)


def predict_page(runs):
    st.title("Predict before you train")
    real = runs[runs["source"] != "demo"] if not runs.empty else runs
    model = get_predictor((len(real), float(real["energy_kwh"].sum()) if len(real) else 0.0))
    m = model.metrics
    st.caption(f"Random Forest trained on {model.data_source}.")
    if model.real_runs < MIN_REAL_RUNS:
        st.warning(f"These scores show how well the forest reproduces simulated data, not real-world "
                   f"accuracy. It switches to your own runs at {MIN_REAL_RUNS} "
                   f"(you have {model.real_runs}).")
    a, b, c, d = st.columns(4)
    a.metric("R² (test, log scale)", f"{m['r2_log']:.3f}")
    b.metric("R² (5-fold CV, log)", f"{m['cv_r2_log']:.3f}")
    c.metric("Median error", f"{m['median_error_pct']:.1f}%")
    d.metric("Mean abs. error", f"{m['mae_kwh']:.3f} kWh")

    run, _ = training_inputs("p")
    st.caption("Training time here is your planned or expected duration.")
    pred = model.predict({f: run[f] for f in FEATURES}, run["intensity"])
    st.subheader("Prediction")
    a, b, c = st.columns(3)
    a.metric("Predicted energy", fmt(pred["energy_kwh"], "kWh"))
    b.metric("Predicted kg CO2e", fmt(pred["co2_kg"], ""))
    c.metric("Spread across trees (10-90%)", f"{pred['low_kwh']:.3f} to {pred['high_kwh']:.3f} kWh")

    left, right = st.columns(2)
    with left:
        fig = px.scatter(model.test_points, x="actual_kwh", y="predicted_kwh", log_x=True, log_y=True,
                         title="Test set: actual vs predicted (kWh)",
                         labels={"actual_kwh": "Actual", "predicted_kwh": "Predicted"})
        fig.update_traces(marker=dict(color=GREEN, size=5, opacity=0.5))
        chart(fig)
    with right:
        fig = px.bar(model.importance.tail(8), orientation="h", title="What drives energy use")
        fig.update_traces(marker_color=TEAL)
        fig.update_layout(showlegend=False, xaxis_title="Importance", yaxis_title="")
        chart(fig)


def compare_page(runs):
    st.title("Compare experiments")
    if len(runs) < 2:
        st.info("Record at least two experiments to compare them.")
        return
    labels = {int(r.id): f"#{r.id}  {r.name_}" for r in runs.rename(columns={"name": "name_"}).itertuples()}
    chosen = st.multiselect("Experiments", list(labels), default=list(labels)[-6:], format_func=labels.get)
    if len(chosen) < 2:
        st.info("Select two or more.")
        return
    sel = runs[runs["id"].isin(chosen)].copy()
    sel["label"] = sel["id"].map(labels)
    sel = sel.sort_values("co2_kg")
    best, worst = sel.iloc[0], sel.iloc[-1]
    ratio = worst["co2_kg"] / max(best["co2_kg"], 1e-12)
    st.success(f"Lowest emissions: **{best['name']}**, {ratio:,.1f}× less than **{worst['name']}**. "
               "Compare accuracy too, and only compare models solving the same task.")
    left, right = st.columns(2)
    for col, field, title, colour in ((left, "energy_kwh", "Energy (kWh)", TEAL),
                                      (right, "co2_kg", "Emissions (kg CO2e)", GREEN)):
        with col:
            fig = px.bar(sel, x=field, y="label", orientation="h", title=title)
            fig.update_traces(marker_color=colour)
            fig.update_layout(xaxis_title="", yaxis_title="")
            chart(fig)
    scored = sel.dropna(subset=["accuracy"])
    if len(scored):
        fig = px.scatter(scored, x="co2_kg", y="accuracy", text="name", log_x=True,
                         title="Accuracy vs emissions (top-left is better)",
                         labels={"co2_kg": "kg CO2e (log)", "accuracy": "Accuracy"})
        fig.update_traces(marker=dict(color=GREEN, size=11), textposition="top center", cliponaxis=False)
        pad = 0.5
        low, high = scored["co2_kg"].clip(lower=1e-9).agg(["min", "max"])
        fig.update_xaxes(range=[math.log10(low) - pad, math.log10(high) + pad])
        chart(fig, 430)
    st.dataframe(sel[["name", "model_type", "precision", "hours", "energy_kwh", "co2_kg", "accuracy",
                      "region", "source"]], hide_index=True, width="stretch")


def advice_page(runs):
    st.title("Recommendations")
    if runs.empty:
        st.info("Record an experiment first.")
        return
    ordered = runs.sort_values("co2_kg", ascending=False)
    labels = {int(i): f"#{i}  {n}  ({c:.3f} kg CO2e)" for i, n, c in
              zip(ordered["id"], ordered["name"], ordered["co2_kg"])}
    pick = st.selectbox("Experiment (highest emitters first)", list(labels), format_func=labels.get)
    run = ordered[ordered["id"] == pick].iloc[0].to_dict()
    run = {k: (None if v != v else v) for k, v in run.items()}    # NaN -> None
    show_tips(run, limit=10)


def history_page(runs):
    st.title("History")
    if runs.empty:
        st.info("Nothing recorded yet.")
        return
    query = st.text_input("Filter by name")
    view = runs[runs["name"].str.contains(query, case=False, regex=False)] if query else runs
    view = view.iloc[::-1]
    st.dataframe(view, hide_index=True, width="stretch")
    st.download_button("Download CSV", view.to_csv(index=False), "carbon_history.csv", "text/csv")
    ids = st.multiselect("Select run IDs to delete", view["id"].tolist())
    if st.button("Delete selected", disabled=not ids):
        storage.delete_runs(ids)
        st.rerun()
    demo_ids = runs.loc[runs["source"] == "demo", "id"].tolist()
    if demo_ids and st.button("Remove all demo data"):
        storage.delete_runs(demo_ids)
        st.rerun()


history = storage.load_runs()
PAGES = {
    "Overview": lambda: overview(history), "My hardware": system_page,
    "My dataset": dataset_page,
    "Estimate": estimate_page, "Predict": lambda: predict_page(history),
    "Compare": lambda: compare_page(history), "Recommendations": lambda: advice_page(history),
    "History": lambda: history_page(history),
}
st.sidebar.title("🌱 Green AI")
st.sidebar.caption("Carbon footprint estimator for ML training")
PAGES[st.sidebar.radio("Page", list(PAGES), label_visibility="collapsed")]()
