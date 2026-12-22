import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Corrosion Intelligence Hub", page_icon="🛡️", layout="wide")
FEATURES = ["pH", "Chloride (ppm)", "Iron (ppm)"]
DAY = "Time (Day)"
TARGET = "Corrosion rate (mm/year)"
MODEL_PATH = "final_random_forest_corrosion_model.joblib"
DATA_PATH = r"H:\downloads_D\ZAIAM CORROSION\FYDP_corrosion_future_input_Day1971-2970.xlsx"
ALARM_DEFAULT = 0.125
WARNING_FRACTION_DEFAULT = 0.85
START_WALL_DEFAULT = 10.0
MIN_WALL_DEFAULT = 6.0
COLORS = {"NORMAL": "#159B78", "WARNING": "#E6A23C", "ALARM": "#E05252"}
FEATURE_COLORS = {"pH": "#3B82F6", "Chloride (ppm)": "#E59A36", "Iron (ppm)": "#8B70D6"}

st.markdown("""<style>
.block-container{padding-top:1.35rem;max-width:1600px}
[data-testid="stMetric"]{background:rgba(120,140,160,.07);border:1px solid rgba(128,145,165,.22);padding:13px 16px;border-radius:14px}
.hero{padding:25px 30px;border-radius:18px;background:linear-gradient(115deg,#12243a,#1e5570);color:#fff;margin-bottom:18px}
.hero h1{color:white;margin:0;font-size:2.05rem}.hero p{color:#d4e5ef;margin:6px 0 0}
.status{padding:14px 18px;border-radius:12px;color:white;font-weight:700;margin:8px 0 14px}
.small-note{font-size:.85rem;opacity:.78}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def load_model(path):
    model = joblib.load(path)
    try:
        model.set_params(n_jobs=1)
    except Exception:
        pass
    return model

@st.cache_data
def load_data(path):
    book = pd.ExcelFile(path)
    sheet = "Corrosion Dataset" if "Corrosion Dataset" in book.sheet_names else book.sheet_names[0]
    frame = book.parse(sheet)
    labels = book.parse("Labels") if "Labels" in book.sheet_names else None
    return frame, labels

try:
    model = load_model(MODEL_PATH)
    source_df, labels_df = load_data(DATA_PATH)
    missing = [c for c in [DAY, TARGET] + FEATURES if c not in source_df.columns]
    if missing:
        raise ValueError(f"Missing required Excel columns: {missing}")
    source_df = source_df.sort_values(DAY).reset_index(drop=True)
    if source_df.empty:
        raise ValueError("The input dataset contains no records.")
except Exception as exc:
    st.error(f"Could not initialize the dashboard: {exc}")
    st.info("Place the trained .joblib model and Excel input file beside this Python file, or update MODEL_PATH and DATA_PATH at the top of the script.")
    st.stop()

# -----------------------------------------------------------------------------
# Session state and prediction helpers
# -----------------------------------------------------------------------------
for key, default in {
    "results": pd.DataFrame(), "running": False, "next_index": 0,
    "next_due": 0.0, "run_length": 30, "run_threshold": ALARM_DEFAULT,
    "run_warning_fraction": WARNING_FRACTION_DEFAULT, "last_notified_day": None,
    "run_complete": False,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

baseline = source_df[FEATURES].median()

def status_of(rate, threshold, warning_fraction):
    if rate >= threshold:
        return "ALARM"
    if rate >= threshold * warning_fraction:
        return "WARNING"
    return "NORMAL"

def predict_one(row):
    x = row[FEATURES].astype(float)
    prediction = float(model.predict(x)[0])
    if hasattr(model, "estimators_"):
        tree_values = np.array([tree.predict(x.to_numpy())[0] for tree in model.estimators_], dtype=float)
        lower, upper = np.percentile(tree_values, [5, 95])
    else:
        lower = upper = prediction
    effects = {}
    for feature in FEATURES:
        changed = x.copy()
        changed[feature] = baseline[feature]
        effects[feature] = prediction - float(model.predict(changed)[0])
    driver = max(effects, key=effects.get)
    if effects[driver] < 0.003:
        driver = "No strong single-feature signal"
    elif x[driver].iloc[0] > baseline[driver]:
        driver = f"Higher {driver}"
    else:
        driver = f"Lower {driver}"
    return prediction, float(lower), float(upper), effects, driver

def build_record(index):
    row = source_df.iloc[index]
    pred, lower, upper, effects, driver = predict_one(source_df.iloc[[index]])
    threshold = st.session_state.run_threshold
    warning_fraction = st.session_state.run_warning_fraction
    record = {DAY: int(row[DAY]), **{f: float(row[f]) for f in FEATURES},
              "Actual": float(row[TARGET]), "Predicted": pred, "Lower": lower,
              "Upper": upper, "Status": status_of(pred, threshold, warning_fraction),
              "Driver": driver}
    for feature, effect in effects.items():
        record[f"Effect: {feature}"] = float(effect)
    return record

def result_frame():
    result = st.session_state.results.copy()
    if result.empty:
        return result
    result["Error"] = result["Predicted"] - result["Actual"]
    result["Absolute error"] = result["Error"].abs()
    result["Cumulative predicted loss (mm)"] = (result["Predicted"] / 365.0).cumsum()
    result["Cumulative actual loss (mm)"] = (result["Actual"] / 365.0).cumsum()
    return result

def make_chart(fig, height=390):
    fig.update_layout(template="plotly_white", hovermode="x unified", height=height,
                      margin=dict(l=15, r=15, t=55, b=15), legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, use_container_width=True)

def plot_live_forecast(res, threshold, warning_threshold):
    fig = go.Figure()
    if len(res):
        fig.add_trace(go.Scatter(x=res[DAY], y=res["Upper"], mode="lines", line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=res[DAY], y=res["Lower"], mode="lines", line=dict(width=0),
                                 fill="tonexty", fillcolor="rgba(230,82,82,.12)",
                                 name="Tree spread (5–95%)"))
        fig.add_trace(go.Scatter(x=res[DAY], y=res["Actual"], name="Actual", mode="lines+markers",
                                 line=dict(color="#315A7D", width=2), marker=dict(size=5)))
        fig.add_trace(go.Scatter(x=res[DAY], y=res["Predicted"], name="Predicted", mode="lines+markers",
                                 line=dict(color="#D94B4B", width=2), marker=dict(size=6)))
        for state in ["WARNING", "ALARM"]:
            part = res[res.Status == state]
            if not part.empty:
                fig.add_trace(go.Scatter(x=part[DAY], y=part["Predicted"], mode="markers",
                    name=f"{state} days", marker=dict(color=COLORS[state], size=11, symbol="diamond",
                    line=dict(color="white", width=1)), customdata=part[["Driver"]],
                    hovertemplate="Day %{x}<br>Rate %{y:.5f}<br>Driver %{customdata[0]}<extra></extra>"))
    fig.add_hline(y=warning_threshold, line_dash="dot", line_color="#E6A23C", annotation_text="Warning")
    fig.add_hline(y=threshold, line_dash="dash", line_color="#D94B4B", annotation_text="Alarm")
    fig.update_layout(title="Live corrosion forecast", xaxis_title="Time (Day)", yaxis_title="Corrosion rate (mm/year)")
    make_chart(fig, 440)

def feature_chart(res, feature):
    fig = go.Figure()
    for state in ["NORMAL", "WARNING", "ALARM"]:
        part = res[res.Status == state]
        if part.empty:
            continue
        fig.add_trace(go.Scatter(x=part[feature], y=part["Predicted"], mode="markers",
            name=f"Predicted · {state}", marker=dict(color=COLORS[state], size=9, opacity=.85),
            customdata=part[[DAY, "Actual"]],
            hovertemplate=f"{feature}: %{{x}}<br>Predicted: %{{y:.5f}}<br>Actual: %{{customdata[1]:.5f}}<br>Day: %{{customdata[0]}}<extra></extra>"))
    fig.add_trace(go.Scatter(x=res[feature], y=res["Actual"], mode="markers", name="Actual rate",
                             marker=dict(color="#263B50", size=6, symbol="circle-open"),
                             customdata=res[[DAY]], hovertemplate=f"{feature}: %{{x}}<br>Actual: %{{y:.5f}}<br>Day: %{{customdata[0]}}<extra></extra>"))
    fig.update_layout(title=f"{feature} vs corrosion rate", xaxis_title=feature,
                      yaxis_title="Corrosion rate (mm/year)")
    make_chart(fig, 350)

# -----------------------------------------------------------------------------
# Header and run controls
# -----------------------------------------------------------------------------
st.markdown('<div class="hero"><h1>🛡️ Corrosion Intelligence Hub</h1><p>Live forecasting · Risk alerts · Equipment life monitoring · Model explainability</p></div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Forecast controls")
    requested_days = st.number_input("Number of days to predict", min_value=1, max_value=len(source_df),
                                     value=min(30, len(source_df)), step=1)
    threshold_input = st.number_input("Alarm threshold (mm/year)", min_value=0.0001,
                                      value=float(st.session_state.run_threshold), step=0.005, format="%.4f")
    warning_pct = st.slider("Warning level (% of alarm)", 50, 99,
                            int(st.session_state.run_warning_fraction * 100))
    st.divider()
    wall = st.number_input("Starting wall thickness (mm)", min_value=0.1, value=START_WALL_DEFAULT, step=0.1)
    minimum = st.number_input("Minimum allowable thickness (mm)", min_value=0.0, value=MIN_WALL_DEFAULT, step=0.1)
    st.caption("Wall thickness and risk thresholds are assumptions. Replace them with approved engineering values.")
    st.divider()
    st.caption("Live interval: randomly 2–4 seconds per day.")
    start_col, stop_col = st.columns(2)
    start_clicked = start_col.button("▶ Start", type="primary", use_container_width=True, disabled=st.session_state.running)
    stop_clicked = stop_col.button("■ Stop", use_container_width=True, disabled=not st.session_state.running)
    reset_clicked = st.button("↺ Reset forecast", use_container_width=True)

if minimum >= wall:
    st.error("Minimum allowable thickness must be lower than starting wall thickness.")
    st.stop()

if start_clicked:
    st.session_state.results = pd.DataFrame()
    st.session_state.next_index = 0
    st.session_state.run_length = int(requested_days)
    st.session_state.run_threshold = float(threshold_input)
    st.session_state.run_warning_fraction = warning_pct / 100.0
    st.session_state.last_notified_day = None
    st.session_state.run_complete = False
    st.session_state.running = True
    st.session_state.next_due = time.time() + random.uniform(2.0, 4.0)
    st.rerun()
if stop_clicked:
    st.session_state.running = False
    st.info("Forecast paused. All completed predictions have been retained.")
if reset_clicked:
    st.session_state.results = pd.DataFrame()
    st.session_state.next_index = 0
    st.session_state.running = False
    st.session_state.run_complete = False
    st.session_state.last_notified_day = None
    st.rerun()

# -----------------------------------------------------------------------------
# Live stepper: fragment reruns allow Stop to be clicked during the 2–4 s wait.
# -----------------------------------------------------------------------------
@st.fragment(run_every="250ms")
def live_monitor():
    res = result_frame()
    threshold = st.session_state.run_threshold
    warning_threshold = threshold * st.session_state.run_warning_fraction

    if st.session_state.running and st.session_state.next_index < st.session_state.run_length:
        now = time.time()
        if now >= st.session_state.next_due:
            idx = st.session_state.next_index
            record = build_record(idx)
            st.session_state.results = pd.concat([st.session_state.results, pd.DataFrame([record])], ignore_index=True)
            st.session_state.next_index += 1
            st.session_state.next_due = time.time() + random.uniform(2.0, 4.0)
            res = result_frame()
            if record["Status"] == "ALARM" and st.session_state.last_notified_day != record[DAY]:
                st.session_state.last_notified_day = record[DAY]
                st.toast(f"🚨 ALARM · Day {record[DAY]} · {record['Predicted']:.5f} mm/year", icon="🚨")
                st.error(f"ALARM DETECTED — Day {record[DAY]}: predicted corrosion rate {record['Predicted']:.5f} mm/year. Main model driver: {record['Driver']}.")
            elif record["Status"] == "WARNING":
                st.toast(f"⚠️ Warning on Day {record[DAY]} · {record['Predicted']:.5f} mm/year", icon="⚠️")
            if st.session_state.next_index >= st.session_state.run_length:
                st.session_state.running = False
                st.session_state.run_complete = True
                st.success(f"Forecast complete: {len(res)} days evaluated.")
        elif st.session_state.running:
            remaining = max(0.0, st.session_state.next_due - now)
            st.caption(f"Next daily prediction in approximately {remaining:.1f} seconds…")

    res = result_frame()
    if res.empty:
        st.info("Choose the forecast horizon in the sidebar and press **Start**. The first prediction will appear after 2–4 seconds.")
        return

    threshold = st.session_state.run_threshold
    warning_threshold = threshold * st.session_state.run_warning_fraction
    completed = len(res)
    total = st.session_state.run_length
    st.progress(min(completed / max(total, 1), 1.0), text=f"{completed} of {total} days predicted")
    last = res.iloc[-1]
    state = last["Status"]
    st.markdown(f'<div class="status" style="background:{COLORS[state]}">{state} · Day {int(last[DAY])} · {last["Predicted"]:.5f} mm/year · Main driver: {last["Driver"]}</div>', unsafe_allow_html=True)

    normal_count = int((res.Status == "NORMAL").sum())
    warning_count = int((res.Status == "WARNING").sum())
    alarm_count = int((res.Status == "ALARM").sum())
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Days predicted", f"{completed}/{total}")
    m2.metric("Normal days", normal_count)
    m3.metric("Warning days", warning_count)
    m4.metric("Alarm days", alarm_count)
    m5.metric("Latest prediction", f"{last['Predicted']:.5f}", "mm/year")

    st.subheader("Live forecast graph")
    plot_live_forecast(res, threshold, warning_threshold)

    st.subheader("Individual parameter relationships")
    st.caption("Each chart is a separate view of the observed input and the model's predicted corrosion rate. Colour indicates the predicted risk category.")
    p1, p2, p3 = st.tabs(["pH vs corrosion", "Chloride vs corrosion", "Iron vs corrosion"])
    with p1:
        feature_chart(res, "pH")
    with p2:
        feature_chart(res, "Chloride (ppm)")
    with p3:
        feature_chart(res, "Iron (ppm)")

    # Equipment life estimate: cumulative rate integration across elapsed records.
    pred_loss = float(res["Cumulative predicted loss (mm)"].iloc[-1])
    actual_loss = float(res["Cumulative actual loss (mm)"].iloc[-1])
    wall_left = wall - pred_loss
    average_rate = float(res["Predicted"].mean())
    life_years = max(0.0, wall_left - minimum) / average_rate if average_rate > 0 else np.nan
    st.subheader("Equipment condition & expected life")
    l1, l2, l3, l4 = st.columns(4)
    l1.metric("Predicted metal loss", f"{pred_loss:.4f} mm", f"Actual: {actual_loss:.4f} mm")
    l2.metric("Estimated wall remaining", f"{wall_left:.3f} mm", f"Minimum: {minimum:.2f} mm")
    l3.metric("Estimated remaining life", f"{life_years:.1f} years" if np.isfinite(life_years) else "N/A")
    l4.metric("Wall thickness status", "Below minimum" if wall_left <= minimum else "Above minimum",
              "Based on assumed thickness" )
    life_fig = go.Figure()
    life_fig.add_trace(go.Scatter(x=res[DAY], y=res["Cumulative actual loss (mm)"], name="Actual metal loss", line=dict(color="#315A7D", width=2)))
    life_fig.add_trace(go.Scatter(x=res[DAY], y=res["Cumulative predicted loss (mm)"], name="Predicted metal loss", line=dict(color="#D94B4B", width=2, dash="dash")))
    life_fig.update_layout(title="Cumulative wall loss over forecast period", xaxis_title="Time (Day)", yaxis_title="Metal loss (mm)")
    make_chart(life_fig, 330)
    st.caption("Life estimate assumes uniform corrosion, one record per day, a constant future average predicted rate, and the entered starting/minimum thickness. It is a screening estimate, not a remaining-life certification.")

    st.subheader("Alarm and warning event log")
    events = res[res.Status.isin(["WARNING", "ALARM"])][[DAY, "Predicted", "Actual", "Status", "Driver"]].copy()
    if events.empty:
        st.success("No warning or alarm events detected in the completed predictions.")
    else:
        st.dataframe(events.sort_values(DAY, ascending=False), use_container_width=True, hide_index=True)

    with st.expander("Latest prediction details"):
        st.write({"Day": int(last[DAY]), "pH": last["pH"], "Chloride (ppm)": last["Chloride (ppm)"],
                  "Iron (ppm)": last["Iron (ppm)"], "Actual rate": last["Actual"],
                  "Predicted rate": last["Predicted"], "Tree spread lower": last["Lower"],
                  "Tree spread upper": last["Upper"], "Main model driver": last["Driver"]})

    with st.expander("Prediction data table and download"):
        st.dataframe(res, use_container_width=True, hide_index=True)
        st.download_button("⬇ Download completed predictions (CSV)", res.to_csv(index=False).encode("utf-8"),
                           file_name="corrosion_predictions.csv", mime="text/csv", key="download_live_results")

live_monitor()

# -----------------------------------------------------------------------------
# Model quality and interactive scenario lab
# -----------------------------------------------------------------------------
res = result_frame()
if not res.empty:
    st.divider()
    st.header("Model validation")
    actual = res["Actual"].to_numpy()
    predicted = res["Predicted"].to_numpy()
    mae = mean_absolute_error(actual, predicted)
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    r2 = r2_score(actual, predicted) if len(res) > 1 and np.var(actual) > 0 else np.nan
    v1, v2, v3 = st.columns(3)
    v1.metric("Mean absolute error", f"{mae:.5f} mm/year")
    v2.metric("RMSE", f"{rmse:.5f} mm/year")
    v3.metric("R²", f"{r2:.4f}" if np.isfinite(r2) else "N/A")
    with st.expander("Prediction error analysis"):
        err_fig = px.histogram(res, x="Error", nbins=30, title="Prediction error distribution (predicted − actual)")
        err_fig.add_vline(x=0, line_dash="dash", line_color="gray")
        make_chart(err_fig, 320)
        st.caption("Metrics describe only the days evaluated in this run; they are not a substitute for a separate held-out test set.")

st.divider()
st.header("🎛️ Interactive scenario simulator")
st.write("Change pH, chloride and iron to test a hypothetical input against the trained model.")
scenario_cols = st.columns(3)
scenario_values = []
for i, feature in enumerate(FEATURES):
    low = float(source_df[feature].min())
    high = float(source_df[feature].max())
    default = float(source_df[feature].median())
    if low == high:
        scenario_values.append(low)
        scenario_cols[i].metric(feature, f"{low:g}")
    else:
        scenario_values.append(scenario_cols[i].slider(feature, min_value=low, max_value=high,
            value=default, key=f"scenario_{feature}"))
scenario = pd.DataFrame([scenario_values], columns=FEATURES)
scenario_pred = float(model.predict(scenario)[0])
scenario_state = status_of(scenario_pred, threshold_input, warning_pct / 100)
st.markdown(f'<div class="status" style="background:{COLORS[scenario_state]}">SCENARIO: {scenario_state} · Predicted corrosion rate: {scenario_pred:.5f} mm/year</div>', unsafe_allow_html=True)
sc1, sc2, sc3 = st.columns(3)
sc1.metric("Predicted rate", f"{scenario_pred:.5f} mm/year")
sc2.metric("Distance to alarm", f"{threshold_input - scenario_pred:+.5f} mm/year")
sc3.metric("Inputs", "Within dataset range", "Slider limits use loaded data")

with st.expander("Model feature importance"):
    importances = getattr(model, "feature_importances_", None)
    if importances is not None:
        importance_fig = px.bar(x=np.asarray(importances) * 100, y=FEATURES, orientation="h",
                                labels={"x": "Feature importance (%)", "y": "Input"},
                                title="Relative feature importance learned by the Random Forest")
        make_chart(importance_fig, 300)
    st.caption("Feature importance and single-feature replacement effects describe model behaviour, not physical causation.")

st.caption("Engineering note: the 5th–95th percentile tree spread is an ensemble spread, not a calibrated confidence interval. Use validated operating limits and qualified engineering review before operational decisions.")
