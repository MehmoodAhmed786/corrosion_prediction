
import io
import time

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# =============================================================================
# CONFIGURATION
# =============================================================================

st.set_page_config(
    page_title="Corrosion Intelligence Hub",
    
    layout="wide",
)

FEATURES = ["pH", "Chloride (ppm)", "Iron (ppm)"]
DAY = "Time (Day)"
TARGET = "Corrosion rate (mm/year)"

ALARM_DEFAULT = 0.125
WARNING_FRACTION_DEFAULT = 0.85

COLORS = {
    "NORMAL": "#159B78",
    "WARNING": "#E6A23C",
    "ALARM": "#E05252",
}

# =============================================================================
# STYLING
# =============================================================================

st.markdown("""
<style>
.block-container {
    padding-top: 1.35rem;
    max-width: 1600px;
}

[data-testid="stMetric"] {
    background: rgba(120,140,160,.07);
    border: 1px solid rgba(128,145,165,.22);
    padding: 13px 16px;
    border-radius: 14px;
}

.hero {
    padding: 25px 30px;
    border-radius: 18px;
    background: linear-gradient(115deg,#12243a,#1e5570);
    color: white;
    margin-bottom: 18px;
}

.hero h1 {
    color: white;
    margin: 0;
    font-size: 2.05rem;
}

.hero p {
    color: #d4e5ef;
    margin: 6px 0 0;
}

.status {
    padding: 14px 18px;
    border-radius: 12px;
    color: white;
    font-weight: 700;
    margin: 8px 0 14px;
}

</style>
""", unsafe_allow_html=True)


# =============================================================================
# HEADER
# =============================================================================

st.markdown("""
<div class="hero">
    <h1> Corrosion Intelligence Hub</h1>
    <p>
        Live forecasting · Risk alerts · Model explainability
    </p>
</div>
""", unsafe_allow_html=True)


# =============================================================================
# FILE UPLOAD AND INITIALIZATION
# =============================================================================

st.sidebar.header("Model & Dataset")

st.sidebar.caption(
    "Upload your trained machine learning model and future input dataset."
)

uploaded_model = st.sidebar.file_uploader(
    "1. Upload trained ML model",
    type=["joblib", "pkl"],
    help="Upload your trained Random Forest model."
)

uploaded_data = st.sidebar.file_uploader(
    "2. Upload future input dataset",
    type=["xlsx"],
    help="Upload the Excel file containing pH, chloride, iron and corrosion data."
)

if uploaded_model is None or uploaded_data is None:
    st.info("### Welcome to Corrosion Intelligence Hub")

    st.write(
        "Upload both files in the sidebar to initialize the monitoring system."
    )

    st.markdown("""
    **Required files:**

    1. Trained Random Forest model (`.joblib` or `.pkl`)
    2. Future input Excel dataset (`.xlsx`)

    **Expected Excel columns:**

    - Time (Day)
    - pH
    - Chloride (ppm)
    - Iron (ppm)
    - Corrosion rate (mm/year)

    An optional `Labels` sheet containing `Time (Day)` and `Event_Type`
    can also be included.
    """)

    st.stop()


# =============================================================================
# LOAD MODEL AND EXCEL DIRECTLY FROM MEMORY
# =============================================================================

@st.cache_resource
def load_model(model_bytes):
    model = joblib.load(io.BytesIO(model_bytes))

    try:
        model.set_params(n_jobs=1)
    except Exception:
        pass

    return model


@st.cache_data
def load_data(excel_bytes):
    book = pd.ExcelFile(io.BytesIO(excel_bytes))

    sheet = (
        "Corrosion Dataset"
        if "Corrosion Dataset" in book.sheet_names
        else book.sheet_names[0]
    )

    frame = book.parse(sheet)

    labels = (
        book.parse("Labels")
        if "Labels" in book.sheet_names
        else None
    )

    return frame, labels


try:
    model = load_model(uploaded_model.getvalue())

    source_df, labels_df = load_data(
        uploaded_data.getvalue()
    )

    missing = [
        col
        for col in [DAY, TARGET] + FEATURES
        if col not in source_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required Excel columns: {missing}"
        )

    source_df = source_df.sort_values(
        DAY
    ).reset_index(drop=True)

    if source_df.empty:
        raise ValueError("The Excel dataset contains no records.")

    if not hasattr(model, "predict"):
        raise ValueError("Uploaded file is not a valid prediction model.")

    # Validate numeric input columns.
    source_df[FEATURES + [DAY, TARGET]] = (
        source_df[FEATURES + [DAY, TARGET]]
        .apply(pd.to_numeric, errors="raise")
    )

    if source_df[FEATURES + [DAY, TARGET]].isna().any().any():
        raise ValueError("The dataset contains missing required values.")

    if not np.isfinite(
        source_df[FEATURES + [DAY, TARGET]].to_numpy(dtype=float)
    ).all():
        raise ValueError("The dataset contains infinite values.")

    if len(getattr(model, "feature_names_in_", FEATURES)) != len(FEATURES):
        raise ValueError("The uploaded model has an unexpected number of features.")

except Exception as exc:
    st.error(f"Initialization error: {exc}")
    st.stop()


# =============================================================================
# SESSION STATE
# =============================================================================

# Reset old predictions when a different model or dataset is uploaded.

import hashlib

current_upload_signature = hashlib.sha256(
    uploaded_model.getvalue() + uploaded_data.getvalue()
).hexdigest()

if st.session_state.get("upload_signature") != current_upload_signature:

    st.session_state.upload_signature = current_upload_signature

    st.session_state.results = pd.DataFrame()
    st.session_state.running = False
    st.session_state.next_index = 0
    st.session_state.next_due = 0.0
    st.session_state.run_length = 30
    st.session_state.run_threshold = ALARM_DEFAULT
    st.session_state.run_warning_fraction = WARNING_FRACTION_DEFAULT
    st.session_state.last_notified_day = None
    st.session_state.run_complete = False


for key, default in {
    "results": pd.DataFrame(),
    "running": False,
    "next_index": 0,
    "next_due": 0.0,
    "run_length": 30,
    "run_threshold": ALARM_DEFAULT,
    "run_warning_fraction": WARNING_FRACTION_DEFAULT,
    "last_notified_day": None,
    "run_complete": False,
}.items():

    if key not in st.session_state:
        st.session_state[key] = default


baseline = source_df[FEATURES].median()


# =============================================================================
# PREDICTION FUNCTIONS
# =============================================================================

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

        tree_values = np.array([
            tree.predict(x.to_numpy())[0]
            for tree in model.estimators_
        ])

        lower, upper = np.percentile(
            tree_values, [5, 95]
        )

    else:
        lower = upper = prediction

    effects = {}

    for feature in FEATURES:

        changed = x.copy()
        changed[feature] = baseline[feature]

        effects[feature] = (
            prediction - float(model.predict(changed)[0])
        )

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

    pred, lower, upper, effects, driver = predict_one(
        source_df.iloc[[index]]
    )

    threshold = st.session_state.run_threshold
    warning_fraction = st.session_state.run_warning_fraction

    record = {
        DAY: int(row[DAY]),

        **{
            feature: float(row[feature])
            for feature in FEATURES
        },

        "Actual": float(row[TARGET]),
        "Predicted": pred,
        "Lower": lower,
        "Upper": upper,

        "Status": status_of(
            pred,
            threshold,
            warning_fraction
        ),

        "Driver": driver,
    }

    for feature, effect in effects.items():
        record[f"Effect: {feature}"] = float(effect)

    return record


def result_frame():

    result = st.session_state.results.copy()

    if result.empty:
        return result

    result["Error"] = (
        result["Predicted"] - result["Actual"]
    )

    result["Absolute error"] = result["Error"].abs()



    return result


# =============================================================================
# CHART HELPERS
# =============================================================================

def make_chart(fig, height=390):

    fig.update_layout(
        template="plotly_white",
        hovermode="x unified",
        height=height,
        margin=dict(l=15, r=15, t=55, b=15),
        legend=dict(
            orientation="h",
            y=1.12
        ),
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =============================================================================
# LIVE FORECAST GRAPH
# =============================================================================

def plot_live_forecast(res, threshold, warning_threshold):

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=res[DAY],
            y=res["Upper"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=res[DAY],
            y=res["Lower"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(230,82,82,.12)",
            name="Tree spread (5–95%)",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=res[DAY],
            y=res["Actual"],
            name="Actual",
            mode="lines+markers",
            line=dict(color="#315A7D", width=2),
            marker=dict(size=5),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=res[DAY],
            y=res["Predicted"],
            name="Predicted",
            mode="lines+markers",
            line=dict(color="#D94B4B", width=2),
            marker=dict(size=6),
        )
    )

    for state in ["WARNING", "ALARM"]:

        part = res[res.Status == state]

        if not part.empty:

            fig.add_trace(
                go.Scatter(
                    x=part[DAY],
                    y=part["Predicted"],
                    mode="markers",
                    name=f"{state} days",
                    marker=dict(
                        color=COLORS[state],
                        size=11,
                        symbol="diamond",
                        line=dict(color="white", width=1),
                    ),
                    customdata=part[["Driver"]],
                    hovertemplate=(
                        "Day %{x}<br>"
                        "Rate %{y:.5f}<br>"
                        "Driver %{customdata[0]}"
                        "<extra></extra>"
                    ),
                )
            )

    fig.add_hline(
        y=warning_threshold,
        line_dash="dot",
        line_color="#E6A23C",
        annotation_text="Warning",
    )

    fig.add_hline(
        y=threshold,
        line_dash="dash",
        line_color="#D94B4B",
        annotation_text="Alarm",
    )

    fig.update_layout(
        title="Live corrosion forecast",
        xaxis_title="Time (Day)",
        yaxis_title="Corrosion rate (mm/year)",
    )

    make_chart(fig, 440)


# =============================================================================
# INDIVIDUAL PARAMETER GRAPHS
# =============================================================================

def feature_chart(res, feature):

    fig = go.Figure()

    for state in ["NORMAL", "WARNING", "ALARM"]:

        part = res[res.Status == state]

        if part.empty:
            continue

        fig.add_trace(
            go.Scatter(
                x=part[feature],
                y=part["Predicted"],
                mode="markers",
                name=f"Predicted · {state}",
                marker=dict(
                    color=COLORS[state],
                    size=9,
                    opacity=0.85,
                ),
                customdata=part[[DAY, "Actual"]],
                hovertemplate=(
                    f"{feature}: %{{x}}<br>"
                    "Predicted: %{y:.5f}<br>"
                    "Actual: %{customdata[1]:.5f}<br>"
                    "Day: %{customdata[0]}"
                    "<extra></extra>"
                ),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=res[feature],
            y=res["Actual"],
            mode="markers",
            name="Actual rate",
            marker=dict(
                color="#263B50",
                size=6,
                symbol="circle-open",
            ),
            customdata=res[[DAY]],
            hovertemplate=(
                f"{feature}: %{{x}}<br>"
                "Actual: %{y:.5f}<br>"
                "Day: %{customdata[0]}"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        title=f"{feature} vs corrosion rate",
        xaxis_title=feature,
        yaxis_title="Corrosion rate (mm/year)",
    )

    make_chart(fig, 350)


# =============================================================================
# SIDEBAR FORECAST CONTROLS
# =============================================================================

with st.sidebar:

    st.divider()

    st.header("Forecast Controls")

    requested_days = st.number_input(
        "Number of days to predict",
        min_value=1,
        max_value=len(source_df),
        value=min(30, len(source_df)),
        step=1,
    )

    threshold_input = st.number_input(
        "Alarm threshold (mm/year)",
        min_value=0.0001,
        value=float(ALARM_DEFAULT),
        step=0.005,
        format="%.4f",
    )

    warning_pct = st.slider(
        "Warning level (% of alarm)",
        50,
        99,
        int(WARNING_FRACTION_DEFAULT * 100),
    )

    st.divider()



    control_col1, control_col2 = st.columns(2)

    start_clicked = control_col1.button(
        "Start forecast",
        type="primary",
        use_container_width=True,
        disabled=st.session_state.running,
    )
    stop_clicked = control_col2.button(
        "Pause",
        use_container_width=True,
        disabled=not st.session_state.running,
    )

    reset_clicked = st.button(
        "Reset forecast",
        use_container_width=True,
    )


# =============================================================================
# START / STOP / RESET
# =============================================================================

if start_clicked:

    st.session_state.results = pd.DataFrame()
    st.session_state.next_index = 0
    st.session_state.run_length = int(requested_days)
    st.session_state.run_threshold = float(threshold_input)
    st.session_state.run_warning_fraction = warning_pct / 100.0
    st.session_state.last_notified_day = None
    st.session_state.run_complete = False
    st.session_state.running = True
    st.session_state.next_due = time.time() + 2.0
    st.rerun()


if stop_clicked:
    st.session_state.running = False
    st.info("Forecast paused. Completed predictions have been retained.")
    st.rerun()


if reset_clicked:

    st.session_state.results = pd.DataFrame()

    st.session_state.next_index = 0

    st.session_state.next_due = 0.0

    st.session_state.running = False

    st.session_state.run_complete = False

    st.session_state.last_notified_day = None

    st.rerun()


# =============================================================================
# LIVE MONITORING ENGINE
# =============================================================================

@st.fragment(run_every="500ms")
def render_results():
    if st.session_state.running and st.session_state.next_index < st.session_state.run_length:
        now = time.time()
        if now >= st.session_state.next_due:
            next_record = build_record(st.session_state.next_index)
            st.session_state.results = pd.concat(
                [st.session_state.results, pd.DataFrame([next_record])],
                ignore_index=True,
            )
            st.session_state.next_index += 1
            if next_record["Status"] == "ALARM":
                st.toast(f"ALARM · Day {next_record[DAY]} · {next_record['Predicted']:.5f} mm/year")
            elif next_record["Status"] == "WARNING":
                st.toast(f"Warning · Day {next_record[DAY]} · {next_record['Predicted']:.5f} mm/year")

            if st.session_state.next_index >= st.session_state.run_length:
                st.session_state.running = False
                st.session_state.run_complete = True
                st.rerun(scope="app")
            else:
                st.session_state.next_due = time.time() + 2.0

    # -------------------------------------------------------------------------
    # No results yet
    # -------------------------------------------------------------------------

    res = result_frame()

    if res.empty:

        st.info(
            "Choose the forecast horizon and press Start. "
            "One record will be predicted every two seconds."
        )

        return

    # -------------------------------------------------------------------------
    # LIVE STATUS
    # -------------------------------------------------------------------------

    threshold = st.session_state.run_threshold

    warning_threshold = (
        threshold * st.session_state.run_warning_fraction
    )

    completed = len(res)

    total = st.session_state.run_length

    st.progress(
        min(completed / max(total, 1), 1.0),
        text=f"{completed} of {total} days predicted",
    )

    last = res.iloc[-1]

    state = last["Status"]

    st.markdown(
        f"""
        <div class="status" style="background:{COLORS[state]}">
            {state} · Day {int(last[DAY])} ·
            {last["Predicted"]:.5f} mm/year ·
            Main driver: {last["Driver"]}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -------------------------------------------------------------------------
    # RISK COUNTS
    # -------------------------------------------------------------------------

    normal_count = int((res.Status == "NORMAL").sum())

    warning_count = int((res.Status == "WARNING").sum())

    alarm_count = int((res.Status == "ALARM").sum())

    m1, m2, m3, m4, m5 = st.columns(5)

    m1.metric("Days predicted", f"{completed}/{total}")

    m2.metric("Normal days", normal_count)

    m3.metric("Warning days", warning_count)

    m4.metric("Alarm days", alarm_count)

    m5.metric(
        "Latest prediction",
        f"{last['Predicted']:.5f}",
        "mm/year",
    )

    # -------------------------------------------------------------------------
    # LIVE FORECAST GRAPH
    # -------------------------------------------------------------------------

    st.subheader("Live Forecast Graph")

    plot_live_forecast(
        res,
        threshold,
        warning_threshold,
    )

    # -------------------------------------------------------------------------
    # INDIVIDUAL PARAMETER GRAPHS
    # -------------------------------------------------------------------------

    st.subheader("Individual Parameter Relationships")

    st.caption(
        "Separate views of each input parameter against corrosion rate. "
        "Colour indicates the predicted risk category."
    )

    p1, p2, p3 = st.tabs(
        [
            "pH vs corrosion",
            "Chloride vs corrosion",
            "Iron vs corrosion",
        ]
    )

    with p1:
        feature_chart(res, "pH")

    with p2:
        feature_chart(res, "Chloride (ppm)")

    with p3:
        feature_chart(res, "Iron (ppm)")

    # -------------------------------------------------------------------------
    # ALARM LOG
    # -------------------------------------------------------------------------

    st.subheader("Alarm & Warning Event Log")

    events = res[
        res.Status.isin(["WARNING", "ALARM"])
    ][
        [DAY, "Predicted", "Actual", "Status", "Driver"]
    ].copy()

    if events.empty:

        st.success(
            "No warning or alarm events detected in completed predictions."
        )

    else:

        st.dataframe(
            events.sort_values(
                DAY,
                ascending=False,
            ),
            use_container_width=True,
            hide_index=True,
        )

    # -------------------------------------------------------------------------
    # LATEST PREDICTION DETAILS
    # -------------------------------------------------------------------------

    with st.expander("Latest Prediction Details"):

        st.write({
            "Day": int(last[DAY]),
            "pH": last["pH"],
            "Chloride (ppm)": last["Chloride (ppm)"],
            "Iron (ppm)": last["Iron (ppm)"],
            "Actual rate": last["Actual"],
            "Predicted rate": last["Predicted"],
            "Tree spread lower": last["Lower"],
            "Tree spread upper": last["Upper"],
            "Main model driver": last["Driver"],
        })

    # -------------------------------------------------------------------------
    # DOWNLOAD
    # -------------------------------------------------------------------------

    with st.expander("Prediction Data Table & Download"):

        st.dataframe(
            res,
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download Completed Predictions (CSV)",
            res.to_csv(index=False).encode("utf-8"),
            file_name="corrosion_predictions.csv",
            mime="text/csv",
            key="download_live_results",
        )


# The dashboard refreshes in an isolated fragment; the rest of the page stays still.
render_results()


# =============================================================================
# MODEL VALIDATION
# =============================================================================

res = result_frame()

if not res.empty:

    st.divider()

    st.header("Model Validation")

    actual = res["Actual"].to_numpy()

    predicted = res["Predicted"].to_numpy()

    mae = mean_absolute_error(
        actual,
        predicted,
    )

    rmse = float(
        np.sqrt(
            mean_squared_error(actual, predicted)
        )
    )

    r2 = (
        r2_score(actual, predicted)
        if len(res) > 1 and np.var(actual) > 0
        else np.nan
    )

    v1, v2, v3 = st.columns(3)

    v1.metric(
        "Mean Absolute Error",
        f"{mae:.5f} mm/year",
    )

    v2.metric(
        "RMSE",
        f"{rmse:.5f} mm/year",
    )

    v3.metric(
        "R²",
        f"{r2:.4f}" if np.isfinite(r2) else "N/A",
    )

    st.subheader("Validation metric trends")
    if len(res) > 1:
        cumulative = pd.DataFrame({
            "Records evaluated": np.arange(2, len(res) + 1),
            "R²": [r2_score(actual[:n], predicted[:n])
                  if np.var(actual[:n]) > 0 else np.nan
                  for n in range(2, len(res) + 1)],
            "MAE (mm/year)": [mean_absolute_error(actual[:n], predicted[:n])
                               for n in range(2, len(res) + 1)],
            "RMSE (mm/year)": [np.sqrt(mean_squared_error(actual[:n], predicted[:n]))
                                for n in range(2, len(res) + 1)],
        })
        metric_tabs = st.tabs(["R² trend", "MAE and RMSE trend", "Actual vs predicted", "Residuals"])
        with metric_tabs[0]:
            r2_fig = px.line(cumulative, x="Records evaluated", y="R²", markers=True,
                             title="Cumulative R² as records are evaluated")
            r2_fig.add_hline(y=1, line_dash="dot", line_color="gray")
            make_chart(r2_fig, 330)
        with metric_tabs[1]:
            error_fig = px.line(cumulative, x="Records evaluated",
                                y=["MAE (mm/year)", "RMSE (mm/year)"], markers=True,
                                title="Cumulative prediction error")
            make_chart(error_fig, 330)
        with metric_tabs[2]:
            scatter_fig = px.scatter(res, x="Actual", y="Predicted", color="Status",
                                     hover_data=[DAY], title="Actual vs predicted corrosion rate")
            low = float(min(actual.min(), predicted.min()))
            high = float(max(actual.max(), predicted.max()))
            scatter_fig.add_shape(type="line", x0=low, y0=low, x1=high, y1=high,
                                  line=dict(dash="dash", color="gray"))
            make_chart(scatter_fig, 360)
        with metric_tabs[3]:
            residual_fig = px.scatter(res, x=DAY, y="Error", color="Status",
                                      title="Prediction residuals by day")
            residual_fig.add_hline(y=0, line_dash="dash", line_color="gray")
            make_chart(residual_fig, 330)
    else:
        st.info("Validation metric trend graphs become available after at least two predictions.")

    st.caption(
        "Metrics describe only the evaluated records in this run. "
        "They are not a substitute for a separate held-out test set."
    )


# =============================================================================
# INTERACTIVE SCENARIO SIMULATOR
# =============================================================================

st.divider()

st.header("Interactive Scenario Simulator")

st.write(
    "Change pH, chloride and iron to test a hypothetical input "
    "against the trained model."
)

scenario_cols = st.columns(3)

scenario_values = []

for i, feature in enumerate(FEATURES):

    low = float(source_df[feature].min())

    high = float(source_df[feature].max())

    default = float(source_df[feature].median())

    if low == high:

        scenario_values.append(low)

        scenario_cols[i].metric(
            feature,
            f"{low:g}",
        )

    else:

        scenario_values.append(
            scenario_cols[i].slider(
                feature,
                min_value=low,
                max_value=high,
                value=default,
                key=f"scenario_{feature}",
            )
        )

scenario = pd.DataFrame(
    [scenario_values],
    columns=FEATURES,
)

scenario_pred = float(
    model.predict(scenario)[0]
)

scenario_state = status_of(
    scenario_pred,
    threshold_input,
    warning_pct / 100,
)

st.markdown(
    f"""
    <div class="status" style="background:{COLORS[scenario_state]}">
        SCENARIO: {scenario_state} ·
        Predicted corrosion rate: {scenario_pred:.5f} mm/year
    </div>
    """,
    unsafe_allow_html=True,
)

sc1, sc2, sc3 = st.columns(3)

sc1.metric(
    "Predicted Rate",
    f"{scenario_pred:.5f} mm/year",
)

sc2.metric(
    "Distance to Alarm",
    f"{threshold_input - scenario_pred:+.5f} mm/year",
)

sc3.metric(
    "Inputs",
    "Within dataset range",
    "Slider limits use loaded data",
)


# =============================================================================
# MODEL FEATURE IMPORTANCE
# =============================================================================

with st.expander("Model Feature Importance"):

    importances = getattr(
        model,
        "feature_importances_",
        None,
    )

    if importances is not None:

        importance_fig = px.bar(
            x=np.asarray(importances) * 100,
            y=FEATURES,
            orientation="h",
            labels={
                "x": "Feature importance (%)",
                "y": "Input",
            },
            title="Relative Feature Importance Learned by the Random Forest",
        )

        make_chart(importance_fig, 300)

    else:

        st.info(
            "Feature importance is not available for this model."
        )

    st.caption(
        "Feature importance and single-feature replacement effects "
        "describe model behaviour, not physical causation."
    )


# =============================================================================
# FOOTER
# =============================================================================

st.divider()

st.caption(
    "Corrosion Intelligence Hub | Random Forest Predictive Analytics"
)

st.caption(
    "Engineering note: The 5th–95th percentile tree spread is an "
    "ensemble spread, not a calibrated confidence interval. "
    "Use validated operating limits and qualified engineering review "
    "before operational decisions."
)
