import random
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Steel Corrosion Analytics Hub", page_icon="🛡️", layout="wide")

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
FEATURES = ["pH", "Chloride (ppm)", "Iron (ppm)"]
DAY = "Time (Day)"
TARGET = "Corrosion rate (mm/year)"
MODEL_PATH = r"final_random_forest_corrosion_model.joblib"
DATA_PATH = r"H:\downloads_D\ZAIAM CORROSION\FYDP_corrosion_future_input_Day1971-2970.xlsx"
ALARM_THRESHOLD = 0.125          # mm/year, NACE RP0775 "Severe" starts here
DELAY_RANGE = (2.0, 4.0)         # random pause (seconds) after each predicted day
NAVY, RED, BLUE, ORANGE = "#1D3557", "#E63946", "#457B9D", "#F4A261"

st.markdown(
    """
    <style>
    .metric-card {background-color:#1D3557;color:white;padding:14px;border-radius:8px;
                  text-align:center;box-shadow:2px 2px 5px rgba(0,0,0,0.1);}
    .metric-value {font-size:1.6rem;font-weight:bold;color:#E63946;}
    .metric-label {margin:0;font-size:0.9rem;}
    .metric-sub {margin:0;font-size:0.75rem;color:#A8DADC;}
    </style>
    """,
    unsafe_allow_html=True,
)


def card(label, value, sub=""):
    return (f'<div class="metric-card"><p class="metric-label">{label}</p>'
            f'<div class="metric-value">{value}</div><p class="metric-sub">{sub}</p></div>')


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
@st.cache_resource
def load_model(path):
    model = joblib.load(path)
    # Single-row predictions are much faster without joblib worker start-up
    try:
        model.set_params(n_jobs=1)
    except Exception:
        pass
    return model


@st.cache_data
def load_data(path):
    xl = pd.ExcelFile(path)
    sheet = "Corrosion Dataset" if "Corrosion Dataset" in xl.sheet_names else xl.sheet_names[0]
    df = xl.parse(sheet)
    labels = xl.parse("Labels") if "Labels" in xl.sheet_names else None
    return df, labels


try:
    model = load_model(MODEL_PATH)
    future_df, labels_df = load_data(DATA_PATH)
    missing = [c for c in [DAY, TARGET] + FEATURES if c not in future_df.columns]
    if missing:
        raise ValueError(f"Missing columns in the data file: {missing}")
    future_df = future_df.sort_values(DAY).reset_index(drop=True)
except Exception as e:
    st.error(f"Initialization error: {e}")
    st.stop()

first_day, total_days = int(future_df[DAY].iloc[0]), len(future_df)
threshold = ALARM_THRESHOLD

st.sidebar.header("⚙️ Live forecast")
n_days = st.sidebar.number_input(f"How many days to predict (from Day {first_day})",
                                 min_value=1, max_value=total_days, value=min(30, total_days), step=1)
st.sidebar.caption(f"Each day takes {DELAY_RANGE[0]:g}-{DELAY_RANGE[1]:g} seconds (random), "
                   f"so {int(n_days)} days take about {int(n_days) * sum(DELAY_RANGE) / 2 / 60:.1f} minutes.")
start_btn = st.sidebar.button("▶ Start live prediction", type="primary")
st.sidebar.button("■ Stop", help="Stops the run and keeps the days predicted so far.")

st.title("🛡️ Steel Corrosion Predictive Analytics Hub")
st.markdown(f"The model predicts day by day from the file's pH, chloride and iron, starting at "
            f"**Day {first_day}**, and each prediction is compared with the actual corrosion rate in the file.")

importances = getattr(model, "feature_importances_", None)
if importances is not None:
    top = int(np.argmax(importances))
    st.caption(f"Dominant driver in the model: **{FEATURES[top]}** ({importances[top] * 100:.2f}% importance)")


# ----------------------------------------------------------------------------
# Metrics and drawing helpers
# ----------------------------------------------------------------------------
def compute_metrics(res):
    y, p = res["Actual"].to_numpy(), res["Predicted"].to_numpy()
    err = p - y
    return {
        "MAE": mean_absolute_error(y, p),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "MAPE": float(np.mean(np.abs(err) / np.clip(np.abs(y), 1e-9, None)) * 100),
        "R2": r2_score(y, p) if len(y) > 1 and np.var(y) > 0 else float("nan"),
        "Bias": float(err.mean()),
        "MaxErr": float(np.abs(err).max()),
    }


def alarm_counts(res, thr):
    a, p = res["Actual"] >= thr, res["Predicted"] >= thr
    tp, fp, fn, tn = int((a & p).sum()), int((~a & p).sum()), int((a & ~p).sum()), int((~a & ~p).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    return tp, fp, fn, tn, precision, recall


def fmt(x, d=5):
    return "n/a" if x != x else f"{x:.{d}f}"


def show_metrics(container, res, thr):
    m = compute_metrics(res)
    tp, fp, fn, tn, prec, rec = alarm_counts(res, thr)
    with container.container():
        c = st.columns(6)
        c[0].markdown(card("MAE", fmt(m["MAE"]), "mm/year"), unsafe_allow_html=True)
        c[1].markdown(card("RMSE", fmt(m["RMSE"]), "mm/year"), unsafe_allow_html=True)
        c[2].markdown(card("MAPE", f"{m['MAPE']:.2f}%", "average % error"), unsafe_allow_html=True)
        c[3].markdown(card("R²", fmt(m["R2"], 4), "1.0 = perfect"), unsafe_allow_html=True)
        c[4].markdown(card("Max error", fmt(m["MaxErr"]), "worst single day"), unsafe_allow_html=True)
        c[5].markdown(card("Alarm days caught", f"{tp}/{tp + fn}" if tp + fn else "0/0",
                           f"{fp} false alarms"), unsafe_allow_html=True)


def draw_live(res, thr, y_max):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1.6]})
    d = res[DAY]
    ax1.fill_between(d, 0, 1, where=res["Actual"] >= thr, transform=ax1.get_xaxis_transform(),
                     color=RED, alpha=0.08, label="Actual alarm days")
    ax1.plot(d, res["Actual"], color=NAVY, linewidth=1.8, label="Actual")
    ax1.plot(d, res["Predicted"], color=RED, linewidth=1.8, label="Predicted")
    ax1.axhline(thr, color=ORANGE, linestyle="--", linewidth=1.2, label=f"Alarm threshold ({thr:g})")
    ax1.set_ylim(0, max(y_max, res["Predicted"].max() * 1.05, thr * 1.1))
    ax1.set_ylabel("Corrosion rate (mm/year)")
    ax1.set_title("Actual vs predicted corrosion rate", fontsize=12, fontweight="bold", color=NAVY)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", ncol=2, fontsize=8)

    err = res["Error"]
    ax2.axhline(0, color="grey", linewidth=0.8)
    ax2.fill_between(d, 0, err, where=err >= 0, color=BLUE, alpha=0.6, label="Over-prediction")
    ax2.fill_between(d, 0, err, where=err < 0, color=RED, alpha=0.6, label="Under-prediction")
    lim = max(err.abs().max(), 0.005) * 1.2
    ax2.set_ylim(-lim, lim)
    ax2.set_ylabel("Error (pred - actual)")
    ax2.set_xlabel("Time (Day)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper right", ncol=2, fontsize=8)
    fig.tight_layout()
    return fig



PARAMS = [("pH", "pH"), ("Chloride (ppm)", "Chloride (ppm)"), ("Iron (ppm)", "Iron (ppm)")]


def draw_params(res, highlight_last=True):
    """pH, chloride and iron against corrosion rate: actual (blue) vs predicted (red)."""
    y_top = max(float(future_df[TARGET].max()), float(res["Predicted"].max())) * 1.1
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (col, title) in zip(axes, PARAMS):
        ax.scatter(res[col], res["Actual"], s=26, facecolors="none", edgecolors=NAVY, linewidths=1.2, label="Actual")
        ax.scatter(res[col], res["Predicted"], s=16, color=RED, alpha=0.75, label="Predicted")
        if highlight_last and len(res):
            ax.scatter(res[col].iloc[-1], res["Predicted"].iloc[-1], s=120, color=ORANGE, edgecolors="black",
                       zorder=5, label="Latest day")
        pad = (future_df[col].max() - future_df[col].min()) * 0.05
        ax.set_xlim(future_df[col].min() - pad, future_df[col].max() + pad)
        ax.set_ylim(0, y_top)
        ax.set_xlabel(title)
        ax.set_ylabel("Corrosion rate (mm/year)")
        ax.set_title(f"{title} vs corrosion rate", fontweight="bold", color=NAVY)
        ax.grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig

# ----------------------------------------------------------------------------
# Live run
# ----------------------------------------------------------------------------
metrics_ph = st.empty()
progress_ph = st.empty()
chart_ph = st.empty()
params_hdr = st.empty()
params_ph = st.empty()
table_ph = st.empty()

if start_btn:
    window = future_df.iloc[: int(n_days)].reset_index(drop=True)
    y_max = float(future_df[TARGET].max()) * 1.1
    rows = []
    bar = progress_ph.progress(0.0, text="Starting...")
    for i in range(len(window)):
        row = window.iloc[[i]]
        pred = float(model.predict(row[FEATURES])[0])          # one day at a time
        actual = float(row[TARGET].iloc[0])
        rows.append({DAY: int(row[DAY].iloc[0]), "pH": float(row["pH"].iloc[0]),
                     "Chloride (ppm)": float(row["Chloride (ppm)"].iloc[0]),
                     "Iron (ppm)": float(row["Iron (ppm)"].iloc[0]),
                     "Actual": actual, "Predicted": pred})
        last = i == len(window) - 1
        if True:                                           # refresh after every predicted day
            res = pd.DataFrame(rows)
            res["Error"] = res["Predicted"] - res["Actual"]
            res["Abs Error"] = res["Error"].abs()
            res["% Error"] = res["Abs Error"] / res["Actual"].abs().clip(lower=1e-9) * 100
            st.session_state["results"] = res            # keeps partial results if interrupted
            st.session_state["threshold"] = threshold
            bar.progress((i + 1) / len(window), text=f"Day {rows[-1][DAY]} predicted ({i + 1}/{len(window)})")
            show_metrics(metrics_ph, res, threshold)
            fig = draw_live(res, threshold, y_max)
            chart_ph.pyplot(fig)
            plt.close(fig)
            params_hdr.subheader("🔬 Parameter vs corrosion rate")
            fig_p = draw_params(res)
            params_ph.pyplot(fig_p)
            plt.close(fig_p)
            table_ph.dataframe(res.tail(8)[[DAY, "Actual", "Predicted", "Error", "% Error"]]
                               .style.format({"Actual": "{:.4f}", "Predicted": "{:.4f}",
                                              "Error": "{:+.4f}", "% Error": "{:.2f}"}),
                               hide_index=True)
            if not last:
                time.sleep(random.uniform(*DELAY_RANGE))   # 2-4 s random pause per day
    bar.progress(1.0, text=f"Done: {len(window)} days predicted.")

elif "results" in st.session_state:
    res = st.session_state["results"]
    thr_saved = st.session_state.get("threshold", threshold)
    show_metrics(metrics_ph, res, thr_saved)
    fig = draw_live(res, thr_saved, float(future_df[TARGET].max()) * 1.1)
    chart_ph.pyplot(fig)
    plt.close(fig)
    params_hdr.subheader("🔬 Parameter vs corrosion rate")
    fig_p = draw_params(res, highlight_last=False)
    params_ph.pyplot(fig_p)
    plt.close(fig_p)
else:
    st.info("Enter how many days to predict in the sidebar, then press **Start live prediction**.")

# ----------------------------------------------------------------------------
# Validation (shown after / between runs)
# ----------------------------------------------------------------------------
if "results" in st.session_state:
    res = st.session_state["results"]
    thr = st.session_state.get("threshold", threshold)
    st.subheader(f"✅ Validation of {len(res)} predicted days (Day {res[DAY].iloc[0]} to Day {res[DAY].iloc[-1]})")
    m = compute_metrics(res)
    st.markdown(
        f"On average the model is off by **{m['MAE']:.5f} mm/year** ({m['MAPE']:.2f}%). "
        f"Bias is **{m['Bias']:+.5f}** ({'over' if m['Bias'] > 0 else 'under'}-predicting on average). "
        f"The worst day is off by **{m['MaxErr']:.5f} mm/year**."
    )

    t1, t2, t3, t4 = st.tabs(["Actual vs Predicted", "Error analysis", "Alarm detection", "Data table"])

    with t1:
        fig, ax = plt.subplots(figsize=(6, 5))
        hi = res["Actual"] >= thr
        ax.scatter(res.loc[~hi, "Actual"], res.loc[~hi, "Predicted"], color=BLUE, alpha=0.6, s=18, label="Normal days")
        ax.scatter(res.loc[hi, "Actual"], res.loc[hi, "Predicted"], color=RED, alpha=0.8, s=22, label="Alarm days")
        lo, up = res[["Actual", "Predicted"]].min().min(), res[["Actual", "Predicted"]].max().max()
        ax.plot([lo, up], [lo, up], color="grey", linestyle="--", label="Perfect prediction")
        ax.set_xlabel("Actual (mm/year)")
        ax.set_ylabel("Predicted (mm/year)")
        ax.set_title(f"Actual vs predicted (R² = {fmt(m['R2'], 4)})", fontweight="bold", color=NAVY)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
        st.pyplot(fig)
        plt.close(fig)

    with t2:
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(res["Error"], bins=40, color=BLUE, alpha=0.85)
            ax.axvline(0, color="grey", linestyle="--")
            ax.set_title("Error distribution (pred - actual)", fontweight="bold", color=NAVY)
            ax.set_xlabel("Error (mm/year)")
            ax.grid(True, linestyle="--", alpha=0.4)
            st.pyplot(fig)
            plt.close(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(res["Actual"], res["Error"], color=ORANGE, alpha=0.6, s=16)
            ax.axhline(0, color="grey", linestyle="--")
            ax.set_title("Error vs actual rate", fontweight="bold", color=NAVY)
            ax.set_xlabel("Actual (mm/year)")
            ax.set_ylabel("Error (mm/year)")
            ax.grid(True, linestyle="--", alpha=0.4)
            st.pyplot(fig)
            plt.close(fig)
        st.markdown("If errors go negative at high actual rates, the model under-predicts the extreme days. "
                    "A Random Forest cannot predict above the highest corrosion rate it saw in training.")
        if labels_df is not None and "Event_Type" in labels_df.columns:
            ev = res.merge(labels_df[[DAY, "Event_Type"]], on=DAY, how="left")
            by = (ev.groupby("Event_Type")
                  .agg(Days=("Error", "size"), MAE=("Abs Error", "mean"), Bias=("Error", "mean"),
                       Worst=("Abs Error", "max")).round(5).sort_values("MAE", ascending=False))
            st.markdown("**Error by event type**")
            st.dataframe(by)

    with t3:
        tp, fp, fn, tn, prec, rec = alarm_counts(res, thr)
        st.markdown(f"An **alarm day** is a day with corrosion rate at or above **{thr:g} mm/year**.")
        cm = pd.DataFrame([[tp, fn], [fp, tn]], index=["Actual alarm", "Actual no alarm"],
                          columns=["Predicted alarm", "Predicted no alarm"])
        c1, c2, c3 = st.columns(3)
        c1.markdown(card("Recall", "n/a" if rec != rec else f"{rec * 100:.1f}%", "alarm days caught"),
                    unsafe_allow_html=True)
        c2.markdown(card("Precision", "n/a" if prec != prec else f"{prec * 100:.1f}%", "alarms that were real"),
                    unsafe_allow_html=True)
        c3.markdown(card("Missed alarms", str(fn), "dangerous misses"), unsafe_allow_html=True)
        st.dataframe(cm)
        if fn:
            st.warning(f"{fn} alarm day(s) were missed. Lowering the alarm threshold for the model's "
                       f"predictions (an early warning level) would catch more of them.")

    with t4:
        st.dataframe(res, hide_index=True)
        st.download_button("Download predictions (CSV)", res.to_csv(index=False).encode("utf-8"),
                           "live_predictions.csv", "text/csv")

# ----------------------------------------------------------------------------
# Live sandbox
# ----------------------------------------------------------------------------
st.subheader("🔮 Live Sandbox Predictor")
st.markdown("Set pH, chloride and iron manually to test one scenario on the Random Forest model.")
col_a, col_b, col_c = st.columns(3)
ph = col_a.slider("Manual pH", 5.0, 9.0, 6.0, 0.1)
chloride = col_b.slider("Manual Chloride (ppm)", 1.0, 200.0, 28.0, 1.0)
iron = col_c.slider("Manual Iron (ppm)", 0.1, 5.0, 0.8, 0.1)
sandbox_pred = model.predict(pd.DataFrame([[ph, chloride, iron]], columns=FEATURES))[0]
st.info(f"**Sandbox Prediction:** pH {ph}, chloride {chloride} ppm and iron {iron} ppm give an estimated "
        f"corrosion rate of **{sandbox_pred:.6f} mm/year**.")