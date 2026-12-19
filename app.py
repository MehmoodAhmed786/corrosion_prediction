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
# Settings (edit here)
# ----------------------------------------------------------------------------
FEATURES = ["pH", "Chloride (ppm)", "Iron (ppm)"]
DAY = "Time (Day)"
TARGET = "Corrosion rate (mm/year)"
MODEL_PATH = r"final_random_forest_corrosion_model.joblib"
DATA_PATH = r"H:\downloads_D\ZAIAM CORROSION\FYDP_corrosion_future_input_Day1971-2970.xlsx"
ALARM_THRESHOLD = 0.125          # mm/year, NACE RP0775 "Severe" starts here
WARN_FRACTION = 0.85             # WARNING when predicted rate >= 85% of the alarm threshold
DELAY_RANGE = (2.0, 4.0)         # random pause (seconds) after each predicted day
WALL_THICKNESS_MM = 10.0         # ASSUMED starting wall thickness of the steel
MIN_THICKNESS_MM = 6.0           # ASSUMED minimum allowable thickness
NAVY, RED, BLUE, ORANGE, GREEN = "#1D3557", "#E63946", "#457B9D", "#F4A261", "#2A9D8F"
STATUS_COLOR = {"NORMAL": GREEN, "WARNING": ORANGE, "ALARM": RED}
SHORT = {"pH": "pH", "Chloride (ppm)": "chloride", "Iron (ppm)": "iron"}

st.markdown(
    """
    <style>
    .metric-card {background-color:#1D3557;color:white;padding:14px;border-radius:8px;
                  text-align:center;box-shadow:2px 2px 5px rgba(0,0,0,0.1);}
    .metric-value {font-size:1.6rem;font-weight:bold;color:#E63946;}
    .metric-label {margin:0;font-size:0.9rem;}
    .metric-sub {margin:0;font-size:0.75rem;color:#A8DADC;}
    .banner {padding:14px 18px;border-radius:8px;color:white;font-size:1.05rem;margin-bottom:6px;}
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
    try:
        model.set_params(n_jobs=1)      # single-row predictions are faster without worker start-up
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
BASELINE = future_df[FEATURES].median()      # "typical day", used to explain what drives each prediction

try:   # highest value any tree in the forest can output = the model's ceiling
    CEILING = float(max(t.tree_.value.max() for t in model.estimators_))
except Exception:
    CEILING = None

# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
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
# Prediction for one day
# ----------------------------------------------------------------------------
def status_of(rate):
    if rate >= ALARM_THRESHOLD:
        return "ALARM"
    return "WARNING" if rate >= WARN_FRACTION * ALARM_THRESHOLD else "NORMAL"


def predict_day(row):
    """Prediction + uncertainty band (spread across trees) + what pushed it up or down."""
    x = row[FEATURES].astype(float)
    pred = float(model.predict(x)[0])
    if hasattr(model, "estimators_"):
        tp = np.array([t.predict(x.to_numpy())[0] for t in model.estimators_])
        lo, hi = np.percentile(tp, [5, 95])
    else:
        lo = hi = pred
    # one-at-a-time ablation: set a feature to its typical value and see how much the prediction drops
    abl = pd.concat([x] * len(FEATURES), ignore_index=True)
    for k, f in enumerate(FEATURES):
        abl.loc[k, f] = BASELINE[f]
    contrib = pred - model.predict(abl)
    k = int(np.argmax(contrib))
    if contrib[k] < 0.003:
        driver = "None (typical day)"
    else:
        f = FEATURES[k]
        driver = f"{'High' if x[f].iloc[0] > BASELINE[f] else 'Low'} {SHORT[f]}"
    return pred, float(lo), float(hi), driver, contrib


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
        "Coverage": float(((res["Actual"] >= res["Lower"]) & (res["Actual"] <= res["Upper"])).mean() * 100),
    }


def alarm_counts(res, thr):
    a, p = res["Actual"] >= thr, res["Predicted"] >= thr
    tp, fp, fn, tn = int((a & p).sum()), int((~a & p).sum()), int((a & ~p).sum()), int((~a & ~p).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    return tp, fp, fn, tn, precision, recall


def alarm_episodes(res):
    flag = res["Status"] == "ALARM"
    grp = (flag != flag.shift()).cumsum()
    rows = []
    for _, g in res[flag].groupby(grp[flag]):
        rows.append({"Start day": int(g[DAY].iloc[0]), "End day": int(g[DAY].iloc[-1]), "Days": len(g),
                     "Peak predicted": round(g["Predicted"].max(), 4), "Peak actual": round(g["Actual"].max(), 4),
                     "Main driver": g["Driver"].mode().iloc[0]})
    return pd.DataFrame(rows)


def fmt(x, d=5):
    return "n/a" if x != x else f"{x:.{d}f}"


def show_banner(container, res):
    last = res.iloc[-1]
    st_, rate = last["Status"], last["Predicted"]
    recent = res["Predicted"].tail(3).to_numpy()
    diff = recent[-1] - recent[0] if len(recent) == 3 else 0.0
    trend = "rising" if diff > 0.004 else "falling" if diff < -0.004 else "steady"
    msg = (f'<div class="banner" style="background:{STATUS_COLOR[st_]};"><b>{st_}</b> &nbsp; Day {int(last[DAY])}: '
           f'predicted {rate:.4f} mm/year, trend {trend}, main driver: {last["Driver"]}.</div>')
    if CEILING and rate >= 0.97 * CEILING:
        msg += (f'<div class="banner" style="background:#6D6875;font-size:0.9rem;">The prediction is at the '
                f'model\'s ceiling ({CEILING:.3f} mm/year). The real rate may be higher than shown.</div>')
    container.markdown(msg, unsafe_allow_html=True)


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


def life_numbers(res):
    cum_pred = res["Cum loss predicted"].iloc[-1]
    remaining = (WALL_THICKNESS_MM - MIN_THICKNESS_MM) - cum_pred
    life_years = remaining / max(res["Predicted"].mean(), 1e-9)
    return cum_pred, res["Cum loss actual"].iloc[-1], WALL_THICKNESS_MM - cum_pred, life_years


def show_life(container, res):
    cum_pred, cum_act, wall_now, life = life_numbers(res)
    m = compute_metrics(res)
    with container.container():
        c = st.columns(4)
        c[0].markdown(card("Metal loss so far", f"{cum_pred:.4f} mm", f"actual {cum_act:.4f} mm"), unsafe_allow_html=True)
        c[1].markdown(card("Wall thickness left", f"{wall_now:.3f} mm", f"assumed start {WALL_THICKNESS_MM:g} mm"),
                      unsafe_allow_html=True)
        c[2].markdown(card("Estimated remaining life", f"{life:.1f} years", f"to {MIN_THICKNESS_MM:g} mm minimum"),
                      unsafe_allow_html=True)
        c[3].markdown(card("Inside model's range", f"{m['Coverage']:.0f}%", "days where actual was in the band"),
                      unsafe_allow_html=True)


def draw_live(res, thr, y_max, highlight_last=True):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1.6]})
    d = res[DAY]
    ax1.fill_between(d, 0, 1, where=res["Actual"] >= thr, transform=ax1.get_xaxis_transform(),
                     color=RED, alpha=0.08, label="Actual alarm days")
    ax1.fill_between(d, res["Lower"], res["Upper"], color=RED, alpha=0.18, label="Model spread (5-95% of trees)")
    ax1.plot(d, res["Actual"], color=NAVY, linewidth=1.8, label="Actual")
    ax1.plot(d, res["Predicted"], color=RED, linewidth=1.8, label="Predicted")
    ax1.axhline(thr, color=ORANGE, linestyle="--", linewidth=1.2, label=f"Alarm threshold ({thr:g})")
    if CEILING:
        ax1.axhline(CEILING, color="grey", linestyle=":", linewidth=1.2, label=f"Model ceiling ({CEILING:.3f})")
    ax1.set_ylim(0, max(y_max, res["Upper"].max() * 1.05, thr * 1.1))
    ax1.set_ylabel("Corrosion rate (mm/year)")
    ax1.set_title("Actual vs predicted corrosion rate", fontsize=12, fontweight="bold", color=NAVY)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", ncol=3, fontsize=8)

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


def draw_why(res):
    """What pushed the latest prediction above or below a typical day."""
    last = res.iloc[-1]
    vals = [last[f"Effect {SHORT[f]}"] for f in FEATURES]
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.barh([f"{SHORT[f]} = {last[f]:g}" for f in FEATURES], vals,
            color=[RED if v > 0 else BLUE for v in vals])
    ax.axvline(0, color="grey", linewidth=0.8)
    ax.set_title(f"Why Day {int(last[DAY])} is {last['Predicted']:.4f}", fontweight="bold", color=NAVY, fontsize=10)
    ax.set_xlabel("Effect vs a typical day (mm/year)")
    ax.grid(True, linestyle="--", alpha=0.4, axis="x")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Live area
# ----------------------------------------------------------------------------
banner_ph = st.empty()
metrics_ph = st.empty()
life_ph = st.empty()
progress_ph = st.empty()
chart_ph = st.empty()
params_hdr = st.empty()
params_ph = st.empty()
tbl_col, why_col = st.columns([3, 2])
table_ph = tbl_col.empty()
why_ph = why_col.empty()


def render(res, thr, live):
    show_banner(banner_ph, res)
    show_metrics(metrics_ph, res, thr)
    show_life(life_ph, res)
    fig = draw_live(res, thr, float(future_df[TARGET].max()) * 1.1, live)
    chart_ph.pyplot(fig)
    plt.close(fig)
    params_hdr.subheader("🔬 Parameter vs corrosion rate")
    fig_p = draw_params(res, live)
    params_ph.pyplot(fig_p)
    plt.close(fig_p)
    table_ph.dataframe(res.tail(8)[[DAY, "Actual", "Predicted", "Error", "Status", "Driver"]]
                       .style.format({"Actual": "{:.4f}", "Predicted": "{:.4f}", "Error": "{:+.4f}"}),
                       hide_index=True)
    fig_w = draw_why(res)
    why_ph.pyplot(fig_w)
    plt.close(fig_w)


if start_btn:
    window = future_df.iloc[: int(n_days)].reset_index(drop=True)
    rows = []
    bar = progress_ph.progress(0.0, text="Starting...")
    for i in range(len(window)):
        row = window.iloc[[i]]
        pred, lo, hi, driver, contrib = predict_day(row)           # one day at a time
        rec = {DAY: int(row[DAY].iloc[0]), "pH": float(row["pH"].iloc[0]),
               "Chloride (ppm)": float(row["Chloride (ppm)"].iloc[0]), "Iron (ppm)": float(row["Iron (ppm)"].iloc[0]),
               "Actual": float(row[TARGET].iloc[0]), "Predicted": pred, "Lower": lo, "Upper": hi,
               "Status": status_of(pred), "Driver": driver}
        for f, c in zip(FEATURES, contrib):
            rec[f"Effect {SHORT[f]}"] = float(c)
        rows.append(rec)
        res = pd.DataFrame(rows)
        res["Error"] = res["Predicted"] - res["Actual"]
        res["Abs Error"] = res["Error"].abs()
        res["% Error"] = res["Abs Error"] / res["Actual"].abs().clip(lower=1e-9) * 100
        res["Cum loss predicted"] = (res["Predicted"] / 365).cumsum()    # mm/year -> mm per day
        res["Cum loss actual"] = (res["Actual"] / 365).cumsum()
        st.session_state["results"] = res                  # keeps partial results if interrupted
        st.session_state["threshold"] = threshold
        bar.progress((i + 1) / len(window), text=f"Day {rec[DAY]} predicted ({i + 1}/{len(window)})")
        render(res, threshold, live=True)
        if i < len(window) - 1:
            time.sleep(random.uniform(*DELAY_RANGE))       # 2-4 s random pause per day
    bar.progress(1.0, text=f"Done: {len(window)} days predicted.")

elif "results" in st.session_state:
    render(st.session_state["results"], st.session_state.get("threshold", threshold), live=False)
else:
    st.info("Enter how many days to predict in the sidebar, then press **Start live prediction**.")

# ----------------------------------------------------------------------------
# Validation and analysis
# ----------------------------------------------------------------------------
if "results" in st.session_state:
    res = st.session_state["results"]
    thr = st.session_state.get("threshold", threshold)
    st.subheader(f"✅ Validation of {len(res)} predicted days (Day {res[DAY].iloc[0]} to Day {res[DAY].iloc[-1]})")
    m = compute_metrics(res)
    st.markdown(
        f"On average the model is off by **{m['MAE']:.5f} mm/year** ({m['MAPE']:.2f}%). "
        f"Bias is **{m['Bias']:+.5f}** ({'over' if m['Bias'] > 0 else 'under'}-predicting on average). "
        f"The worst day is off by **{m['MaxErr']:.5f} mm/year**. "
        f"The actual rate fell inside the model's uncertainty band on **{m['Coverage']:.0f}%** of days."
    )

    t1, t2, t3, t4, t5, t6 = st.tabs(["Actual vs Predicted", "Error analysis", "Alarm log",
                                      "Metal loss & life", "Model insights", "Data table"])

    with t1:
        fig, ax = plt.subplots(figsize=(6, 5))
        hi = res["Actual"] >= thr
        ax.scatter(res.loc[~hi, "Actual"], res.loc[~hi, "Predicted"], color=BLUE, alpha=0.6, s=18, label="Normal days")
        ax.scatter(res.loc[hi, "Actual"], res.loc[hi, "Predicted"], color=RED, alpha=0.8, s=22, label="Alarm days")
        lo_, up_ = res[["Actual", "Predicted"]].min().min(), res[["Actual", "Predicted"]].max().max()
        ax.plot([lo_, up_], [lo_, up_], color="grey", linestyle="--", label="Perfect prediction")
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
        st.markdown(f"An **alarm day** is a day with corrosion rate at or above **{thr:g} mm/year**. "
                    f"A **warning** is a predicted rate of {WARN_FRACTION * thr:.4f} or more.")
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(card("Recall", "n/a" if rec != rec else f"{rec * 100:.1f}%", "alarm days caught"), unsafe_allow_html=True)
        c2.markdown(card("Precision", "n/a" if prec != prec else f"{prec * 100:.1f}%", "alarms that were real"), unsafe_allow_html=True)
        c3.markdown(card("Missed alarms", str(fn), "dangerous misses"), unsafe_allow_html=True)
        c4.markdown(card("Days on warning", str(int((res["Status"] == "WARNING").sum())), "predicted"), unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([[tp, fn], [fp, tn]], index=["Actual alarm", "Actual no alarm"],
                                  columns=["Predicted alarm", "Predicted no alarm"]))
        if fn:
            st.warning(f"{fn} alarm day(s) were missed. The WARNING level (85% of the threshold) exists to give "
                       f"an early signal before the model reaches the alarm threshold.")
        st.markdown("**Alarm log (episodes predicted by the model)**")
        ep = alarm_episodes(res)
        st.dataframe(ep, hide_index=True) if len(ep) else st.info("No alarm episodes predicted in these days.")

    with t4:
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.plot(res[DAY], res["Cum loss actual"], color=NAVY, linewidth=2, label="Actual")
        ax.plot(res[DAY], res["Cum loss predicted"], color=RED, linewidth=2, linestyle="--", label="Predicted")
        ax.set_xlabel("Time (Day)")
        ax.set_ylabel("Cumulative metal loss (mm)")
        ax.set_title("Cumulative metal loss", fontweight="bold", color=NAVY)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)
        cum_pred, cum_act, wall_now, life = life_numbers(res)
        st.markdown(
            f"Metal loss is the daily rate divided by 365, added up. Over these days the model predicts "
            f"**{cum_pred:.4f} mm** lost (actual **{cum_act:.4f} mm**). With an **assumed** {WALL_THICKNESS_MM:g} mm wall and "
            f"{MIN_THICKNESS_MM:g} mm minimum allowable thickness, about **{life:.1f} years** remain at the average predicted rate. "
            f"Change `WALL_THICKNESS_MM` and `MIN_THICKNESS_MM` at the top of the code to your real values."
        )

    with t5:
        c1, c2 = st.columns(2)
        with c1:
            if importances is not None:
                fig, ax = plt.subplots(figsize=(6, 3.6))
                ax.barh([SHORT[f] for f in FEATURES], importances * 100, color=BLUE)
                ax.set_xlabel("Importance (%)")
                ax.set_title("What the model relies on", fontweight="bold", color=NAVY)
                ax.grid(True, linestyle="--", alpha=0.4, axis="x")
                st.pyplot(fig)
                plt.close(fig)
        with c2:
            counts = res.loc[res["Status"] != "NORMAL", "Driver"].value_counts()
            if len(counts):
                fig, ax = plt.subplots(figsize=(6, 3.6))
                ax.barh(counts.index[::-1], counts.values[::-1], color=RED)
                ax.set_xlabel("Warning/alarm days")
                ax.set_title("Main driver on warning and alarm days", fontweight="bold", color=NAVY)
                ax.grid(True, linestyle="--", alpha=0.4, axis="x")
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("No warning or alarm days to explain yet.")
        st.caption("Driver = the input whose replacement by a typical value lowers the prediction the most. "
                   "It is an approximate explanation, not a proof of cause.")

    with t6:
        st.dataframe(res, hide_index=True)
        st.download_button("Download predictions (CSV)", res.to_csv(index=False).encode("utf-8"),
                           "live_predictions.csv", "text/csv")

# ----------------------------------------------------------------------------
# Live sandbox with model maps
# ----------------------------------------------------------------------------
st.subheader("🔮 Live Sandbox Predictor")
st.markdown("Set pH, chloride and iron manually to test one scenario and see where it sits on the model's map.")
col_a, col_b, col_c = st.columns(3)
ph = col_a.slider("Manual pH", 5.0, 9.0, 6.0, 0.1)
chloride = col_b.slider("Manual Chloride (ppm)", 1.0, 200.0, 28.0, 1.0)
iron = col_c.slider("Manual Iron (ppm)", 0.1, 5.0, 0.8, 0.1)
sandbox_pred = model.predict(pd.DataFrame([[ph, chloride, iron]], columns=FEATURES))[0]
stt = status_of(sandbox_pred)
st.markdown(f'<div class="banner" style="background:{STATUS_COLOR[stt]};"><b>{stt}</b> &nbsp; Estimated corrosion rate '
            f'<b>{sandbox_pred:.6f} mm/year</b> for pH {ph}, chloride {chloride:g} ppm, iron {iron} ppm.</div>',
            unsafe_allow_html=True)

m1, m2 = st.columns(2)
with m1:
    pg, cg = np.meshgrid(np.linspace(5.0, 9.0, 41), np.linspace(1, 200, 50))
    grid = pd.DataFrame({"pH": pg.ravel(), "Chloride (ppm)": cg.ravel(), "Iron (ppm)": iron})
    z = model.predict(grid).reshape(pg.shape)
    fig, ax = plt.subplots(figsize=(6, 4.4))
    mesh = ax.pcolormesh(pg, cg, z, shading="auto", cmap="YlOrRd")
    fig.colorbar(mesh, ax=ax, label="Corrosion rate (mm/year)")
    if z.max() >= ALARM_THRESHOLD >= z.min():
        ax.contour(pg, cg, z, levels=[ALARM_THRESHOLD], colors="black", linewidths=1.5)
    ax.scatter([ph], [chloride], marker="X", s=140, color="white", edgecolors="black", zorder=5)
    ax.set_xlabel("pH")
    ax.set_ylabel("Chloride (ppm)")
    ax.set_title(f"Corrosion map at iron = {iron} ppm (black line = alarm)", fontsize=10, fontweight="bold", color=NAVY)
    st.pyplot(fig)
    plt.close(fig)
with m2:
    cl_sweep = np.linspace(1, 200, 100)
    fig, ax = plt.subplots(figsize=(6, 4.4))
    for p_, col in [(5.0, RED), (6.0, BLUE), (7.5, GREEN)]:
        g = pd.DataFrame({"pH": p_, "Chloride (ppm)": cl_sweep, "Iron (ppm)": iron})
        ax.plot(cl_sweep, model.predict(g), color=col, linewidth=2, label=f"pH {p_:g}")
    ax.axhline(ALARM_THRESHOLD, color=ORANGE, linestyle="--", label="Alarm threshold")
    ax.scatter([chloride], [sandbox_pred], s=100, color="black", zorder=5, label="Your scenario")
    ax.set_xlabel("Chloride (ppm)")
    ax.set_ylabel("Corrosion rate (mm/year)")
    ax.set_title(f"How chloride drives corrosion (iron = {iron} ppm)", fontsize=10, fontweight="bold", color=NAVY)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)
    st.pyplot(fig)
    plt.close(fig)