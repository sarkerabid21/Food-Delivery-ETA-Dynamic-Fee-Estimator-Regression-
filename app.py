"""DeliveryIQ — an academic ETA decision-support dashboard.

Uses the existing fitted scikit-learn pipeline. The tariff is an illustrative
business rule, not a model output. No personal delivery data is persisted.
"""
from pathlib import Path
import html
import math

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="DeliveryIQ | Operations Desk",
                   page_icon="🚚", layout="wide")

st.markdown("""
<style>
:root {color-scheme: light;}
.stApp, [data-testid="stAppViewContainer"] {background:#f4f7fb;color:#172a40;}
[data-testid="stHeader"] {background:rgba(244,247,251,.94);}
[data-testid="stToolbar"] {right:1rem;}
.block-container {max-width:1380px;padding:3.9rem 2.2rem 2rem;}
h1,h2,h3 {color:#15283f !important;letter-spacing:-.035em;}
.stMarkdown p {color:#40546c;}
[data-testid="stForm"] {background:#fff;border:1px solid #dce5ef;border-radius:18px;padding:19px 20px;}
[data-testid="stVerticalBlockBorderWrapper"] {background:#fff;border-color:#dce5ef;border-radius:18px;}
[data-testid="stWidgetLabel"] p {color:#23364d;font-weight:600;font-size:.83rem}
[data-baseweb="select"] > div, [data-baseweb="input"] {background:#f7f9fc;border-color:#dbe5ef;border-radius:10px;color:#23364d;}
[data-baseweb="select"] input, [data-baseweb="input"] input {color:#23364d}
.stNumberInput button {background:#f7f9fc;color:#243d58;}
[data-testid="stFormSubmitButton"] button, .stButton button[kind="primary"] {
 background:#0c766e;color:white;border:1px solid #0c766e;border-radius:11px;
 min-height:46px;font-weight:700;box-shadow:0 4px 12px rgba(12,118,110,.15);}
[data-testid="stFormSubmitButton"] button:hover {background:#095d57;color:white;border-color:#095d57;}
[data-testid="stDownloadButton"] button {border:1px solid #bcd2d6;color:#0d615d;background:#fff;border-radius:10px;min-height:42px;font-weight:650;}
[data-testid="stDownloadButton"] button:hover {background:#effaf8;border-color:#0c766e;}
[data-testid="stSlider"] [role="slider"] {background:#0c766e;border-color:#0c766e;}
[data-testid="stSlider"] [data-testid="stSliderThumbValue"] {color:#0c766e;}
[data-testid="stTabs"] [role="tablist"] {border-bottom:1px solid #dce5ef;gap:20px;}
[data-testid="stTabs"] button[role="tab"] {color:#526982;font-weight:650;padding:0 0 12px;}
[data-testid="stTabs"] button[aria-selected="true"] {color:#0c766e;}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {background:#0c766e;}
.diq-hero {position:relative;overflow:hidden;background:linear-gradient(116deg,#142d46 0%,#1a3652 55%,#0d5d61 100%);
 border-radius:22px;padding:27px 31px;color:white;box-shadow:0 12px 32px rgba(22,45,70,.13);margin-bottom:10px;}
.diq-hero:after {content:"";position:absolute;right:-90px;top:-130px;width:380px;height:380px;border:1px solid rgba(255,255,255,.11);border-radius:50%;box-shadow:0 0 0 45px rgba(255,255,255,.045),0 0 0 91px rgba(255,255,255,.03);pointer-events:none;}
.diq-top {display:flex;align-items:center;justify-content:space-between;gap:10px;position:relative;z-index:1;}
.diq-brand {display:flex;align-items:center;gap:11px;font-weight:800;font-size:25px;letter-spacing:-.8px;}
.diq-logo {display:flex;align-items:center;justify-content:center;width:42px;height:42px;border-radius:13px;background:#91e2cf;color:#153f42;font-weight:900;font-size:22px;}
.diq-thin {font-size:11px;letter-spacing:.12em;text-transform:uppercase;font-weight:650;color:#b9d5e3;}
.diq-badge {background:rgba(137,217,200,.13);border:1px solid rgba(155,231,217,.3);color:#c4f4e8;border-radius:999px;padding:7px 12px;font-weight:700;font-size:11px;white-space:nowrap;}
.diq-headline {font-size:30px;line-height:1.13;font-weight:800;letter-spacing:-1px;margin:16px 0 7px;position:relative;z-index:1;}
.diq-sub {color:#cfdfeb;font-size:14px;line-height:1.5;max-width:720px;position:relative;z-index:1;}
.diq-shell {display:flex;gap:12px;flex-wrap:wrap;margin-top:17px;position:relative;z-index:1;}
.diq-tag {font-size:12px;color:#d5e5f0;background:rgba(255,255,255,.07);border:1px solid rgba(255,255,255,.12);border-radius:7px;padding:6px 10px;}
.diq-kicker {font-size:11px;text-transform:uppercase;font-weight:750;letter-spacing:.12em;color:#0b746d;margin:4px 0 5px}
.diq-section {font-size:21px;font-weight:780;letter-spacing:-.6px;color:#172c42;margin-bottom:3px}
.diq-muted {font-size:12px;line-height:1.5;color:#62758a;margin:0 0 12px}
.diq-card {background:#fff;border:1px solid #dce5ef;border-radius:16px;padding:17px 18px;box-shadow:0 3px 12px rgba(23,42,64,.04);margin-bottom:12px;}
.diq-result {display:grid;grid-template-columns:1.12fr 1fr;gap:12px;margin-bottom:12px}
.diq-value-card {min-width:0;background:#fff;border:1px solid #dce5ef;border-radius:15px;padding:16px 17px;}
.diq-main-card {background:#e5f5f0;border:1px solid #bcdfd5;}
.diq-label {font-size:11px;font-weight:750;letter-spacing:.09em;text-transform:uppercase;color:#4a6378;}
.diq-number {font-size:36px;font-variant-numeric:tabular-nums;font-weight:800;letter-spacing:-1.9px;line-height:1.18;color:#142e43;margin-top:5px;}
.diq-number small {font-size:15px;letter-spacing:0;font-weight:600;color:#597084;}
.diq-minor {font-size:12px;color:#526c7b;margin-top:5px;line-height:1.35;}
.diq-status {border-radius:12px;padding:12px 14px;display:flex;gap:10px;align-items:flex-start;margin-bottom:13px;border:1px solid;}
.diq-status.ok {background:#eefaf5;border-color:#bde7d3;color:#16674f;}
.diq-status.late {background:#fff5e8;border-color:#f4d7a7;color:#875004;}
.diq-status-title {font-weight:780;font-size:14px;}
.diq-status-desc {font-size:12px;line-height:1.5;margin-top:2px;}
.diq-status-icon {font-weight:900;font-size:20px;line-height:1.1;}
.diq-row {display:flex;justify-content:space-between;align-items:center;gap:8px;line-height:1.4;color:#456078;font-size:13px;margin:8px 0;}
.diq-row b {color:#17334c;text-align:right;font-variant-numeric:tabular-nums;}
.diq-bar {height:10px;border-radius:30px;background:#e5edf4;overflow:hidden;margin:9px 0 5px;}
.diq-bar > span {height:100%;display:block;border-radius:30px;}
.diq-divider {border-top:1px solid #e1e8ef;margin:11px 0;}
.diq-note {font-size:12px;line-height:1.5;color:#62758a;margin-top:10px;}
.diq-kpis {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-bottom:14px;}
.diq-kpi {background:#fff;border:1px solid #dce5ef;border-radius:13px;padding:14px 12px;}
.diq-kpi-val {font-size:23px;font-weight:800;color:#19344c;letter-spacing:-.7px;}
.diq-kpi-lbl {font-size:10px;color:#62758a;text-transform:uppercase;letter-spacing:.07em;font-weight:700;}
.diq-traffic-row {display:grid;grid-template-columns:74px 1fr 76px;align-items:center;gap:12px;font-size:12px;margin:10px 0;color:#38546c;}
.diq-traffic-bar {height:9px;background:#edf2f6;border-radius:8px;overflow:hidden;}
.diq-traffic-bar span {display:block;height:100%;border-radius:8px;}
.diq-traffic-row b {text-align:right;font-variant-numeric:tabular-nums;color:#19344c;}
.diq-foot {font-size:11px;line-height:1.5;color:#6a7f94;text-align:center;margin-top:18px;padding:12px;border-top:1px solid #dce5ef}
@media(max-width:700px) {
 .block-container {padding:3.6rem .9rem 1.5rem;}
 .diq-hero {padding:21px 18px;border-radius:16px;}
 .diq-headline {font-size:25px;}
 .diq-brand {font-size:22px;}
 .diq-badge {font-size:10px;padding:6px 8px;}
 .diq-number {font-size:27px;letter-spacing:-1px;}
 .diq-number small {font-size:12px;}
 .diq-value-card {padding:13px;}
 .diq-kpi-val {font-size:20px;}
 .diq-card {padding:15px;}
 [data-testid="stForm"] {padding:14px;}
 [data-testid="stHorizontalBlock"] {flex-wrap:wrap;}
}
</style>
""", unsafe_allow_html=True)

MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"
FEATURES = ["Distance_km", "Preparation_Time_min", "Courier_Experience_yrs",
            "Weather", "Traffic_Level", "Time_of_Day", "Vehicle_Type"]
WEATHERS = ["Clear", "Foggy", "Rainy", "Snowy", "Windy"]
TRAFFIC = ["Low", "Medium", "High"]
TIMES = ["Morning", "Afternoon", "Evening", "Night"]
VEHICLES = ["Bike", "Car", "Scooter"]
DEFAULT = dict(distance=5.0, prep=15, experience=2, weather="Clear",
               traffic="Low", daypart="Morning", vehicle="Bike", sla=60)
PRESETS = {
    "Custom order": DEFAULT,
    "Short city delivery": dict(distance=2.14, prep=25, experience=1,
        weather="Clear", traffic="Low", daypart="Afternoon", vehicle="Bike", sla=60),
    "Long route, high traffic": dict(distance=17.36, prep=24, experience=1,
        weather="Rainy", traffic="High", daypart="Afternoon", vehicle="Bike", sla=60),
    "Foggy evening": dict(distance=1.41, prep=15, experience=0,
        weather="Foggy", traffic="Medium", daypart="Evening", vehicle="Bike", sla=60),
}

@st.cache_resource
def load_model():
    # This is a trusted, bundled artifact created by the team's training notebook.
    return joblib.load(MODEL_PATH)

def model_row(s, traffic=None):
    return pd.DataFrame([{
        "Distance_km": s["distance"],
        "Preparation_Time_min": s["prep"],
        "Courier_Experience_yrs": s["experience"],
        "Weather": s["weather"],
        "Traffic_Level": s["traffic"] if traffic is None else traffic,
        "Time_of_Day": s["daypart"],
        "Vehicle_Type": s["vehicle"],
    }], columns=FEATURES)

def estimate(model, s):
    eta = float(model.predict(model_row(s))[0])
    if not math.isfinite(eta) or eta < 0:
        raise ValueError("Model returned an invalid ETA.")
    traffic_fee = {"Low": 0, "Medium": 10, "High": 20}[s["traffic"]]
    weather_fee = 0 if s["weather"] == "Clear" else 10
    return {
        **s, "eta": eta, "base": 40.0, "distance_fee": 7 * s["distance"],
        "traffic_fee": traffic_fee, "weather_fee": weather_fee,
        "fee": 40 + 7 * s["distance"] + traffic_fee + weather_fee,
    }

def use_preset():
    selected = PRESETS[st.session_state.preset]
    for key, value in selected.items():
        st.session_state[key] = value

def esc(value):
    return html.escape(str(value))

try:
    model = load_model()
except Exception:
    st.error("The trained ETA pipeline could not be loaded. Check that model.pkl is beside app.py and that the training environment matches requirements.txt.")
    st.stop()

for key, value in DEFAULT.items():
    if key not in st.session_state:
        st.session_state[key] = value
if "last_estimate" not in st.session_state:
    try:
        st.session_state.last_estimate = estimate(model, DEFAULT)
    except ValueError:
        st.error("The model could not generate a valid estimate.")
        st.stop()

st.markdown("""
<div class="diq-hero">
 <div class="diq-top">
  <div class="diq-brand"><div class="diq-logo">D<span style="font-size:11px;margin-left:1px">↗</span></div>
  <div>DeliveryIQ<div class="diq-thin">Operations desk</div></div></div>
  <div class="diq-badge">● MODEL READY · DEMO</div>
 </div>
 <div class="diq-headline">Make every delivery count.</div>
 <div class="diq-sub">Estimate arrival time, anticipate SLA misses, and explain delivery fees from one operational workspace.</div>
 <div class="diq-shell"><span class="diq-tag">ETA prediction · Ridge</span><span class="diq-tag">7 order inputs</span><span class="diq-tag">Transparent demo tariff</span></div>
</div>
""", unsafe_allow_html=True)

desk, evidence = st.tabs(["Operations desk", "Model evidence"])
with desk:
    left, right = st.columns([1.0, 1.12], gap="large")
    with left:
        st.markdown('<div class="diq-kicker">01 / Order configuration</div><div class="diq-section">Plan a delivery</div><div class="diq-muted">Enter order conditions or use a preset, then calculate a new estimate.</div>', unsafe_allow_html=True)
        st.selectbox("Scenario preset", list(PRESETS), key="preset", on_change=use_preset)
        with st.form("delivery_form"):
            st.markdown("#### Route & preparation")
            distance = st.number_input("Distance (km)", min_value=0.59, max_value=19.99, step=0.01, format="%.2f", key="distance")
            prep = st.slider("Preparation time (min)", 5, 29, key="prep")
            experience = st.slider("Courier experience (years)", 0, 9, key="experience")
            st.markdown("#### Operating conditions")
            c1, c2 = st.columns(2)
            with c1:
                weather = st.selectbox("Weather", WEATHERS, key="weather")
                daypart = st.selectbox("Time of day", TIMES, key="daypart")
            with c2:
                traffic = st.selectbox("Traffic level", TRAFFIC, key="traffic")
                vehicle = st.selectbox("Vehicle type", VEHICLES, key="vehicle")
            sla = st.slider("Delivery SLA target (min)", 30, 120, key="sla")
            submitted = st.form_submit_button("Calculate delivery estimate →", width="stretch", type="primary")
        if submitted:
            request = dict(distance=distance, prep=prep, experience=experience,
                           weather=weather, traffic=traffic, daypart=daypart,
                           vehicle=vehicle, sla=sla)
            try:
                st.session_state.last_estimate = estimate(model, request)
            except ValueError:
                st.error("The model returned an invalid result. Try another scenario.")
        st.caption("Input ranges reflect the training sample. No personal customer details are collected.")

    with right:
        r = st.session_state.last_estimate
        eta, limit, fee = r["eta"], r["sla"], r["fee"]
        margin = limit - eta
        late = margin < 0
        status = "SLA target exceeded" if late else "Within SLA target"
        status_desc = f"Predicted {abs(margin):.2f} min {'over' if late else 'under'} your selected {limit}-minute target."
        css = "late" if late else "ok"
        icon = "!" if late else "✓"
        fill = "#d38b22" if late else "#0b8b79"
        percent = min(100, max(0, eta / limit * 100))
        st.markdown(f"""
<div class="diq-kicker">02 / Prediction results</div>
<div class="diq-section">Delivery outlook</div>
<div class="diq-muted">Last calculated: {r['distance']:.2f} km · {esc(r['traffic'])} traffic · {esc(r['weather'])} · {esc(r['vehicle'])}</div>
<div class="diq-result">
  <div class="diq-value-card diq-main-card">
    <div class="diq-label">Predicted ETA</div><div class="diq-number">{eta:.2f} <small>min</small></div>
    <div class="diq-minor">Estimated total delivery duration</div>
  </div>
  <div class="diq-value-card">
    <div class="diq-label">Demo delivery fee</div><div class="diq-number">৳{fee:.2f}</div>
    <div class="diq-minor">Illustrative tariff, not an AI output</div>
  </div>
</div>
<div class="diq-status {css}"><div class="diq-status-icon">{icon}</div><div><div class="diq-status-title">{status}</div><div class="diq-status-desc">{status_desc}</div></div></div>
<div class="diq-card">
 <div class="diq-label">SLA target utilization</div>
 <div class="diq-row"><span>ETA compared with time target</span><b>{eta / limit * 100:.0f}% of {limit} min</b></div>
 <div class="diq-bar"><span style="width:{percent:.2f}%;background:{fill}"></span></div>
 <div class="diq-note">This is a time comparison, not a probability of late delivery.</div>
</div>
<div class="diq-card">
 <div class="diq-label">Fee breakdown · BDT</div>
 <div class="diq-row"><span>Base fare</span><b>৳{r['base']:.2f}</b></div>
 <div class="diq-row"><span>Distance ({r['distance']:.2f} km × ৳7)</span><b>৳{r['distance_fee']:.2f}</b></div>
 <div class="diq-row"><span>Traffic surcharge</span><b>৳{r['traffic_fee']:.2f}</b></div>
 <div class="diq-row"><span>Weather surcharge</span><b>৳{r['weather_fee']:.2f}</b></div>
 <div class="diq-divider"></div><div class="diq-row"><span>Estimated demo total</span><b>৳{fee:.2f}</b></div>
</div>
""", unsafe_allow_html=True)
        # Compare real inference for the same order, changing only traffic.
        alternatives = [(level, float(model.predict(model_row(r, traffic=level))[0])) for level in TRAFFIC]
        max_eta = max(1.0, max(v for _, v in alternatives))
        traffic_colors = {"Low": "#20a184", "Medium": "#d8a342", "High": "#df785b"}
        bars = "".join(
            f'<div class="diq-traffic-row"><span>{esc(level)}{" · current" if level == r["traffic"] else ""}</span>'
            f'<div class="diq-traffic-bar"><span style="width:{max(0, min(100, val/max_eta*100)):.2f}%;background:{traffic_colors[level]}"></span></div>'
            f'<b>{val:.2f} min</b></div>' for level, val in alternatives
        )
        st.markdown(f'<div class="diq-card"><div class="diq-label">What-if · traffic sensitivity</div>{bars}<div class="diq-note">Other inputs held fixed. These are model estimates, not causal effects.</div></div>', unsafe_allow_html=True)
        if late:
            action = "Consider notifying the customer and reviewing route or dispatch readiness before promising an ETA."
        elif margin <= 6.17:
            action = "Schedule with caution: the remaining time margin is smaller than the model’s average holdout error."
        else:
            action = "Use the estimate for planning and keep the customer informed if actual conditions change."
        st.markdown(f'<div class="diq-card"><div class="diq-label">Suggested operational action</div><div class="diq-note">{esc(action)} Exact arrival is not guaranteed.</div></div>', unsafe_allow_html=True)
        report = model_row(r).assign(
            Predicted_ETA_min=round(eta, 2), SLA_target_min=limit,
            Predicted_SLA_alert=late, Demo_fee_BDT=round(fee, 2),
            Fee_type="Illustrative rule, not trained prediction"
        )
        st.download_button("Download estimate · CSV", report.to_csv(index=False).encode("utf-8"),
                           file_name="deliveryiq_estimate.csv", mime="text/csv", width="stretch")

with evidence:
    st.markdown('<div class="diq-kicker">03 / Validation</div><div class="diq-section">Model evidence & limitations</div><div class="diq-muted">Reported metrics from the existing team notebook, evaluated on the untouched holdout set.</div>', unsafe_allow_html=True)
    st.markdown("""
<div class="diq-kpis">
 <div class="diq-kpi"><div class="diq-kpi-lbl">Holdout MAE</div><div class="diq-kpi-val">6.17 min</div><div class="diq-note">Mean absolute ETA error</div></div>
 <div class="diq-kpi"><div class="diq-kpi-lbl">Holdout RMSE</div><div class="diq-kpi-val">10.14 min</div><div class="diq-note">Penalizes larger errors</div></div>
 <div class="diq-kpi"><div class="diq-kpi-lbl">Holdout R²</div><div class="diq-kpi-val">0.785</div><div class="diq-note">Explained variation</div></div>
</div>
<div class="diq-card"><div class="diq-label">Model card</div>
<div class="diq-row"><span>Selected estimator</span><b>Ridge regression · alpha 1</b></div>
<div class="diq-row"><span>Training / holdout</span><b>800 / 200 delivery records</b></div>
<div class="diq-row"><span>Validation</span><b>5-fold cross-validation · seed 283</b></div>
<div class="diq-row"><span>Pipeline</span><b>Imputation + scaling + one-hot + Ridge</b></div>
<div class="diq-row"><span>Output</span><b>Predicted delivery duration (minutes)</b></div></div>
""", unsafe_allow_html=True)
    st.markdown("#### Benchmark on the training set")
    st.dataframe(pd.DataFrame({
        "Model": ["Ridge", "Linear regression", "Lasso", "Random forest"],
        "CV MAE (min)": [6.706, 6.706, 7.563, 7.807],
        "CV RMSE (min)": [10.709, 10.710, 11.489, 11.754],
        "CV R²": [0.764, 0.764, 0.728, 0.716],
    }), hide_index=True, width="stretch")
    diagnostics = Path(__file__).resolve().parent / "model_diagnostics.png"
    if diagnostics.is_file():
        st.image(str(diagnostics), caption="Final holdout: actual versus predicted ETA and residuals")
    st.info("Important: this is an academic decision-support prototype. Some long or unusual deliveries are substantially underestimated. The data contains no fee target, no live traffic feed, and no calibrated delay probability. Validate on local operational data before production use.")
    st.markdown("[Project notebook and documentation](https://github.com/sarkerabid21/Food-Delivery-ETA-Dynamic-Fee-Estimator-Regression-) · [Dataset source](https://www.kaggle.com/datasets/denkuznetz/food-delivery-time-prediction)")
st.markdown('<div class="diq-foot">DeliveryIQ · Applied Data Mining team project · Decision support, not a delivery guarantee</div>', unsafe_allow_html=True)
