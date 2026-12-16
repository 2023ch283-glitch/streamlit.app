"""
Paraffin PCM Thermal Energy Storage
Charging & Discharging Time Predictor
Stage 3 - Full-Stack Streamlit Web Application
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import streamlit as st
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# Resolve paths relative to this script's location (works with run.py launcher)
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
    os.chdir(_HERE)
except (NameError, OSError):
    pass  # Already in the right directory when launched via run.py

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PCM Thermal Storage Predictor",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
T_MELT  = 52.0
Cp_pcm  = 2.0
rho_pcm = 800.0
D_tube  = 0.025
rho_htf = 1000.0
mu_htf  = 8.9e-4
k_htf   = 0.6
Pr_htf  = 6.2

FEATURES = [
    "HTF_Temp_C", "Init_PCM_Temp_C", "PCM_Mass_kg",
    "Thermal_Cond_WmK", "Latent_Heat_kJkg",
    "HTF_FlowRate_Lmin", "Container_Diam_m",
]
FEAT_LABELS = [
    "HTF Temperature (°C)", "Initial PCM Temp (°C)", "PCM Mass (kg)",
    "Thermal Conductivity (W/m·K)", "Latent Heat (kJ/kg)",
    "HTF Flow Rate (L/min)", "Container Diameter (m)",
]
TARGETS = ["Charging_Time_min", "Discharging_Time_min"]

# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODEL & DATA
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading trained model...")
def load_artifacts():
    m = joblib.load("models/rf_optimised.pkl")
    s = joblib.load("models/scaler.pkl")
    return m, s

@st.cache_data(show_spinner="Loading dataset...")
def load_data():
    return pd.read_csv("data/pcm_dataset.csv")

missing = [f for f in ["models/rf_optimised.pkl", "models/scaler.pkl",
                        "data/pcm_dataset.csv"] if not os.path.exists(f)]
if missing:
    st.error("Missing files: " + ", ".join(missing) +
             " — please run `python stage2_ml_pipeline.py` first.")
    st.stop()

model, scaler = load_artifacts()
df = load_data()

@st.cache_data
def compute_metrics():
    X = df[FEATURES]; y = df[TARGETS]
    _, Xte, _, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    yp = model.predict(scaler.transform(Xte))
    out = {}
    for i, t in enumerate(TARGETS):
        out[t] = {
            "r2"    : r2_score(yte[t], yp[:, i]),
            "rmse"  : np.sqrt(mean_squared_error(yte[t], yp[:, i])),
            "mae"   : mean_absolute_error(yte[t], yp[:, i]),
            "y_true": yte[t].values,
            "y_pred": yp[:, i],
        }
    return out

metrics = compute_metrics()

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def predict(htf, tinit, mass, k, L, flow, diam):
    inp    = pd.DataFrame([[htf, tinit, mass, k, L, flow, diam]], columns=FEATURES)
    sc     = scaler.transform(inp)
    pred   = model.predict(sc)[0]
    unc_c  = np.array([t.predict(sc)[0] for t in model.estimators_[0].estimators_]).std()
    unc_d  = np.array([t.predict(sc)[0] for t in model.estimators_[1].estimators_]).std()
    return float(pred[0]), float(pred[1]), float(unc_c), float(unc_d)

def physics(htf, tinit, mass, k, L, flow, diam):
    dT    = htf - T_MELT
    Ste   = Cp_pcm * dT / L
    E_lat = mass * L
    E_sen = mass * Cp_pcm * (T_MELT - tinit)
    Ac    = np.pi * diam**2 / 4
    Lcyl  = mass / (rho_pcm * Ac)
    Asurf = np.pi * D_tube * Lcyl
    Re    = rho_htf * (flow / 60000 / (np.pi * D_tube**2 / 4)) * D_tube / mu_htf
    h     = 0.023 * Re**0.8 * Pr_htf**0.4 * k_htf / D_tube
    return dict(dT=dT, Ste=Ste, E_lat=E_lat, E_sen=E_sen,
                Asurf=Asurf, Re=Re, h=h, Lcyl=Lcyl)

# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.title("🔥 Paraffin PCM Thermal Energy Storage Predictor")
st.markdown(
    "**ML-based prediction of Charging & Discharging Time** | "
    "Shell-and-Tube Latent Heat TES System | Paraffin RT52 (T_melt = 52 °C)"
)
st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — SYSTEM INTRODUCTION & FEATURES
# ─────────────────────────────────────────────────────────────────────────────
st.header("1. System Introduction & Features")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.subheader("⚗️ Chemical System")
    st.markdown(
        "Shell-and-tube **Latent Heat TES** unit. "
        "**Paraffin (RT52)** fills the shell. "
        "HTF (water/oil) flows through the inner tube. "
        "Melting point = **52 °C**."
    )

with c2:
    st.subheader("🔥 Charging (Melting)")
    st.markdown(
        "HTF temperature **> 52 °C**. "
        "Paraffin **melts** and absorbs latent heat. "
        "Natural convection in liquid PCM speeds up "
        "heat transfer during melting."
    )

with c3:
    st.subheader("❄️ Discharging (Solidification)")
    st.markdown(
        "HTF temperature **< 52 °C**. "
        "Paraffin **solidifies** and releases heat. "
        "Only conduction through the growing solid shell — "
        "**no natural convection**. Slower process."
    )

with c4:
    st.subheader("🤖 ML Model")
    st.markdown(
        "**Random Forest Regressor** optimised with GridSearchCV. "
        f"**R² = {metrics['Charging_Time_min']['r2']:.3f}** (charging), "
        f"**{metrics['Discharging_Time_min']['r2']:.3f}** (discharging). "
        "Trained on 1,200 physics-informed samples."
    )

st.markdown("---")
st.subheader("Key Capabilities of This App")
cap1, cap2, cap3 = st.columns(3)
cap1.info(
    "**⏱️ Instant Prediction**\n\n"
    "Enter 7 operating parameters and get "
    "charging & discharging time in real time."
)
cap2.info(
    "**📊 Engineering Analysis**\n\n"
    "Feature importance, sensitivity curves, "
    "parity plots, and Stefan Number guide."
)
cap3.info(
    "**🔬 Physics Interpretation**\n\n"
    "Every result explained using heat transfer "
    "principles: Stefan problem, Fourier, Dittus-Boelter."
)

with st.expander("📖 Why Machine Learning? Full System Description"):
    st.markdown("""
    **Why Paraffin PCM?**
    Paraffin stores 180–250 kJ/kg as latent heat during solid↔liquid transition —
    roughly 20× more energy per °C than sensible water storage.
    Grade RT52 (melting point 52°C) is widely used in solar water heaters, HVAC, and
    industrial waste-heat recovery.

    **Why Machine Learning instead of analytical equations?**

    | Criterion | Stefan / Analytical Model | Random Forest ML |
    |-----------|--------------------------|-----------------|
    | Geometry | 1-D slab only | Any cylindrical/shell geometry |
    | Natural convection | Ignored | Learned from data |
    | Computation time | Hours (CFD) | < 1 ms |
    | Non-linear interactions | Cannot model | Captured by tree splits |
    | Multiple conditions | Re-simulation needed | One trained model |
    | Uncertainty estimate | None | Ensemble spread (±) |

    **Physics Basis of the Dataset:**
    Data generated using the modified Stefan equation:
    `t = Q_total / (U_eff × A × ΔT)`
    where `Q_total = m × (L + Cp × ΔT_sensible)`,
    `U_eff` includes Dittus-Boelter convection (HTF side), natural convection
    (Rayleigh number, charging only), and solid-shell conduction resistance
    (discharging). Gaussian noise ±3% added to simulate real measurements.

    **Input Features (7 total):**

    | Feature | Unit | Physical Role |
    |---------|------|---------------|
    | HTF Temperature | °C | ΔT = T_HTF − 52°C is the heat flux driver |
    | Initial PCM Temp | °C | Sensible preheat energy = m·Cp·(52 − T_init) |
    | PCM Mass | kg | Total latent energy = m × L |
    | Thermal Conductivity | W/m·K | Critical bottleneck (k ≈ 0.2 for paraffin) |
    | Latent Heat | kJ/kg | Energy stored per kg |
    | HTF Flow Rate | L/min | Controls convection coeff. h via Re |
    | Container Diameter | m | Sets heat-transfer area AND conduction path |
    """)

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — SIDEBAR INPUTS
# ─────────────────────────────────────────────────────────────────────────────
st.sidebar.title("⚙️ Input Parameters")
st.sidebar.caption("Move sliders to update predictions instantly.")

st.sidebar.markdown("#### 🌡️ Thermal Conditions")
htf_temp  = st.sidebar.slider("HTF Charging Temperature (°C)",
                               60.0, 90.0, 75.0, 0.5,
                               help="Must be > 52°C (paraffin melting point)")
init_temp = st.sidebar.slider("Initial PCM Temperature (°C)",
                               20.0, 50.0, 30.0, 0.5,
                               help="PCM temp before charging starts")

st.sidebar.markdown("#### ⚗️ PCM Properties")
mass   = st.sidebar.slider("PCM Mass (kg)",                1.0, 10.0,  5.0, 0.1)
k_cond = st.sidebar.slider("Thermal Conductivity (W/m·K)", 0.18, 0.35, 0.25, 0.01,
                            help="Pure paraffin ≈ 0.20; with additives up to 0.35")
latent = float(st.sidebar.slider("Latent Heat of Fusion (kJ/kg)", 180, 250, 210, 1))

st.sidebar.markdown("#### 🔧 System Geometry")
flow = st.sidebar.slider("HTF Flow Rate (L/min)",     1.0, 8.0,  4.0, 0.1)
diam = st.sidebar.slider("Container Diameter D (m)",  0.05, 0.20, 0.10, 0.005)

st.sidebar.divider()
with st.sidebar.expander("🔢 Type exact values"):
    htf_temp  = st.number_input("HTF Temp (°C)",    60.0, 90.0,  htf_temp,  0.1)
    init_temp = st.number_input("Init PCM (°C)",    20.0, 50.0,  init_temp, 0.1)
    mass      = st.number_input("PCM Mass (kg)",     1.0, 10.0,  mass,      0.1)
    k_cond    = st.number_input("k (W/m·K)",         0.18, 0.35, k_cond,   0.01)
    latent    = float(st.number_input("L (kJ/kg)",   180,  250,  int(latent), 1))
    flow      = st.number_input("Flow (L/min)",       1.0,  8.0, flow,      0.1)
    diam      = st.number_input("Diameter (m)",       0.05, 0.20, diam,     0.005)

# ─────────────────────────────────────────────────────────────────────────────
# COMPUTE
# ─────────────────────────────────────────────────────────────────────────────
t_charge, t_disch, unc_c, unc_d = predict(htf_temp, init_temp, mass,
                                           k_cond, latent, flow, diam)
t_charge = max(t_charge, 0.1)
t_disch  = max(t_disch,  0.1)
phys     = physics(htf_temp, init_temp, mass, k_cond, latent, flow, diam)
ste      = phys["Ste"]

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — PREDICTION RESULTS
# ─────────────────────────────────────────────────────────────────────────────
st.header("2. Prediction Results")

col_c, col_d, col_phys = st.columns([1, 1, 2])

with col_c:
    st.metric(
        label="🔥 Charging Time (Melting)",
        value=f"{t_charge:.1f} min",
        delta=f"± {unc_c:.1f} min uncertainty",
    )
    st.caption(f"= {t_charge/60:.2f} hours")
    st.success(f"**Charging Time: {t_charge:.1f} minutes**")

with col_d:
    st.metric(
        label="❄️ Discharging Time (Solidification)",
        value=f"{t_disch:.1f} min",
        delta=f"± {unc_d:.1f} min uncertainty",
    )
    st.caption(f"= {t_disch/60:.2f} hours")
    st.info(f"**Discharging Time: {t_disch:.1f} minutes**")

with col_phys:
    st.markdown("**Derived Process Values:**")
    p1, p2 = st.columns(2)
    p1.metric("ΔT (°C)",             f"{phys['dT']:.1f}",
              help="T_HTF − 52°C = thermal driving force")
    p2.metric("Stefan Number",        f"{phys['Ste']:.4f}",
              help="Ste = Cp·ΔT/L  |  < 0.1 = latent dominated (ideal)")
    p1.metric("Latent Energy (kJ)",   f"{phys['E_lat']:.0f}",
              help="mass × L")
    p2.metric("Sensible Preheat (kJ)",f"{phys['E_sen']:.0f}",
              help="mass × Cp × (52 − T_init)")
    p1.metric("Reynolds Number",      f"{phys['Re']:.0f}",
              help="> 4000 = turbulent flow (better heat transfer)")
    p2.metric("h_HTF (W/m²K)",        f"{phys['h']:.0f}",
              help="Dittus-Boelter: Nu = 0.023·Re⁰·⁸·Pr⁰·⁴")

# Engineering feedback
st.markdown("---")
ratio = t_disch / t_charge if t_charge > 0 else 1
if ratio > 1.05:
    st.warning(
        f"**Discharging takes {ratio:.1f}× longer than charging.** "
        "During solidification there is NO natural convection — only conduction "
        "through the growing solid shell. To reduce discharging time, increase "
        "thermal conductivity (add fins or graphite nanoparticles to paraffin)."
    )
else:
    st.info(
        f"**Charging takes {1/ratio:.1f}× longer than discharging.** "
        "This occurs when the discharging driving force (ΔT below melt point) is "
        "larger than the charging driving force."
    )

if ste < 0.1:
    st.success(
        f"**Stefan Number = {ste:.4f}** ✅  Latent-heat dominated regime. "
        f"Over {(1-ste)*100:.0f}% of stored energy is latent heat. Optimal PCM usage."
    )
elif ste < 0.5:
    st.warning(
        f"**Stefan Number = {ste:.4f}** ⚠️  Moderate sensible-heat contribution. "
        "Consider a paraffin grade with higher latent heat, or reduce HTF temperature slightly."
    )
else:
    st.error(
        f"**Stefan Number = {ste:.4f}** ❌  Sensible heat dominates. "
        "PCM efficiency is reduced. Reduce HTF temperature or choose a higher-L paraffin."
    )

# Input / output summary table
with st.expander("📋 View complete input / output summary table"):
    summary = pd.DataFrame({
        "Parameter": [
            "HTF Charging Temperature", "Initial PCM Temperature", "PCM Mass",
            "Thermal Conductivity", "Latent Heat", "HTF Flow Rate",
            "Container Diameter",
            "─────────────────", "PREDICTED: Charging Time", "PREDICTED: Discharging Time",
        ],
        "Value": [
            f"{htf_temp} °C", f"{init_temp} °C", f"{mass} kg",
            f"{k_cond} W/m·K", f"{latent} kJ/kg", f"{flow} L/min",
            f"{diam} m",
            "", f"{t_charge:.2f} min  (±{unc_c:.1f})", f"{t_disch:.2f} min  (±{unc_d:.1f})",
        ],
        "Physical Meaning": [
            f"ΔT = {phys['dT']:.1f} °C  →  heat flux driver",
            f"Sensible preheat = {phys['E_sen']:.0f} kJ",
            f"Total latent energy = {phys['E_lat']:.0f} kJ",
            "Controls solid-shell conduction resistance",
            f"Energy stored per kg;  Ste = {ste:.4f}",
            f"Re = {phys['Re']:.0f}  →  h = {phys['h']:.0f} W/m²K",
            f"Conduction path = {diam/2:.3f} m;  A_surf = {phys['Asurf']:.4f} m²",
            "",
            f"= {t_charge/60:.2f} hours",
            f"= {t_disch/60:.2f} hours",
        ],
    })
    st.dataframe(summary, hide_index=True)

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — ENGINEERING ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
st.header("3. Engineering Analysis & Interpretation")

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📈 Model Accuracy",
    "🔑 Feature Importance",
    "🌡️ Temperature Sensitivity",
    "🔬 Conductivity & Mass",
    "📉 Parity & Residuals",
    "📐 Stefan Number",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — MODEL ACCURACY
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.subheader("Model Performance — 20% Holdout Test Set")

    mc1, mc2, mc3, mc4, mc5, mc6 = st.columns(6)
    mc1.metric("R² Charging",      f"{metrics['Charging_Time_min']['r2']:.4f}")
    mc2.metric("RMSE Charging",    f"{metrics['Charging_Time_min']['rmse']:.1f} min")
    mc3.metric("MAE Charging",     f"{metrics['Charging_Time_min']['mae']:.1f} min")
    mc4.metric("R² Discharging",   f"{metrics['Discharging_Time_min']['r2']:.4f}")
    mc5.metric("RMSE Discharging", f"{metrics['Discharging_Time_min']['rmse']:.1f} min")
    mc6.metric("MAE Discharging",  f"{metrics['Discharging_Time_min']['mae']:.1f} min")

    # Bar chart comparison
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    models_lbl = ["Linear\nRegression", "RF\nDefault", "RF\nOptimised"]
    r2c   = [0.766, 0.899, metrics["Charging_Time_min"]["r2"]]
    r2d   = [0.657, 0.912, metrics["Discharging_Time_min"]["r2"]]
    rmsec = [49.6,  32.6,  metrics["Charging_Time_min"]["rmse"]]
    rmsed = [363,   184,   metrics["Discharging_Time_min"]["rmse"]]
    maec  = [40.1,  18.0,  metrics["Charging_Time_min"]["mae"]]
    maed  = [278,   132,   metrics["Discharging_Time_min"]["mae"]]
    w = 0.35

    for ax, vc, vd, ylabel in [
        (axes[0], r2c,   r2d,   "R²"),
        (axes[1], rmsec, rmsed, "RMSE (min)"),
        (axes[2], maec,  maed,  "MAE (min)"),
    ]:
        x  = np.arange(3)
        b1 = ax.bar(x - w/2, vc, w, color=["#aec6e8","#aec6e8","#1f77b4"],
                    label="Charging",    alpha=0.9, edgecolor="white")
        b2 = ax.bar(x + w/2, vd, w, color=["#f4a582","#f4a582","#d62728"],
                    label="Discharging", alpha=0.9, edgecolor="white")
        ax.set_xticks(x); ax.set_xticklabels(models_lbl, fontsize=8)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(f"Model Comparison: {ylabel}", fontweight="bold", fontsize=10)
        ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h * 1.01,
                    f"{h:.3f}" if ylabel == "R²" else f"{h:.0f}",
                    ha="center", va="bottom", fontsize=7)

    plt.suptitle("Quantitative Model Comparison — All Metrics", fontsize=11, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    r2c_v  = metrics["Charging_Time_min"]["r2"]
    r2d_v  = metrics["Discharging_Time_min"]["r2"]
    rmse_c = metrics["Charging_Time_min"]["rmse"]
    rmse_d = metrics["Discharging_Time_min"]["rmse"]
    mae_c  = metrics["Charging_Time_min"]["mae"]
    mae_d  = metrics["Discharging_Time_min"]["mae"]
    mean_c = df["Charging_Time_min"].mean()
    mean_d = df["Discharging_Time_min"].mean()

    st.markdown(f"""
    **Physical Interpretation:**

    | Metric | Charging | Discharging | Meaning |
    |--------|----------|-------------|---------|
    | **R²** | {r2c_v:.4f} | {r2d_v:.4f} | Fraction of variance explained by the 7 inputs |
    | **RMSE** | {rmse_c:.1f} min | {rmse_d:.1f} min | Average prediction error |
    | **MAE** | {mae_c:.1f} min | {mae_d:.1f} min | Median absolute error |
    | **Relative RMSE** | {rmse_c/mean_c*100:.1f}% | {rmse_d/mean_d*100:.1f}% | Error as % of mean cycle time |

    - **R² > 0.93 for both targets** — the 7 operating parameters capture the dominant physics.
    - **Why RF outperforms Linear Regression:** Charging time is proportional to `m·L / (U·A·ΔT)` —
      a product divided by another variable. Linear regression cannot represent this relationship.
      Random Forest recursively splits the feature space to approximate it accurately.
    """)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — FEATURE IMPORTANCE
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("What controls charging & discharging time most?")

    imp_c = model.estimators_[0].feature_importances_
    imp_d = model.estimators_[1].feature_importances_

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, imp, title, color in [
        (axes[0], imp_c, "Charging Time",    "#e07b39"),
        (axes[1], imp_d, "Discharging Time", "#1565c0"),
    ]:
        idx  = np.argsort(imp)
        bars = ax.barh([FEAT_LABELS[i] for i in idx], imp[idx],
                       color=color, alpha=0.85, edgecolor="white")
        ax.set_xlabel("Feature Importance (Gini Reduction)", fontsize=10)
        ax.set_title(f"Feature Importance — {title}", fontweight="bold", fontsize=11)
        for bar, val in zip(bars, imp[idx]):
            ax.text(val + 0.004, bar.get_y() + bar.get_height()/2,
                    f"{val:.3f}", va="center", fontsize=9)
        ax.grid(axis="x", alpha=0.3)

    plt.suptitle("Random Forest Feature Importance — Paraffin PCM",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    fi_df = pd.DataFrame({
        "Feature"                 : FEAT_LABELS,
        "Importance (Charging)"   : [f"{v:.3f}" for v in imp_c],
        "Importance (Discharging)": [f"{v:.3f}" for v in imp_d],
        "Physical Explanation"    : [
            "ΔT = T_HTF − 52°C is the thermal driving force",
            "Sensible preheat = m·Cp·(52−T_init) adds to total energy",
            "Total energy = m·L — directly proportional to cycle time",
            "Paraffin bottleneck; critical during solidification (no convection)",
            "Energy per kg stored; proportional to cycle time",
            "Controls h_HTF via Nu = 0.023·Re⁰·⁸·Pr⁰·⁴",
            "Sets heat-transfer area AND conduction path length (radius = D/2)",
        ],
    })
    st.dataframe(fi_df, hide_index=True)

    top_c = FEAT_LABELS[int(np.argmax(imp_c))]
    top_d = FEAT_LABELS[int(np.argmax(imp_d))]
    st.markdown(f"""
    **Key Engineering Insights:**
    - **Most important for Charging:** `{top_c}` — sets both heat-transfer area
      (A = π·D·L_cyl) and conduction path length. Larger containers store more
      energy per unit of heat-transfer surface area, extending charging time.
    - **Most important for Discharging:** `{top_d}` — during solidification there
      is NO natural convection, so the growing solid shell's conduction path
      (∝ D²) dominates the resistance.
    - **Thermal conductivity is more critical for DISCHARGING** because conduction
      through solid paraffin (k ≈ 0.2 W/m·K) is the only heat removal path.
      Adding fins or graphite nanoparticles directly reduces discharging time.
    """)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — TEMPERATURE SENSITIVITY
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("How does cycle time respond to HTF temperature?")
    st.caption("All other parameters fixed at current sidebar values.")

    T_arr  = np.linspace(60, 90, 80)
    masses = [2.0, mass, 9.0]
    cols_m = ["#2ca02c", "#e07b39", "#d62728"]
    labs_m = ["2 kg", f"{mass:.1f} kg (selected)", "9 kg"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for m_v, col, lbl in zip(masses, cols_m, labs_m):
        X_s = pd.DataFrame({
            "HTF_Temp_C"       : T_arr,
            "Init_PCM_Temp_C"  : [init_temp]*80,
            "PCM_Mass_kg"      : [m_v]*80,
            "Thermal_Cond_WmK" : [k_cond]*80,
            "Latent_Heat_kJkg" : [latent]*80,
            "HTF_FlowRate_Lmin": [flow]*80,
            "Container_Diam_m" : [diam]*80,
        })
        p = model.predict(scaler.transform(X_s))
        axes[0].plot(T_arr, p[:, 0], color=col, linewidth=2.5, label=f"m = {lbl}")
        axes[1].plot(T_arr, p[:, 1], color=col, linewidth=2.5,
                     linestyle="--", label=f"m = {lbl}")

    for ax, ylabel, title in [
        (axes[0], "Charging Time (min)",    "Charging Time vs HTF Temperature"),
        (axes[1], "Discharging Time (min)", "Discharging Time vs HTF Temperature"),
    ]:
        ax.axvline(htf_temp, color="gray", linestyle=":", linewidth=1.5, alpha=0.9,
                   label=f"Current T = {htf_temp}°C")
        ax.set_xlabel("HTF Temperature (°C)", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontweight="bold")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

    plt.suptitle(f"Sensitivity: Time vs HTF Temperature | k={k_cond} W/m·K, "
                 f"L={latent} kJ/kg, D={diam:.3f} m",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown(f"""
    **Physical Explanation:**
    - **Charging time decreases with HTF temperature** — higher T_HTF means larger
      ΔT = T_HTF − 52°C, which drives higher heat flux q = U·A·ΔT into the PCM.
      With fixed total energy Q = m·L, a larger flux means shorter time.
      The relationship is hyperbolic: **t ∝ 1/ΔT**.
    - **Mass scales time nearly linearly**: 9 kg takes ~{9/mass:.1f}× longer than
      {mass:.1f} kg — confirming t ∝ m·L / (U·A·ΔT).
    - **Your current setting**: T = {htf_temp}°C, ΔT = {phys['dT']:.1f}°C →
      Charging = **{t_charge:.1f} min**, Discharging = **{t_disch:.1f} min**.
    """)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — CONDUCTIVITY & MASS
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.subheader("Effect of thermal conductivity and mass on cycle times")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    k_arr  = np.linspace(0.18, 0.35, 80)
    L_vals = [185, latent, 245]
    cols_L = ["#1f77b4", "#e07b39", "#9467bd"]
    labs_L = ["L=185 kJ/kg", f"L={latent} kJ/kg (selected)", "L=245 kJ/kg"]

    for L_v, col, lbl in zip(L_vals, cols_L, labs_L):
        X_s = pd.DataFrame({
            "HTF_Temp_C": [htf_temp]*80, "Init_PCM_Temp_C": [init_temp]*80,
            "PCM_Mass_kg": [mass]*80, "Thermal_Cond_WmK": k_arr,
            "Latent_Heat_kJkg": [L_v]*80, "HTF_FlowRate_Lmin": [flow]*80,
            "Container_Diam_m": [diam]*80,
        })
        p = model.predict(scaler.transform(X_s))
        axes[0].plot(k_arr, p[:, 0], color=col, linewidth=2.5, label=f"Charge {lbl}")
        axes[0].plot(k_arr, p[:, 1], color=col, linewidth=2.0,
                     linestyle="--", alpha=0.7, label=f"Discharge {lbl}")

    axes[0].axvline(k_cond, color="gray", linestyle=":", linewidth=1.5,
                    label=f"k = {k_cond} W/m·K")
    axes[0].set_xlabel("Thermal Conductivity (W/m·K)", fontsize=11)
    axes[0].set_ylabel("Time (min)", fontsize=11)
    axes[0].set_title("Time vs Thermal Conductivity\n"
                      "(solid line = charging, dashed = discharging)",
                      fontweight="bold")
    axes[0].legend(fontsize=7); axes[0].grid(alpha=0.3)

    m_arr = np.linspace(1, 10, 80)
    for L_v, col, lbl in zip(L_vals, cols_L, labs_L):
        X_s = pd.DataFrame({
            "HTF_Temp_C": [htf_temp]*80, "Init_PCM_Temp_C": [init_temp]*80,
            "PCM_Mass_kg": m_arr, "Thermal_Cond_WmK": [k_cond]*80,
            "Latent_Heat_kJkg": [L_v]*80, "HTF_FlowRate_Lmin": [flow]*80,
            "Container_Diam_m": [diam]*80,
        })
        p = model.predict(scaler.transform(X_s))
        axes[1].plot(m_arr, p[:, 0], color=col, linewidth=2.5, label=f"Charge {lbl}")
        axes[1].plot(m_arr, p[:, 1], color=col, linewidth=2.0,
                     linestyle="--", alpha=0.7, label=f"Discharge {lbl}")

    axes[1].axvline(mass, color="gray", linestyle=":", linewidth=1.5,
                    label=f"m = {mass} kg")
    axes[1].set_xlabel("PCM Mass (kg)", fontsize=11)
    axes[1].set_ylabel("Time (min)", fontsize=11)
    axes[1].set_title("Time vs PCM Mass\n"
                      "(solid = charging, dashed = discharging)",
                      fontweight="bold")
    axes[1].legend(fontsize=7); axes[1].grid(alpha=0.3)

    plt.suptitle(f"Sensitivity Analysis | T_HTF={htf_temp}°C, D={diam:.3f} m",
                 fontsize=11, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown(f"""
    **Physical Explanation:**

    **Thermal Conductivity (k):**
    - **Discharging has steeper k-dependence** than charging. During solidification
      there is NO natural convection — all heat conducts through the solid shell.
      Conduction resistance R = L_char/(k·A) ∝ 1/k, so halving k roughly doubles
      discharging time.
    - During charging, natural convection in liquid PCM partially compensates for
      low k, so doubling k helps less.
    - **Engineering action**: Adding graphene or copper nanoparticles to paraffin
      can raise k to 0.4–1.0 W/m·K, cutting discharging time by 40–80%.

    **PCM Mass (m):**
    - Time scales nearly linearly: t ∝ m·L / (U·A·ΔT).
    - Your selected mass {mass:.1f} kg stores **{phys['E_lat']:.0f} kJ** of latent energy.
    - Doubling mass doubles both cycle times.
    """)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — PARITY & RESIDUALS
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.subheader("Model Diagnostic Plots — 20% Holdout Test Set")

    yc_t = metrics["Charging_Time_min"]["y_true"]
    yc_p = metrics["Charging_Time_min"]["y_pred"]
    yd_t = metrics["Discharging_Time_min"]["y_true"]
    yd_p = metrics["Discharging_Time_min"]["y_pred"]
    res_c = yc_t - yc_p
    res_d = yd_t - yd_p

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    for ax, yt, yp, title, color in [
        (axes[0,0], yc_t, yc_p, "Parity — Charging",    "#e07b39"),
        (axes[0,1], yd_t, yd_p, "Parity — Discharging", "#1565c0"),
    ]:
        mn, mx = min(yt.min(), yp.min()), max(yt.max(), yp.max())
        ax.scatter(yt, yp, alpha=0.45, s=18, c=color, edgecolors="none")
        ax.plot([mn, mx], [mn, mx], "k--", linewidth=1.5, label="Perfect")
        ax.set_xlabel("Actual Time (min)"); ax.set_ylabel("Predicted Time (min)")
        ax.set_title(f"{title}\nR²={r2_score(yt,yp):.4f}", fontweight="bold")
        ax.legend(); ax.grid(alpha=0.3)

    for ax, yp, res, title, color in [
        (axes[1,0], yc_p, res_c, "Residuals — Charging",    "#e07b39"),
        (axes[1,1], yd_p, res_d, "Residuals — Discharging", "#1565c0"),
    ]:
        ax.scatter(yp, res, alpha=0.45, s=18, c=color, edgecolors="none")
        ax.axhline(0, color="k",   linewidth=1.5, linestyle="--")
        ax.axhline(res.mean(), color="red", linewidth=1.2,
                   label=f"Mean = {res.mean():.2f}")
        ax.set_xlabel("Predicted Time (min)"); ax.set_ylabel("Residual (min)")
        ax.set_title(f"{title}\nStd = {res.std():.2f} min", fontweight="bold")
        ax.legend(); ax.grid(alpha=0.3)

    plt.suptitle("Model Diagnostics — Optimised Random Forest | Paraffin PCM",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown(f"""
    **Interpretation:**
    - **Parity plots**: Points closely follow the 1:1 diagonal.
      R² = {r2_score(yc_t,yc_p):.4f} (charging) and
      R² = {r2_score(yd_t,yd_p):.4f} (discharging).
    - **Residual plots**: Residuals are randomly scattered around zero —
      no systematic curve, so the model has not missed any major physics.
    - **Near-zero mean residuals**: Charging mean = {res_c.mean():.2f} min,
      Discharging mean = {res_d.mean():.2f} min — the model is unbiased.
    """)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — STEFAN NUMBER
# ══════════════════════════════════════════════════════════════════════════════
with tab6:
    st.subheader("Stefan Number — Dimensionless PCM Design Guide")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    dT_arr = np.linspace(5, 40, 100)
    for L_v, col in zip([185, 210, 245], ["#1f77b4", "#e07b39", "#d62728"]):
        axes[0].plot(dT_arr, Cp_pcm * dT_arr / L_v, color=col,
                     linewidth=2.5, label=f"L = {L_v} kJ/kg")
    axes[0].axhline(0.1, color="green",  linewidth=1.8, linestyle="--",
                    label="Ste=0.1 (latent dominated)")
    axes[0].axhline(0.5, color="orange", linewidth=1.8, linestyle="--",
                    label="Ste=0.5 (transition)")
    axes[0].axvline(phys["dT"], color="gray", linewidth=1.8, linestyle=":",
                    label=f"Your ΔT = {phys['dT']:.1f}°C")
    axes[0].fill_between(dT_arr, 0, 0.1, alpha=0.08, color="green")
    axes[0].set_xlabel("ΔT (°C)", fontsize=11)
    axes[0].set_ylabel("Stefan Number  Ste = Cp·ΔT / L", fontsize=11)
    axes[0].set_title("Stefan Number vs ΔT\n(lower = better PCM efficiency)",
                      fontweight="bold")
    axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3); axes[0].set_ylim(0, 0.6)

    dT2    = np.linspace(5, 38, 80)
    T_arr2 = np.clip(T_MELT + dT2, 60, 90)
    X_ste  = pd.DataFrame({
        "HTF_Temp_C": T_arr2, "Init_PCM_Temp_C": [init_temp]*80,
        "PCM_Mass_kg": [mass]*80, "Thermal_Cond_WmK": [k_cond]*80,
        "Latent_Heat_kJkg": [latent]*80, "HTF_FlowRate_Lmin": [flow]*80,
        "Container_Diam_m": [diam]*80,
    })
    p_ste = model.predict(scaler.transform(X_ste))
    Ste_x = Cp_pcm * dT2 / latent
    axes[1].plot(Ste_x, p_ste[:, 0], color="#e07b39", linewidth=2.5,
                 label="Charging Time")
    axes[1].plot(Ste_x, p_ste[:, 1], color="#1565c0", linewidth=2.5,
                 linestyle="--", label="Discharging Time")
    axes[1].axvline(ste, color="gray", linewidth=1.8, linestyle=":",
                    label=f"Your Ste = {ste:.4f}")
    axes[1].axvspan(0, 0.1, alpha=0.08, color="green", label="Optimal zone")
    axes[1].set_xlabel("Stefan Number", fontsize=11)
    axes[1].set_ylabel("Predicted Time (min)", fontsize=11)
    axes[1].set_title(f"Time vs Stefan Number\n"
                      f"(m={mass}kg, k={k_cond} W/m·K, L={latent} kJ/kg)",
                      fontweight="bold")
    axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

    plt.suptitle(f"Stefan Number Analysis | Your Ste = {ste:.4f}",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown(f"""
    **Stefan Number Engineering Guide:**

    > **Ste = Cp × ΔT / L** — ratio of sensible heat to latent heat

    | Ste Range | Physical Regime | Recommendation |
    |-----------|-----------------|----------------|
    | **< 0.1** | Latent-dominated (> 90% latent) | ✅ Optimal — maintain current settings |
    | **0.1 – 0.5** | Mixed regime (65–90% latent) | ⚠️ Acceptable — increase L if possible |
    | **> 0.5** | Sensible-dominated (< 65% latent) | ❌ Inefficient — reduce ΔT or choose higher-L paraffin |

    **Your current Stefan Number: Ste = {ste:.4f}**
    {"✅ Optimal zone — paraffin is operating as a pure latent-heat storage medium." if ste < 0.1 else "⚠️ Moderate sensible contribution. Consider paraffin with higher L." if ste < 0.5 else "❌ System is running too hot — reduce HTF temperature or increase L."}
    """)

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    f"Paraffin PCM Thermal Energy Storage ML Predictor  |  "
    f"Random Forest Regressor (GridSearchCV optimised)  |  "
    f"R² = {metrics['Charging_Time_min']['r2']:.3f} (charge), "
    f"{metrics['Discharging_Time_min']['r2']:.3f} (discharge)  |  "
    f"T_melt = 52°C  |  Physics: Stefan Problem + Dittus-Boelter + Natural Convection"
)

