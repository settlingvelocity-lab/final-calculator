# -*- coding: utf-8 -*-
"""
Settling-velocity prediction web app (Streamlit).
Outputs: single-particle velocity (D50), effective diameter D_eff, and final GROUP velocity.
Auto: concentration (mass + container), fluid props (water/glycerin + T), y=a*c^b correction.
Files needed: streamlit_app.py, gpr_calculator.py, calculator_refitted_Deff.py,
              fluid_props.py, gpr_residual_model.joblib, requirements.txt
"""
import streamlit as st
from gpr_calculator import predict_settling_velocity
from calculator_refitted_Deff import calc_single_velocity_from_re_cd
from fluid_props import get_fluid_props, volumetric_concentration, concentration_correction

RANGES = {
    "D10 (mm)": (0.20, 16.5), "D50 (mm)": (0.69, 17.5), "Cu (-)": (1.18, 7.25),
    "CSF (-)": (0.52, 1.00), "rho_s (kg/m3)": (2430, 2650), "c (-)": (0.0019, 0.0113),
}

st.set_page_config(page_title="Settling-Velocity Predictor", page_icon="🌊", layout="wide")

# ---------- theme: black/white + sky-blue accent ----------
st.markdown("""
<style>
:root { --accent:#38b6ff; }
.stApp { background:#ffffff; color:#111827; }
section[data-testid="stSidebar"] { background:#f7fbff; border-right:1px solid #e5eef5; }
h1,h2,h3,h4 { color:#0b1f2a !important; letter-spacing:-.01em; }
.stButton>button {
    background:var(--accent); color:#fff; border:none; border-radius:10px;
    font-weight:600; padding:.55rem 1rem;
}
.stButton>button:hover { background:#1aa1f0; color:#fff; }
[data-testid="stMetric"] {
    background:#f7fbff; border:1px solid #e1eef7; border-radius:12px; padding:14px 16px;
}
[data-testid="stMetricValue"] { color:#0b6ea8; }
div[data-testid="stNumberInput"] input { border-radius:8px; }
hr { border-color:#e5eef5; }
.guide { background:#f7fbff; border:1px solid #e1eef7; border-radius:12px; padding:14px 16px; }
.range-ok  { color:#0b6ea8; }
.range-bad { color:#c0392b; font-weight:600; }
a, .accent { color:var(--accent); }
</style>
""", unsafe_allow_html=True)

st.title("🌊 Settling-Velocity Predictor")
st.caption("Hybrid physics + machine learning for sandy soils · "
           "single particle → effective diameter → GPR residual → concentration correction")

left, right = st.columns([1.05, 1])

with left:
    st.subheader("Inputs")

    fluid = st.selectbox("Fluid", ["water", "glycerin"],
                         help="Carrier fluid. Density and viscosity are computed automatically from the temperature below.")
    T = st.number_input("Temperature (°C)", 0.0, 40.0, 20.0, 0.5,
                        help="Fluid temperature. Sets ρ_w (density) and ν (kinematic viscosity) automatically. Range 0–40 °C.")
    rho_w, nu = get_fluid_props(fluid, T)
    st.caption(f"→ ρ_w = **{rho_w:.1f} kg/m³**,  ν = **{nu:.3e} m²/s**")

    c1, c2 = st.columns(2)
    with c1:
        D10 = st.number_input("D₁₀ (mm)", 0.001, 100.0, 0.62, 0.01, format="%.3f",
                              help="Grain size at 10% passing (fine fraction). Drives the PSD effect.")
        D50 = st.number_input("D₅₀ (mm)", 0.001, 100.0, 0.72, 0.01, format="%.3f",
                              help="Median grain size (50% passing). Reference size for the single-particle velocity.")
        Cu  = st.number_input("Cᵤ (-)", 1.0, 20.0, 1.19, 0.01, format="%.2f",
                              help="Uniformity coefficient D60/D10. Larger = wider (well-graded) distribution.")
    with c2:
        CSF = st.number_input("CSF (-)", 0.1, 1.0, 0.67, 0.01,
                              help="Corey shape factor c/√(ab). 1.0 = sphere; smaller = more angular/flat (more drag).")
        rho_s = st.number_input("ρ_s (kg/m³)", 1000.0, 8000.0, 2650.0, 10.0,
                                help="Particle (grain) density. Quartz sand ≈ 2650, glass ≈ 2430 kg/m³.")

    st.markdown("**Concentration** — from mass and container")
    m1, m2, m3, m4 = st.columns(4)
    mass = m1.number_input("mass (g)", 0.0, 1e5, 5.0, 0.1, help="Total particle mass placed in the container.")
    h = m2.number_input("H (cm)", 0.1, 1000.0, 20.0, 0.1, help="Container height.")
    L = m3.number_input("L (cm)", 0.1, 1000.0, 10.0, 0.1, help="Container length (base).")
    W = m4.number_input("W (cm)", 0.1, 1000.0, 10.0, 0.1, help="Container width (base).")
    Cm, c = volumetric_concentration(mass, h, L, W, rho_s)
    st.caption(f"→ Cm = **{Cm:.2f} kg/m³**,  c = **{c:.5f}**  (volumetric)")

    go = st.button("Predict", use_container_width=True)

with right:
    st.subheader("📋 Valid application range")
    st.caption("Trained on the ranges below. Inputs outside are extrapolation — treat with caution.")
    vals = {"D10 (mm)": D10, "D50 (mm)": D50, "Cu (-)": Cu, "CSF (-)": CSF,
            "rho_s (kg/m3)": rho_s, "c (-)": c}
    rows = ""
    for k, (lo, hi) in RANGES.items():
        v = vals[k]; ok = lo <= v <= hi
        cls = "range-ok" if ok else "range-bad"
        rows += (f"<div style='margin:.25rem 0'>{'✅' if ok else '⚠️'} "
                 f"<b>{k}</b>: {lo:g} – {hi:g} "
                 f"<span class='{cls}'>(input {v:g})</span></div>")
    rows += "<div style='margin:.25rem 0'>✅ <b>Fluid</b>: water or glycerin, 0–40 °C</div>"
    st.markdown(f"<div class='guide'>{rows}</div>", unsafe_allow_html=True)
    st.caption("Concentration correction y=a·c^b calibrated to c≈0.19. Observed velocity 2.6–59 cm/s.")

st.divider()

if go:
    try:
        _, _, w_single = calc_single_velocity_from_re_cd(D50, CSF, rho_s, rho_w, nu)
        r = predict_settling_velocity(D10, D50, Cu, CSF, rho_s, rho_w, nu, c)
        w_equiv = r["w_pred_cm_s"]; sig = r["sigma_cm_s"]; Deff = r["Deff_mm"]
        R = concentration_correction(c, fluid, CSF)
        w_group = w_equiv * R; sig_group = sig * R

        st.subheader("Results")
        a, b, cc = st.columns(3)
        a.metric("① Single-particle velocity (D₅₀)", f"{w_single:.2f} cm/s")
        b.metric("② Effective diameter D_eff", f"{Deff:.3f} mm")
        cc.metric("③ Group settling velocity", f"{w_group:.2f} cm/s", f"± {sig_group:.2f}")

        st.markdown("**Calculation path**")
        st.write(
            f"- ① Single particle at D₅₀={D50:.3f} mm → **{w_single:.2f} cm/s**\n"
            f"- ② PSD → **D_eff = {Deff:.3f} mm** (physics at D_eff = {r['w_phys']:.2f} cm/s)\n"
            f"- + GPR residual **{r['r_hat']:+.2f} cm/s** → single-particle-equivalent {w_equiv:.2f} cm/s\n"
            f"- × concentration correction R(c)=a·c^b = **{R:.3f}** → ③ **group {w_group:.2f} cm/s**"
        )
        if r["out_of_range_features"]:
            st.warning("⚠️ Out of training range: " + ", ".join(r["out_of_range_features"]) + " — extrapolation.")
        else:
            st.success("✅ All inputs within the valid application range.")
        st.caption("Cross-validated accuracy (LOO): MAPE ≈ 13% overall, ≈ 8% water-based non-uniform sands.")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
else:
    st.info("Set inputs on the left and click **Predict**.")
