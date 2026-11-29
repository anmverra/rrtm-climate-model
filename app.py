import streamlit as st
import pandas as pd
import numpy as np
import climlab
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.optimize import brentq

st.set_page_config(page_title="RRTM Earth's Energy Budget", layout="wide")

st.title("RRTM Earth's Energy Budget")
st.markdown("Interactive 1D Radiative Transfer Model (`climlab` RRTMG) replicating the UChicago Energy Budget interface.")

# --- INITIALIZE SESSION STATE ---
if "surface_temp" not in st.session_state:
    st.session_state.surface_temp = 284.42
if "baseline" not in st.session_state:
    st.session_state.baseline = None

# --- SIDEBAR INPUTS (MATCHING UCHICAGO LAYOUT) ---
st.sidebar.header("If the Earth has these properties...")

st.sidebar.subheader("1. Sun & Surface")
direct_sunlight = st.sidebar.number_input("Direct Sunlight (W/m²)", value=340.0, min_value=0.0, max_value=2000.0, step=5.0)
surface_type = st.sidebar.selectbox(
    "Surface",
    ["Earth's average", "Asphalt", "Concrete", "Desert", "Forest", "Grass", "Ice", "Ocean", "Snow", "Soil", "Custom albedo"]
)
albedo_map = {
    "Earth's average": 0.30, "Asphalt": 0.04, "Concrete": 0.50,
    "Desert": 0.40, "Forest": 0.15, "Grass": 0.20,
    "Ice": 0.60, "Ocean": 0.06, "Snow": 0.80, "Soil": 0.17
}
if surface_type == "Custom albedo":
    albedo_val = st.sidebar.slider("Custom Albedo", 0.0, 1.0, 0.30, step=0.01)
else:
    albedo_val = albedo_map[surface_type]
    st.sidebar.caption(f"Surface Albedo: {albedo_val:.2f}")

st.sidebar.subheader("2. Atmosphere")
surface_temp = st.sidebar.number_input("Surface Temp (K)", key="surface_temp", min_value=150.0, max_value=400.0, step=0.5)
lapse_rate = st.sidebar.slider("Lapse Rate (K/km)", 0.0, 10.0, 6.0, step=0.1)
strat_height = st.sidebar.slider("Stratospheric Height (km)", 5.0, 20.0, 15.0, step=0.5)

st.sidebar.subheader("3. Greenhouse Gases & Moisture")
co2_ppm = st.sidebar.number_input("CO2 (ppm)", value=415.0, min_value=0.0, max_value=10000.0, step=10.0)
ch4_ppm = st.sidebar.number_input("CH4 (ppm)", value=1.7, min_value=0.0, max_value=100.0, step=0.1)
rel_humidity = st.sidebar.slider("Relative Humidity (%)", 0, 100, 80, step=1)

st.sidebar.subheader("4. Clouds")
low_cloud = st.sidebar.slider("Low Cloud (fraction)", 0.0, 1.0, 0.0, step=0.05)
high_cloud = st.sidebar.slider("High Cloud (fraction)", 0.0, 1.0, 0.0, step=0.05)
drop_radius = st.sidebar.number_input("Drop radius (10⁻⁶m)", value=10.0, min_value=1.0, max_value=50.0, step=1.0)

st.sidebar.subheader("5. Aerosols")
aerosol_type = st.sidebar.selectbox(
    "Aerosol Profile",
    [
        "No aerosols", "Ocean", "Desert", "City", "City, just sulfates",
        "City, just black carbon", "Land", "Land, polluted", "Antarctic", "Volcano (Pinatubo)"
    ]
)

# Aerosol radiative perturbation parameters (scattering albedo shift & atmospheric SW absorption)
aerosol_effects = {
    "No aerosols":             {"sw_scatter": 0.000, "atm_absorb": 0.000},
    "Ocean":                   {"sw_scatter": 0.012, "atm_absorb": 0.002},
    "Desert":                  {"sw_scatter": 0.025, "atm_absorb": 0.015},
    "City":                    {"sw_scatter": 0.020, "atm_absorb": 0.030},
    "City, just sulfates":     {"sw_scatter": 0.045, "atm_absorb": 0.000},
    "City, just black carbon": {"sw_scatter": -0.010, "atm_absorb": 0.045},
    "Land":                    {"sw_scatter": 0.015, "atm_absorb": 0.008},
    "Land, polluted":          {"sw_scatter": 0.035, "atm_absorb": 0.020},
    "Antarctic":               {"sw_scatter": 0.005, "atm_absorb": 0.001},
    "Volcano (Pinatubo)":      {"sw_scatter": 0.075, "atm_absorb": 0.010},
}

# --- PHYSICS ENGINE ---
@st.cache_data
def run_rrtm(insol, alb, ts, gamma, z_strat, co2, ch4, rh, cld_low, cld_high, r_drop, aer_name):
    state = climlab.column_state(num_lev=30, water_depth=1.0)
    state['Ts'][:] = ts

    p_lev = state['Tatm'].domain.axes['lev'].points
    z_lev = -8.0 * np.log(p_lev / 1000.0)

    t_profile = np.maximum(ts - gamma * z_lev, ts - gamma * z_strat)
    state['Tatm'][:] = t_profile

    cldfrac = np.zeros_like(state['Tatm'])
    clwp = np.zeros_like(state['Tatm'])
    ciwp = np.zeros_like(state['Tatm'])
    r_liq = np.full_like(state['Tatm'], r_drop)
    r_ice = np.full_like(state['Tatm'], r_drop)

    high_idx = np.where((p_lev > 200) & (p_lev < 400))[0]
    low_idx = np.where((p_lev > 700) & (p_lev < 900))[0]

    cldfrac[high_idx] = cld_high
    cldfrac[low_idx] = cld_low
    clwp[low_idx] = 50.0 * cld_low
    ciwp[high_idx] = 15.0 * cld_high

    aer = aerosol_effects[aer_name]
    eff_insol = insol * (1.0 - aer["atm_absorb"])
    eff_alb = np.clip(alb + aer["sw_scatter"], 0.0, 0.98)

    rad = climlab.radiation.RRTMG(
        state=state,
        albedo=eff_alb,
        insolation=eff_insol,
        cldfrac=cldfrac,
        clwp=clwp,
        ciwp=ciwp,
        r_liq=r_liq,
        r_ice=r_ice,
        verbose=False
    )

    rad.absorber_vmr['CO2'] = co2 / 1e6
    rad.absorber_vmr['CH4'] = ch4 / 1e6

    t_arr = np.array(state['Tatm'])
    es = 6.112 * np.exp(17.67 * (t_arr - 273.15) / (t_arr - 29.65))
    q_sat = 0.622 * es / p_lev
    rad.absorber_vmr['H2O'] = (q_sat * (rh / 100.0)) * 1.608

    rad.compute_diagnostics()

    p_bounds = rad.lev_bounds
    z_bounds = -8.0 * np.log(p_bounds / 1000.0)

    sw_down = np.array(rad.SW_flux_down)
    sw_up = np.array(rad.SW_flux_up)
    lw_down = np.array(rad.LW_flux_down)
    lw_up = np.array(rad.LW_flux_up)

    # Restore true TOA incoming insolation and account for aerosol scattering/absorption in budget
    sw_in_toa = insol
    sw_atm_abs_aer = insol * aer["atm_absorb"]
    sw_out_toa = sw_up[0]
    sw_ref_sfc = sw_up[-1]
    sw_ref_atm = max(0.0, sw_out_toa - sw_ref_sfc)
    sw_dn_sfc = sw_down[-1]
    sw_abs_sfc = max(0.0, sw_dn_sfc - sw_ref_sfc)
    sw_abs_atm = max(0.0, (sw_in_toa - sw_out_toa) - sw_abs_sfc)

    lw_up_sfc = lw_up[-1]
    lw_dn_sfc = lw_down[-1]
    lw_out_toa = lw_up[0]
    net_toa = sw_in_toa - sw_out_toa - lw_out_toa

    return {
        "z_lev": z_lev,
        "t_profile": t_profile,
        "z_bounds": z_bounds,
        "sw_down": sw_down,
        "sw_up": sw_up,
        "lw_down": lw_down,
        "lw_up": lw_up,
        "sw_in_toa": sw_in_toa,
        "sw_out_toa": sw_out_toa,
        "sw_ref_atm": sw_ref_atm,
        "sw_ref_sfc": sw_ref_sfc,
        "sw_dn_sfc": sw_dn_sfc,
        "sw_abs_sfc": sw_abs_sfc,
        "sw_abs_atm": sw_abs_atm,
        "lw_up_sfc": lw_up_sfc,
        "lw_dn_sfc": lw_dn_sfc,
        "lw_out_toa": lw_out_toa,
        "net_toa": net_toa,
        "ts": ts,
    }

data = run_rrtm(
    direct_sunlight, albedo_val, surface_temp, lapse_rate, strat_height,
    co2_ppm, ch4_ppm, rel_humidity, low_cloud, high_cloud, drop_radius, aerosol_type
)

# Save initial default run as Baseline automatically on first load
if st.session_state.baseline is None:
    st.session_state.baseline = data

# --- ACTION BAR (UCHICAGO EQUILIBRIUM SOLVER & BASELINE CONTROLS) ---
b1, b2, b3 = st.columns([1.4, 1.2, 2.4])

with b1:
    if st.button("⚖️ Balance Surface Temp (Net = 0)", type="primary", use_container_width=True):
        def net_flux_fn(ts_guess):
            return run_rrtm(
                direct_sunlight, albedo_val, ts_guess, lapse_rate, strat_height,
                co2_ppm, ch4_ppm, rel_humidity, low_cloud, high_cloud, drop_radius, aerosol_type
            )["net_toa"]
        try:
            eq_ts = brentq(net_flux_fn, 150.0, 400.0, xtol=0.05)
            st.session_state.surface_temp = round(float(eq_ts), 2)
            st.rerun()
        except ValueError:
            st.warning("Equilibrium temperature lies outside 150 K – 400 K for these extreme inputs.")

with b2:
    if st.button("📌 Set Current Run as Baseline", use_container_width=True):
        st.session_state.baseline = data
        st.toast("Baseline updated to current parameters!")

with b3:
    net = data["net_toa"]
    delta_ts = data["ts"] - st.session_state.baseline["ts"]
    if abs(net) < 0.25:
        st.success(f"**Radiative Equilibrium:** Net TOA Flux = **{net:+.2f} W/m²** (ΔTs vs Baseline = {delta_ts:+.2f} K)")
    elif net > 0:
        st.error(f"**Earth is Gaining Energy:** Net TOA Flux = **{net:+.2f} W/m²** → Planet Warming (ΔTs = {delta_ts:+.2f} K)")
    else:
        st.info(f"**Earth is Losing Energy:** Net TOA Flux = **{net:+.2f} W/m²** → Planet Cooling (ΔTs = {delta_ts:+.2f} K)")

# --- MAIN TABS (SWITCH BETWEEN ENERGY BUDGET DIAGRAM, VERTICAL PROFILES, AND DATA TABLE) ---
tab1, tab2, tab3 = st.tabs([
    "☀️ Earth's Energy Budget Diagram",
    "📈 Vertical Profiles (Baseline vs. Current)",
    "📋 Flux Table & Export"
])

# === TAB 1: ICONIC UCHICAGO ENERGY BUDGET DIAGRAM ===
with tab1:
    fig, ax = plt.subplots(figsize=(11, 5.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax
