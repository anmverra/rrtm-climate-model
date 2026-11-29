import streamlit as st
import pandas as pd
import numpy as np
import climlab
import matplotlib.pyplot as plt

st.set_page_config(page_title="RRTM Earth's Energy Budget", layout="wide")

st.title("RRTM Earth's Energy Budget")
st.markdown("Interactive 1D Radiative Transfer Model powered by `climlab` (RRTMG).")

# --- SIDEBAR CONTROLS ---
st.sidebar.header("If the Earth has these properties...")

st.sidebar.subheader("Solar & Surface")
direct_sunlight = st.sidebar.number_input("Direct Sunlight (W/m²)", value=340.0, step=5.0)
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

st.sidebar.subheader("Atmosphere")
surface_temp = st.sidebar.number_input("Surface Temp (K)", value=284.42, step=0.5)
lapse_rate = st.sidebar.slider("Lapse Rate (K/km)", 0.0, 10.0, 6.0, step=0.1)
strat_height = st.sidebar.slider("Stratospheric Height (km)", 5.0, 20.0, 15.0, step=0.5)

st.sidebar.subheader("Greenhouse Gases & Moisture")
co2_ppm = st.sidebar.number_input("CO2 (ppm)", value=415.0, step=10.0)
ch4_ppm = st.sidebar.number_input("CH4 (ppm)", value=1.7, step=0.1)
rel_humidity = st.sidebar.slider("Relative Humidity (%)", 0, 100, 80, step=1)

st.sidebar.subheader("Clouds")
low_cloud = st.sidebar.slider("Low Cloud (fraction)", 0.0, 1.0, 0.0, step=0.05)
high_cloud = st.sidebar.slider("High Cloud (fraction)", 0.0, 1.0, 0.0, step=0.05)
drop_radius = st.sidebar.number_input("Drop radius (10⁻⁶m)", value=10.0, step=1.0)

# --- CACHED PHYSICS ENGINE ---
@st.cache_data
def run_rrtm(insol, alb, ts, gamma, z_strat, co2, ch4, rh, cld_low, cld_high, r_drop):
    state = climlab.column_state(num_lev=30, water_depth=1.0)
    state['Ts'][:] = ts

    # Layer centers (30 levels) -> altitude in km
    p_lev = state['Tatm'].domain.axes['lev'].points
    z_lev = -8.0 * np.log(p_lev / 1000.0)

    t_profile = np.maximum(ts - gamma * z_lev, ts - gamma * z_strat)
    state['Tatm'][:] = t_profile

    # Cloud arrays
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

    rad = climlab.radiation.RRTMG(
        state=state,
        albedo=alb,
        insolation=insol,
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

    # Layer interfaces (31 bounds) for radiative flux arrays
    p_bounds = rad.lev_bounds
    z_bounds = -8.0 * np.log(p_bounds / 1000.0)

    return {
        "z_lev": z_lev,
        "t_profile": t_profile,
        "z_bounds": z_bounds,
        "sw_down": np.array(rad.SW_flux_down),
        "sw_up": np.array(rad.SW_flux_up),
        "lw_down": np.array(rad.LW_flux_down),
        "lw_up": np.array(rad.LW_flux_up),
    }

data = run_rrtm(
    direct_sunlight, albedo_val, surface_temp, lapse_rate, strat_height,
    co2_ppm, ch4_ppm, rel_humidity, low_cloud, high_cloud, drop_radius
)

# --- TOP OF ATMOSPHERE (TOA) SUMMARY ---
sw_d0, sw_u0, lw_u0 = data["sw_down"][0], data["sw_up"][0], data["lw_up"][0]
net_toa = sw_d0 - sw_u0 - lw_u0

m1, m2, m3, m4 = st.columns(4)
m1.metric("Incoming Solar (TOA)", f"{sw_d0:.2f} W/m²")
m2.metric("Reflected Solar (TOA)", f"{sw_u0:.2f} W/m²")
m3.metric("Outgoing Longwave (TOA)", f"{lw_u0:.2f} W/m²")
m4.metric("Net Energy Balance", f"{net_toa:+.2f} W/m²")

st.divider()

# --- GRAPHS ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("Temperature vs. Altitude")
    fig1, ax1 = plt.subplots(figsize=(6, 4.5))
    ax1.plot(data["t_profile"], data["z_lev"], color="crimson", linewidth=2.2, label="Temperature T(z)")
    ax1.axhline(y=strat_height, color="navy", linestyle="--", linewidth=1.2, label=f"Tropopause ({strat_height} km)")
    ax1.set_xlabel("Temperature (K)")
    ax1.set_ylabel("Altitude (km)")
    ax1.set_ylim(0, 35)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend()
    st.pyplot(fig1)

with col2:
    st.subheader("Radiative Fluxes vs. Altitude")
    fig2, ax2 = plt.subplots(figsize=(6, 4.5))
    ax2.plot(data["sw_down"], data["z_bounds"], color="gold", linewidth=2, label="SW Down")
    ax2.plot(data["sw_up"], data["z_bounds"], color="orange", linestyle="--", linewidth=2, label="SW Up")
    ax2.plot(data["lw_up"], data["z_bounds"], color="royalblue", linewidth=2, label="LW Up")
    ax2.plot(data["lw_down"], data["z_bounds"], color="teal", linestyle="--", linewidth=2, label="LW Down")
    ax2.set_xlabel("Radiative Flux (W/m²)")
    ax2.set_ylabel("Altitude (km)")
    ax2.set_ylim(0, 35)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend()
    st.pyplot(fig2)

# --- DATA TABLE ---
st.subheader("Top of Atmosphere (TOA) & Surface Flux Table")
df = pd.DataFrame({
    "Level": ["Top of Atmosphere (TOA)", "Earth Surface"],
    "SW Down (W/m²)": [f"{data['sw_down'][0]:.2f}", f"{data['sw_down'][-1]:.2f}"],
    "SW Up (W/m²)": [f"{data['sw_up'][0]:.2f}", f"{data['sw_up'][-1]:.2f}"],
    "LW Down (W/m²)": [f"{data['lw_down'][0]:.2f}", f"{data['lw_down'][-1]:.2f}"],
    "LW Up (W/m²)": [f"{data['lw_up'][0]:.2f}", f"{data['lw_up'][-1]:.2f}"],
})
st.table(df)
