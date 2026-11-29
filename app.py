import streamlit as st
import pandas as pd
import numpy as np
import climlab
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.optimize import brentq

st.set_page_config(page_title="RRTM Earth's Energy Budget", layout="wide")

st.title("RRTM Earth's Energy Budget")
st.caption("1D Radiative Transfer Model (climlab RRTMG) - Single-Page UChicago Layout")

if "surface_temp" not in st.session_state:
    st.session_state.surface_temp = 284.42
if "baseline" not in st.session_state:
    st.session_state.baseline = None

albedo_map = {
    "Earth's average": 0.30, "Asphalt": 0.04, "Concrete": 0.50,
    "Desert": 0.40, "Forest": 0.15, "Grass": 0.20,
    "Ice": 0.60, "Ocean": 0.06, "Snow": 0.80, "Soil": 0.17
}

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

@st.cache_data
def run_rrtm(insol, alb, ts, gamma, z_strat, co2, ch4, rh, cld_low, cld_high, r_drop, aer_name):
    state = climlab.column_state(num_lev=30, water_depth=1.0)
    state['Ts'][:] = ts

    p_lev = np.array(state['Tatm'].domain.axes['lev'].points, dtype=float).ravel()
    z_lev = -8.0 * np.log(np.maximum(p_lev, 1.0) / 1000.0)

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
    eff_alb = float(np.clip(alb + aer["sw_scatter"], 0.0, 0.98))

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

    es = 6.112 * np.exp(17.67 * (t_profile - 273.15) / (t_profile - 29.65))
    q_sat = 0.622 * es / p_lev
    rad.absorber_vmr['H2O'] = (q_sat * (rh / 100.0)) * 1.608

    rad.compute_diagnostics()

    p_bounds = np.array(rad.lev_bounds, dtype=float).ravel()
    z_bounds = -8.0 * np.log(np.maximum(p_bounds, 1.0) / 1000.0)

    sw_down = np.array(rad.SW_flux_down, dtype=float).ravel()
    sw_up = np.array(rad.SW_flux_up, dtype=float).ravel()
    lw_down = np.array(rad.LW_flux_down, dtype=float).ravel()
    lw_up = np.array(rad.LW_flux_up, dtype=float).ravel()

    tdot_sw = np.array(rad.TdotSW, dtype=float).ravel() * 86400.0
    tdot_lw = np.array(rad.TdotLW, dtype=float).ravel() * 86400.0

    sw_in_toa = float(insol)
    sw_out_toa = float(sw_up[0])
    sw_ref_sfc = float(sw_up[-1])
    sw_ref_atm = max(0.0, sw_out_toa - sw_ref_sfc)
    sw_dn_sfc = float(sw_down[-1])
    sw_abs_sfc = max(0.0, sw_dn_sfc - sw_ref_sfc)
    sw_abs_atm = max(0.0, (sw_in_toa - sw_out_toa) - sw_abs_sfc)

    lw_up_sfc = float(lw_up[-1])
    lw_dn_sfc = float(lw_down[-1])
    lw_out_toa = float(lw_up[0])
    net_toa = sw_in_toa - sw_out_toa - lw_out_toa

    return {
        "z_lev": z_lev,
        "t_profile": t_profile,
        "z_bounds": z_bounds,
        "sw_down": sw_down,
        "sw_up": sw_up,
        "lw_down": lw_down,
        "lw_up": lw_up,
        "tdot_sw": tdot_sw,
        "tdot_lw": tdot_lw,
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
        "ts": float(ts),
    }

left_col, right_col = st.columns([1.05, 1.95], gap="large")

# === LEFT PANEL: UCHICAGO INPUT CONTROLS ===
with left_col:
    st.subheader("If the Earth has these properties...")

    with st.container(border=True):
        st.markdown("**Sun & Surface**")
        direct_sunlight = st.number_input("Direct Sunlight (W/m^2)", value=340.0, min_value=0.0, max_value=2000.0, step=5.0)
        surface_type = st.selectbox(
            "Surface",
            ["Earth's average", "Asphalt", "Concrete", "Desert", "Forest", "Grass", "Ice", "Ocean", "Snow", "Soil", "Custom albedo"]
        )
        if surface_type == "Custom albedo":
            albedo_val = st.slider("Custom Albedo", 0.0, 1.0, 0.30, step=0.01)
        else:
            albedo_val = albedo_map[surface_type]
            st.caption(f"Surface Albedo: {albedo_val:.2f}")

    with st.container(border=True):
        st.markdown("**Atmosphere**")
        surface_temp = st.number_input("Surface Temp (K)", key="surface_temp", min_value=180.0, max_value=350.0, step=0.5)
        lapse_rate = st.slider("Lapse Rate (K/km)", 0.0, 10.0, 6.0, step=0.1)
        strat_height = st.slider("Stratospheric Height (km)", 5.0, 20.0, 15.0, step=0.5)

    with st.container(border=True):
        st.markdown("**Greenhouse Gases**")
        co2_ppm = st.number_input("CO2 (ppm)", value=415.0, min_value=0.0, max_value=10000.0, step=10.0)
        ch4_ppm = st.number_input("CH4 (ppm)", value=1.7, min_value=0.0, max_value=100.0, step=0.1)
        rel_humidity = st.slider("Relative Humidity (%)", 0, 100, 80, step=1)

    with st.container(border=True):
        st.markdown("**Clouds & Aerosols**")
        low_cloud = st.slider("Low Cloud (fraction)", 0.0, 1.0, 0.0, step=0.05)
        high_cloud = st.slider("High Cloud (fraction)", 0.0, 1.0, 0.0, step=0.05)
        drop_radius = st.number_input("Drop radius (um)", value=10.0, min_value=1.0, max_value=50.0, step=1.0)
        aerosol_type = st.selectbox("Aerosols", list(aerosol_effects.keys()))

data = run_rrtm(
    direct_sunlight, albedo_val, surface_temp, lapse_rate, strat_height,
    co2_ppm, ch4_ppm, rel_humidity, low_cloud, high_cloud, drop_radius, aerosol_type
)

if st.session_state.baseline is None:
    st.session_state.baseline = data
base = st.session_state.baseline

# === RIGHT PANEL: ENERGY BALANCE + DIAGRAM + ALL GRAPHS ON ONE SCREEN ===
with right_col:
    st.subheader("...then the Earth's energy budget looks like this:")

    b1, b2, b3 = st.columns([1.3, 1.1, 2.2])
    with b1:
        if st.button("Balance Surface Temp", type="primary", use_container_width=True):
            def net_flux_fn(ts_guess):
                return run_rrtm(
                    direct_sunlight, albedo_val, ts_guess, lapse_rate, strat_height,
                    co2_ppm, ch4_ppm, rel_humidity, low_cloud, high_cloud, drop_radius, aerosol_type
                )["net_toa"]
            try:
                eq_ts = brentq(net_flux_fn, 180.0, 350.0, xtol=0.05)
                st.session_state.surface_temp = round(float(eq_ts), 2)
                st.rerun()
            except ValueError:
                st.warning("Equilibrium temperature lies outside 180 K - 350 K.")

    with b2:
        if st.button("Set as Baseline", use_container_width=True):
            st.session_state.baseline = data
            base = data

    with b3:
        net = data["net_toa"]
        delta_ts = data["ts"] - base["ts"]
        if abs(net) < 0.25:
            st.success(f"Balanced: Net = **{net:+.2f} W/m^2** (Delta Ts = {delta_ts:+.2f} K)")
        elif net > 0:
            st.error(f"Gaining **{net:+.2f} W/m^2** -> Warming (Delta Ts = {delta_ts:+.2f} K)")
        else:
            st.info(f"Losing **{net:+.2f} W/m^2** -> Cooling (Delta Ts = {delta_ts:+.2f} K)")

    # 1. ENERGY BUDGET ARROWS DIAGRAM
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    ax.text(5.0, 9.6, "TOP OF ATMOSPHERE (SPACE)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#334155")
    ax.axhline(8.6, color="#94a3b8", linestyle="--", linewidth=1.0)

    ax.add_patch(FancyBboxPatch((0.3, 2.7), 9.4, 4.5, boxstyle="round,pad=0.1", facecolor="#e0f2fe", edgecolor="#7dd3fc", linewidth=1.4))
    ax.text(5.0, 6.85, f"ATMOSPHERE  (CO2: {co2_ppm:.0f} ppm | RH: {rel_humidity}% | Low/High Cloud: {low_cloud:.2f}/{high_cloud:.2f})",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0369a1")

    ax.add_patch(FancyBboxPatch((0.3, 0.3), 9.4, 1.5, boxstyle="round,pad=0.1", facecolor="#dcfce7", edgecolor="#86efac", linewidth=1.4))
    ax.text(5.0, 0.72, f"EARTH SURFACE ({surface_type}, albedo = {albedo_val:.2f})  |  Surface Temp = {surface_temp:.2f} K",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#166534")

    ax.text(2.4, 9.1, "SHORTWAVE (SOLAR)", ha="center", fontsize=9.2, fontweight="bold", color="#b45309")
    ax.text(7.5, 9.1, "LONGWAVE (INFRARED)", ha="center", fontsize=9.2, fontweight="bold", color="#b91c1c")

    ax.annotate("", xy=(1.1, 1.85), xytext=(1.1, 8.85), arrowprops=dict(arrowstyle="->", lw=4.0, color="#f59e0b"))
    ax.text(1.1, 8.05, f"Incoming\n{data['sw_in_toa']:.1f} W/m^2", ha="center", va="center", fontsize=8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#f59e0b"))
    ax.text(1.1, 2.25, f"To Surface\n{data['sw_dn_sfc']:.1f}", ha="center", va="center", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#f59e0b"))

    ax.annotate("", xy=(2.45, 8.85), xytext=(2.45, 5.4), arrowprops=dict(arrowstyle="->", lw=2.5, color="#fbbf24"))
    ax.text(2.45, 7.85, f"Reflected (Atm)\n{data['sw_ref_atm']:.1f} W/m^2", ha="center", va="center", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#fbbf24"))

    ax.annotate("", xy=(3.85, 8.85), xytext=(3.85, 1.85), arrowprops=dict(arrowstyle="->", lw=2.5, color="#d97706"))
    ax.text(3.85, 7.85, f"Reflected (Sfc)\n{data['sw_ref_sfc']:.1f} W/m^2", ha="center", va="center", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#d97706"))

    ax.text(2.45, 4.2, f"SW Absorbed by Atm:\n{data['sw_abs_atm']:.1f} W/m^2", ha="center", va="center", fontsize=8,
            color="#92400e", bbox=dict(boxstyle="round,pad=0.22", fc="#fef3c7", ec="#f59e0b"))
    ax.text(2.45, 1.32, f"SW Absorbed by Surface: {data['sw_abs_sfc']:.1f} W/m^2", ha="center", va="center", fontsize=8,
            fontweight="bold", color="#92400e")

    ax.annotate("", xy=(6.0, 5.3), xytext=(6.0, 1.85), arrowprops=dict(arrowstyle="->", lw=4.0, color="#dc2626"))
    ax.text(6.0, 3.6, f"Surface LW Up\n{data['lw_up_sfc']:.1f} W/m^2", ha="center", va="center", fontsize=8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#dc2626"))

    ax.annotate("", xy=(7.45, 1.85), xytext=(7.45, 5.3), arrowprops=dict(arrowstyle="->", lw=3.6, color="#ef4444"))
    ax.text(7.45, 3.6, f"Greenhouse Back-Rad\n{data['lw_dn_sfc']:.1f} W/m^2", ha="center", va="center", fontsize=8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#ef4444"))

    ax.annotate("", xy=(8.85, 8.85), xytext=(8.85, 5.3), arrowprops=dict(arrowstyle="->", lw=3.8, color="#991b1b"))
    ax.text(8.85, 7.85, f"Outgoing LW (OLR)\n{data['lw_out_toa']:.1f} W/m^2", ha="center", va="center", fontsize=8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#991b1b"))

    st.pyplot(fig)

    # 2. THREE VERTICAL PROFILE GRAPHS SIDE-BY-SIDE
    g1, g2, g3 = st.columns(3)

    with g1:
        fig_t, ax_t = plt.subplots(figsize=(3.6, 3.8))
        ax_t.plot(base["t_profile"], base["z_lev"], color="gray", linestyle="--", linewidth=1.4, label="Baseline")
        ax_t.plot(data["t_profile"], data["z_lev"], color="crimson", linewidth=2.0, label="Current")
        ax_t.axhline(y=strat_height, color="navy", linestyle=":", linewidth=1.0)
        ax_t.set_title("Temperature (K)", fontsize=9.5)
        ax_t.set_xlabel("K", fontsize=8.5)
        ax_t.set_ylabel("Altitude (km)", fontsize=8.5)
        ax_t.set_ylim(0, 35)
        ax_t.grid(True, linestyle=":", alpha=0.6)
        ax_t.legend(fontsize=7.5)
        plt.tight_layout()
        st.pyplot(fig_t)

    with g2:
        fig_f, ax_f = plt.subplots(figsize=(3.6, 3.8))
        ax_f.plot(data["sw_down"], data["z_bounds"], color="orange", linewidth=1.8, label="SW Down")
        ax_f.plot(data["sw_up"], data["z_bounds"], color="gold", linestyle="--", linewidth=1.8, label="SW Up")
        ax_f.plot(data["lw_up"], data["z_bounds"], color="royalblue", linewidth=1.8, label="LW Up")
        ax_f.plot(data["lw_down"], data["z_bounds"], color="teal", linestyle="--", linewidth=1.8, label="LW Down")
        ax_f.set_title("Radiative Fluxes (W/m^2)", fontsize=9.5)
        ax_f.set_xlabel("W/m^2", fontsize=8.5)
        ax_f.set_ylim(0, 35)
        ax_f.grid(True, linestyle=":", alpha=0.6)
        ax_f.legend(fontsize=7.0)
        plt.tight_layout()
        st.pyplot(fig_f)

    with g3:
        fig_h, ax_h = plt.subplots(figsize=(3.6, 3.8))
        ax_h.plot(data["tdot_sw"], data["z_lev"], color="orange", linewidth=1.6, label="SW Heating")
        ax_h.plot(data["tdot_lw"], data["z_lev"], color="royalblue", linewidth=1.6, label="LW Cooling")
        ax_h.plot(data["tdot_sw"] + data["tdot_lw"], data["z_lev"], color="black", linestyle="--", linewidth=1.8, label="Net")
        ax_h.axvline(0, color="gray", linewidth=0.8)
        ax_h.set_title("Heating Rate (K/day)", fontsize=9.5)
        ax_h.set_xlabel("K/day", fontsize=8.5)
        ax_h.set_ylim(0, 35)
        ax_h.grid(True, linestyle=":", alpha=0.6)
        ax_h.legend(fontsize=7.0)
        plt.tight_layout()
        st.pyplot(fig_h)

    # 3. SUMMARY FLUX TABLE
    summary_df = pd.DataFrame({
        "Component": ["Incoming Solar (TOA)", "Reflected Solar (TOA)", "Outgoing Longwave (TOA)", "Net TOA Balance"],
        "Baseline (W/m^2)": [f"{base['sw_in_toa']:.2f}", f"{base['sw_out_toa']:.2f}", f"{base['lw_out_toa']:.2f}", f"{base['net_toa']:+.2f}"],
        "Current (W/m^2)": [f"{data['sw_in_toa']:.2f}", f"{data['sw_out_toa']:.2f}", f"{data['lw_out_toa']:.2f}", f"{data['net_toa']:+.2f}"],
    })
    st.table(summary_df)
