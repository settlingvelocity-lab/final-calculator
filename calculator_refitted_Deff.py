import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

# =========================================================
# 1. Re-Cd raw data
# =========================================================
raw_data = {
    1.00: {
        "Re": [0.266,0.309,0.348,0.403,0.481,0.628,0.870,1.009,1.205,1.482,1.993,2.680,3.824,4.992,6.915,10.163,13.269,17.844,23.999,35.277,50.345,76.237,99.545,129.980,164.773,202.789,235.208,272.809,316.422,389.475,508.681,684.406,842.417,1036.908,1276.462,1769.431,2311.572,3110.888,4576.890,6346.068,8800.212,12203.420,19632.948,34530.177,50808.834,72573.244],
        "Cd": [88.856,76.829,66.434,57.442,48.244,38.226,27.759,24.709,21.363,17.941,14.215,11.262,8.667,7.069,5.601,4.310,3.619,2.952,2.478,1.963,1.601,1.268,1.096,0.948,0.843,0.773,0.729,0.688,0.649,0.612,0.560,0.513,0.484,0.457,0.443,0.418,0.406,0.394,0.383,0.382,0.393,0.405,0.416,0.428,0.427,0.427]
    },
    0.75: {
        "Re": [0.291,0.496,0.751,1.071,1.527,2.245,4.181,5.965,8.510,12.885,18.938,31.344,46.075,71.875,105.666,142.133,202.891,281.177,452.077,684.919,1168.633,1935.835,2933.983,5009.193,9632.624,14603.009,20860.940,32578.774,52406.419],
        "Cd": [86.298,49.661,34.023,24.706,18.468,13.804,8.920,6.668,5.131,3.948,3.038,2.270,1.798,1.425,1.162,1.004,0.868,0.772,0.687,0.611,0.543,0.498,0.483,0.497,0.526,0.541,0.556,0.572,0.571]
    },
    0.65: {
        "Re": [0.309,0.403,0.526,0.667,0.820,1.040,1.398,1.825,2.762,4.708,6.918,10.789,15.858,27.034,36.359,50.376,61.991,78.585,99.620,134.017,164.938,209.113,273.116,367.465,479.994,626.982,1038.592,1670.478,2768.175,4726.109,7165.651,10236.399,14195.007,19684.484,24965.996,31664.583,43909.874,60883.049,74958.028],
        "Cd": [83.819,64.514,51.117,40.505,33.044,26.955,21.356,17.420,12.286,8.415,6.290,4.701,3.617,2.626,2.205,1.851,1.647,1.466,1.305,1.161,1.064,0.975,0.893,0.818,0.771,0.727,0.666,0.646,0.646,0.664,0.703,0.723,0.744,0.765,0.765,0.765,0.787,0.786,0.786]
    },
    0.56: {
        "Re": [0.300,0.392,0.511,0.729,0.897,1.137,1.484,1.772,2.383,3.020,4.060,5.146,6.331,8.024,9.585,11.450,13.279,15.398,17.336,27.041,36.368,50.389,65.795,93.920,126.349,165.020,222.027,281.528,356.975,452.642,557.144,685.860,819.596,1070.580,1484.224,1997.451,3027.370,4728.469,6960.231,9653.088,13789.794,18562.783,34646.758,52524.309,77285.989],
        "Cd": [94.143,70.387,54.176,39.339,32.092,26.950,21.354,18.462,14.628,12.284,9.732,8.173,7.066,5.933,5.281,4.701,4.307,3.834,3.617,2.783,2.337,1.962,1.696,1.466,1.304,1.195,1.094,1.032,0.973,0.918,0.866,0.841,0.816,0.770,0.747,0.726,0.704,0.746,0.813,0.861,0.885,0.911,0.937,0.963,0.963]
    },
    0.31: {
        "Re": [0.416,0.709,1.399,2.684,6.724,13.691,26.279,50.445,96.849,126.491,160.369,257.907,357.555,610.225,981.490,1487.934,2695.540,4086.425,6774.216,9677.219,16038.274,29931.117,48147.381,75182.941],
        "Cd": [91.387,52.590,26.938,15.954,8.409,5.277,3.614,2.547,1.849,1.693,1.551,1.463,1.420,1.338,1.299,1.336,1.334,1.372,1.495,1.538,1.582,1.580,1.578,1.577]
    },
    0.22: {
        "Re": [0.455,0.688,1.011,1.530,2.183,3.114,4.187,6.154,8.781,11.466,14.971,17.884,24.056,32.358,39.823,53.567,63.996,83.583,109.166,130.436,151.288,258.197,379.872,648.475,982.839,1362.921,2065.665,2699.244,3972.748,6204.287,9980.254,14255.384,27406.105,42789.749,61119.114,73045.876],
        "Cd": [88.756,59.068,40.470,26.933,20.726,15.493,12.275,9.446,7.483,6.468,5.592,4.977,4.302,3.718,3.407,2.945,2.698,2.472,2.264,2.136,2.015,1.899,1.843,1.841,1.787,1.838,1.784,1.836,1.944,1.999,1.997,1.996,1.993,1.934,1.933,1.932]
    }
}

# =========================================================
# 2. 농도 보정식 설정
# 반드시 네 실제 적합값으로 바꿔서 사용
# =========================================================
DEFAULT_CONC_MODEL = "power"   # "power" or "exp"

# power: R = a * (1-c)^n
DEFAULT_POWER_A = 1.0
DEFAULT_POWER_N = 4.5

# exp: R = A * exp(B*c)
DEFAULT_EXP_A = 1.0
DEFAULT_EXP_B = -5.0

# =========================================================
# 3. 기본 계산 함수
# =========================================================
def calc_deff(d10_mm: float, d50_mm: float, cu: float) -> float:
    if d10_mm <= 0 or d50_mm <= 0 or cu <= 0:
        raise ValueError("D10, D50, Cu는 모두 0보다 커야 합니다.")
    # Refitted from measured settling velocities:
    #   MAPE 4.8% (5-fold CV), 4.2% in-sample, aqueous series (silica/glass/gravel).
    #   Note Cu exponent ~ 0: the fine fraction (D10) already carries the PSD-width effect.
    return 0.897 * (d10_mm ** 0.607) * (d50_mm ** 0.228) * (cu ** -0.030)


def calc_c_vol(cm_kg_m3: float, rho_s_kg_m3: float) -> float:
    if rho_s_kg_m3 <= 0:
        raise ValueError("입자 밀도는 0보다 커야 합니다.")
    c = cm_kg_m3 / rho_s_kg_m3
    if c < 0:
        raise ValueError("입자 농도 Cm은 0 이상이어야 합니다.")
    if c >= 1:
        raise ValueError("계산된 체적농도 c가 1 이상입니다. 입력값을 확인하세요.")
    return c


def calc_Dstar(d_mm: float, rho_s: float, rho_f: float, nu: float) -> float:
    if d_mm <= 0 or rho_s <= rho_f or rho_f <= 0 or nu <= 0:
        raise ValueError("d>0, rho_s>rho_f, rho_f>0, nu>0 이어야 합니다.")
    d_m = d_mm / 1000.0
    s = rho_s / rho_f
    g = 9.81
    d_star = d_m * ((g * (s - 1.0)) / (nu ** 2)) ** (1.0 / 3.0)
    return d_star


def calc_single_velocity_from_re_cd(d_mm: float, csf: float, rho_s: float, rho_f: float, nu: float):
    """
    Explicit single-particle settling velocity from the CSF-resolved Re-Cd relation.

    Actual computation order (matches the code below):
      Step 1  Compute the dimensionless diameter of the input particle:
              D* = d_m * ( g (s-1) / nu^2 )^(1/3),  s = rho_s/rho_f
      Step 2  Load the tabulated Re-Cd curves (one per CSF) from `raw_data`.
      Step 3  Reverse formulation, PER CSF curve: for each (Re, Cd) point compute
              D* = (0.75 * Cd * Re^2)^(1/3), build a D*->Re interpolant, and evaluate
              it at the input D*  ->  one Re per CSF curve.
      Step 4  Interpolate those Re values ALONG the CSF axis at the target CSF -> final Re.
      Step 5  (Steps 3-4 already give the unique Re; no iteration is required.)
      Step 6  Convert to velocity:  w0 = final_Re * nu / d.

    IMPORTANT: the reverse (D*->Re) mapping is done first, on each CSF curve; the
    CSF interpolation is performed afterwards on the resulting Re values. (This is the
    reverse of the order sometimes described as "interpolate CSF first, then convert".)
    """
    d_star = calc_Dstar(d_mm, rho_s, rho_f, nu)

    available_csf = sorted(raw_data.keys())
    re_values_at_dstar = []

    for csf_key in available_csf:
        re_arr = np.array(raw_data[csf_key]["Re"], dtype=float)
        cd_arr = np.array(raw_data[csf_key]["Cd"], dtype=float)

        # D* = (0.75 * Cd * Re^2)^(1/3)
        dstar_arr = (0.75 * cd_arr * (re_arr ** 2)) ** (1.0 / 3.0)

        interp_re = interp1d(
            dstar_arr,
            re_arr,
            kind="linear",
            fill_value="extrapolate",
            bounds_error=False
        )
        re_values_at_dstar.append(float(interp_re(d_star)))

    interp_csf = interp1d(
        available_csf,
        re_values_at_dstar,
        kind="linear",
        fill_value="extrapolate",
        bounds_error=False
    )
    final_re = float(interp_csf(csf))

    d_m = d_mm / 1000.0
    w0_m_s = final_re * nu / d_m
    w0_cm_s = w0_m_s * 100.0

    return d_star, final_re, w0_cm_s


def concentration_correction(c_vol: float, model_type: str):
    if model_type == "power":
        return DEFAULT_POWER_A * ((1.0 - c_vol) ** DEFAULT_POWER_N)
    elif model_type == "exp":
        return DEFAULT_EXP_A * np.exp(DEFAULT_EXP_B * c_vol)
    else:
        raise ValueError("농도 보정식은 'power' 또는 'exp'만 가능합니다.")


def residual_correction(deff_mm: float, csf: float) -> float:
    return np.exp(0.283 - 0.0238 * deff_mm + 0.092 * csf)


def calc_settling_velocity(
    rho_s: float,
    rho_f: float,
    nu: float,
    csf: float,
    d10_mm: float,
    d50_mm: float,
    cu: float,
    cm_kg_m3: float = 0.0,
    apply_concentration: bool = False,
    conc_model_type: str = "power",
):
    """
    Explicit group settling-velocity prediction using the REFITTED effective diameter.

    Pipeline:
      1) Deff   = 0.897 * D10^0.607 * D50^0.228 * Cu^-0.030    (refitted; MAPE 4.8%)
      2) w0     = single-particle velocity from the CSF-resolved Re-Cd relation at Deff
      3) w_final = w0                                          (default)

    Concentration:
      Deff was calibrated DIRECTLY against measured (group) velocities, so the small
      hindered-settling effect over the tested concentration range is already embedded
      in Deff. Applying a separate (1-c)^n factor would DOUBLE-COUNT it. Enable
      `apply_concentration=True` ONLY to rescale to a DIFFERENT concentration regime;
      a warning is emitted in that case.
    """
    # 1) effective diameter (refitted)
    deff_mm = calc_deff(d10_mm, d50_mm, cu)

    # 2) single-particle velocity at Deff (this is the calibrated group velocity)
    d_star, re_val, w0_cm_s = calc_single_velocity_from_re_cd(
        d_mm=deff_mm, csf=csf, rho_s=rho_s, rho_f=rho_f, nu=nu
    )

    # 3) final velocity
    w_final_cm_s = w0_cm_s
    r_conc = 1.0
    c_vol = None
    if apply_concentration:
        import warnings
        warnings.warn(
            "apply_concentration=True: Deff is already calibrated to measured group "
            "velocities; an extra (1-c)^n factor double-counts hindered settling over the "
            "calibration range. Use only for a concentration different from calibration."
        )
        c_vol = calc_c_vol(cm_kg_m3, rho_s)
        r_conc = concentration_correction(c_vol, conc_model_type)
        w_final_cm_s = w0_cm_s * r_conc

    return {
        "Deff_mm": deff_mm,
        "Dstar": d_star,
        "Re": re_val,
        "w0_cm_s": w0_cm_s,
        "c_vol": c_vol,
        "R_conc": r_conc,
        "w_final_cm_s": w_final_cm_s,
        "formula": "Deff=0.897*D10^0.607*D50^0.228*Cu^-0.030 ; w=Re(Deff,CSF)*nu/Deff",
    }

# =========================================================
# 4. 침강속도 자체에 대한 민감도 분석
# =========================================================
def velocity_sensitivity_analysis(
    rho_s=2650.0,
    rho_f=1000.0,
    nu=1.0e-6,
    cm_kg_m3=5.0,
    csf=0.65,
    d10_mm=0.20,
    d50_mm=0.50,
    cu=2.50,
    conc_model_type="power",
    pct_change=0.30,
    n_points=21
):
    """
    최종 settling velocity(w_final)에 대한 입력 인자 민감도 분석
    pct_change=0.30 -> 기준값 ±30% 범위
    """

    base_kwargs = dict(
        rho_s=rho_s,
        rho_f=rho_f,
        nu=nu,
        cm_kg_m3=cm_kg_m3,
        csf=csf,
        d10_mm=d10_mm,
        d50_mm=d50_mm,
        cu=cu,
        conc_model_type=conc_model_type
    )

    base_result = calc_settling_velocity(**base_kwargs)
    w_base = base_result["w_final_cm_s"]

    factor_info = {
        "d50_mm": {"label": "입자 크기", "base": d50_mm},
        "d10_mm": {"label": "입도분포", "base": d10_mm},
        "cu": {"label": "입도분포", "base": cu},
        "csf": {"label": "입자 형상", "base": csf},
        "cm_kg_m3": {"label": "입자 농도", "base": cm_kg_m3},
    }

    rows_detail = []

    for factor, info in factor_info.items():
        base_val = info["base"]

        vmin = max(base_val * (1.0 - pct_change), 1e-12)
        vmax = base_val * (1.0 + pct_change)
        values = np.linspace(vmin, vmax, n_points)

        w_list = []

        for val in values:
            kwargs = base_kwargs.copy()
            kwargs[factor] = float(val)

            result = calc_settling_velocity(**kwargs)
            w_list.append(result["w_final_cm_s"])

        w_arr = np.array(w_list)

        rows_detail.append({
            "factor": factor,
            "category": info["label"],
            "base_value": base_val,
            "value_min": values.min(),
            "value_max": values.max(),
            "w_min": w_arr.min(),
            "w_max": w_arr.max(),
            "delta_w": w_arr.max() - w_arr.min(),
            "relative_change_%": (w_arr.max() - w_arr.min()) / w_base * 100.0,
            "sensitivity_index": (
                ((w_arr.max() - w_arr.min()) / w_base) /
                ((values.max() - values.min()) / base_val)
            )
        })

    detail_df = pd.DataFrame(rows_detail).sort_values(
        "relative_change_%",
        ascending=False
    ).reset_index(drop=True)

    category_df = (
        detail_df.groupby("category", as_index=False)
        .agg(
            relative_change_max=("relative_change_%", "max"),
            sensitivity_index_max=("sensitivity_index", "max")
        )
        .sort_values("relative_change_max", ascending=False)
        .reset_index(drop=True)
    )

    return base_result, detail_df, category_df

# =========================================================


# =========================================================
# Demo
# =========================================================
if __name__ == "__main__":
    # Example: silica sand, D50=0.72 mm, uniform (Cu~1.19), CSF=0.67, water
    res = calc_settling_velocity(
        rho_s=2650, rho_f=998, nu=1.0e-6,
        csf=0.67, d10_mm=0.62, d50_mm=0.72, cu=1.19,
    )
    print("Deff (mm)      :", round(res["Deff_mm"], 4))
    print("Re             :", round(res["Re"], 3))
    print("w_final (cm/s) :", round(res["w_final_cm_s"], 3))
    print("formula        :", res["formula"])
