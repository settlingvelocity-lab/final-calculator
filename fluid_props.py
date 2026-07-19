# -*- coding: utf-8 -*-
"""
Fluid properties (water / glycerin) vs temperature, volumetric concentration from
mass and container dimensions, and material-specific concentration correction y=a*c^b.

Concentration-correction coefficients y = w_s/w_0 = a * c^b, fitted from measured
hindered-settling data (농도.xlsx), capped at 1.0:
    silica sand (CSF 0.67): a=0.4617, b=-0.0777   (R^2=0.945)
    glass beads (CSF 1.00): a=0.5131, b=-0.0642   (R^2=0.967)
    gravel      (CSF 0.52): a=0.5049, b=-0.0987   (R^2=0.887)
    glycerin              : a=0.7004, b=-0.0523   (R^2=0.852)
For water, the coefficient set is selected by the closest CSF; glycerin uses its own set.
"""
import numpy as np

# ---- temperature tables (T in degC) ----
_WATER_T   = [0, 5, 10, 15, 20, 25, 30, 35, 40]
_WATER_RHO = [999.8, 1000.0, 999.7, 999.1, 998.2, 997.0, 995.6, 994.0, 992.2]      # kg/m^3
_WATER_NU  = [1.792e-6, 1.519e-6, 1.307e-6, 1.139e-6, 1.004e-6,
              0.893e-6, 0.801e-6, 0.724e-6, 0.658e-6]                              # m^2/s

# pure glycerin (approximate; strongly T-dependent — use measured values if available)
_GLY_T   = [20, 25, 30, 35, 40]
_GLY_RHO = [1261, 1258, 1255, 1252, 1249]                                          # kg/m^3
_GLY_NU  = [1.12e-3, 8.90e-4, 7.60e-4, 6.00e-4, 4.10e-4]                           # m^2/s


def get_fluid_props(fluid: str, T_C: float):
    """Return (rho_w, nu) for 'water' or 'glycerin' at temperature T_C (degC)."""
    if fluid == "water":
        rho = float(np.interp(T_C, _WATER_T, _WATER_RHO))
        nu  = float(np.interp(T_C, _WATER_T, _WATER_NU))
    elif fluid == "glycerin":
        rho = float(np.interp(T_C, _GLY_T, _GLY_RHO))
        nu  = float(np.interp(T_C, _GLY_T, _GLY_NU))
    else:
        raise ValueError("fluid must be 'water' or 'glycerin'")
    return rho, nu


def volumetric_concentration(mass_g: float, height_cm: float, length_cm: float,
                             width_cm: float, rho_s: float):
    """
    Compute mass concentration Cm (kg/m^3) and volumetric concentration c (-)
    from particle mass and a rectangular container (height x length x width).
    """
    V_m3 = (height_cm / 100.0) * (length_cm / 100.0) * (width_cm / 100.0)  # m^3
    if V_m3 <= 0:
        return 0.0, 0.0
    Cm = (mass_g / 1000.0) / V_m3      # kg/m^3
    c = Cm / rho_s                     # volumetric fraction
    return Cm, c


# ---- concentration-correction coefficients ----
_WATER_SETS = {  # keyed by CSF
    0.67: (0.4617, -0.0777),   # silica sand
    1.00: (0.5131, -0.0642),   # glass beads
    0.52: (0.5049, -0.0987),   # gravel
}
_GLY_SET = (0.7004, -0.0523)


def concentration_correction(c: float, fluid: str, CSF: float):
    """
    Hindered-settling ratio R = w_s/w_0 = a * c^b  (capped at 1.0).
    For water, the (a,b) set is chosen by the closest CSF; glycerin uses its own set.
    Returns R in (0, 1].
    """
    if c is None or c <= 0:
        return 1.0
    if fluid == "glycerin":
        a, b = _GLY_SET
    else:
        csf_keys = np.array(list(_WATER_SETS.keys()))
        nearest = float(csf_keys[np.argmin(np.abs(csf_keys - CSF))])
        a, b = _WATER_SETS[nearest]
    R = a * c ** b
    return float(min(R, 1.0))
