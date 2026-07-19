# -*- coding: utf-8 -*-
"""
Settling-velocity calculator: physics (refitted Deff -> single-particle Re-Cd)
+ GPR residual correction.

Pipeline for a new sample:
  1) Deff   = 0.897 * D10^0.607 * D50^0.228 * Cu^-0.030          (refitted effective diameter)
  2) w_phys = single-particle velocity from the CSF-resolved Re-Cd relation, evaluated at Deff
  3) r_hat  = GPR residual prediction  (target r = w_measured(conc-corrected) - w_phys)
  4) w_pred = w_phys + r_hat            (+/- sigma from the GPR)

Model: gpr_residual_model.joblib  (GPR trained on 26 specimens, 7 selected inputs).
  Selected inputs : Dstar, CSF, Cu, D10, D50, nu, c
  Removed in feature selection : Cm (=c), R (in Dstar), D60 (=D50)
  Repeated 5-fold CV: physics-only 65.4%  ->  physics + GPR residual 10.5% (MAPE).

Requires calculator_refitted_Deff.py (physics core) in the same folder.

NOTE (target): the GPR corrects toward the concentration-corrected (single-particle-
equivalent) velocity. To obtain the actual hindered group velocity, multiply by (1-c)^n;
over the tested concentration range (c ~ 0.002-0.011) this is a ~1-2% effect and is
reported separately below.

NOTE (extrapolation): with only 4 materials, the residual model interpolates within the
observed domain but should not be trusted far outside the training ranges (esp. the
high-viscosity glycerin regime, which carries most of the residual). out_of_range flags this.
"""

import numpy as np
import joblib
from calculator_refitted_Deff import calc_deff, calc_single_velocity_from_re_cd, calc_Dstar

MODEL_PATH = "gpr_residual_model.joblib"

# ----------------------------------------------------------------------
# Applicability guideline: the model is calibrated ONLY within the ranges
# of the experimental program below. Outside these, predictions are
# extrapolations and are not reliable.
# ----------------------------------------------------------------------
VALID_RANGES = {
    "D10_mm": (0.20, 16.5),
    "D50_mm": (0.69, 17.5),
    "Cu":     (1.18, 7.25),
    "CSF":    (0.52, 1.00),
    "rho_s":  (2430, 2650),
    "rho_f":  (998, 1261),
    "nu":     (1.0e-6, 1.12e-3),
    "c":      (0.0019, 0.0113),
}
# CSF + fluid combinations actually tested
TESTED_COMBINATIONS = [
    "Glass beads  (CSF=1.00, water)",
    "Silica sand  (CSF=0.67, water)",
    "Gravel       (CSF=0.52, water)",
    "Coarse grain (CSF=0.52, glycerin)",
]


def richardson_zaki_exponent(Re):
    """Regime-dependent hindered-settling exponent n (Richardson & Zaki, 1954)."""
    if Re < 0.2:
        return 4.65
    elif Re < 1.0:
        return 4.35 * Re ** -0.03
    elif Re < 500.0:
        return 4.45 * Re ** -0.10
    else:
        return 2.39
_bundle = None


def _load():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def predict_settling_velocity(
    D10_mm, D50_mm, Cu, CSF,
    rho_s=2650.0, rho_f=998.0, nu=1.0e-6, c=0.0,
    apply_hindered=True,
):
    """
    Predict settling velocity with physics + GPR residual correction.

    Parameters
    ----------
    D10_mm, D50_mm : characteristic diameters (mm)
    Cu             : uniformity coefficient (D60/D10)
    CSF            : Corey shape factor
    rho_s, rho_f   : particle / fluid density (kg/m^3)
    nu             : kinematic viscosity (m^2/s)
    c              : volumetric concentration (-)
    apply_hindered : if True, also return the hindered group velocity = w * (1-c)^n

    Returns
    -------
    dict with Deff_mm, w_phys, r_hat, w_pred_cm_s, sigma_cm_s, ci95, out_of_range,
    and (optionally) w_group_cm_s.
    """
    b = _load()
    model, feats, ranges = b["model"], b["features"], b["ranges"]

    # 1) physics
    deff = calc_deff(D10_mm, D50_mm, Cu)
    d_star_p, re_val, w_phys = calc_single_velocity_from_re_cd(deff, CSF, rho_s, rho_f, nu)

    # 2) features (Dstar uses D50, consistent with training)
    dstar = calc_Dstar(D50_mm, rho_s, rho_f, nu)
    fmap = {"Dstar": dstar, "CSF": CSF, "Cu": Cu, "D10": D10_mm,
            "D50": D50_mm, "nu": nu, "c": c}
    x = np.array([[fmap[f] for f in feats]], dtype=float)

    # 3) GPR residual + uncertainty
    xs = model.named_steps["s"].transform(x)
    r_hat, sigma = model.named_steps["m"].predict(xs, return_std=True)
    r_hat = float(r_hat[0]); sigma = float(sigma[0])

    w_pred = w_phys + r_hat

    # applicability check against the EXPERIMENTAL ranges (guideline)
    checkmap = {"D10_mm": D10_mm, "D50_mm": D50_mm, "Cu": Cu, "CSF": CSF,
                "rho_s": rho_s, "rho_f": rho_f, "nu": nu, "c": c}
    oor = [k for k, v in checkmap.items()
           if not (VALID_RANGES[k][0] <= v <= VALID_RANGES[k][1])]

    # concentration (hindered-settling) correction, regime-dependent via Re
    n_rz = richardson_zaki_exponent(re_val)
    w_group = w_pred * (1.0 - c) ** n_rz if (apply_hindered and c > 0) else w_pred

    return {
        "Deff_mm": deff,
        "Re": re_val,
        "w_phys": w_phys,
        "r_hat": r_hat,
        "w_equivalent_cm_s": w_pred,          # single-particle-equivalent (before hindering)
        "n_richardson_zaki": n_rz,
        "w_pred_cm_s": w_group,               # actual settling velocity at concentration c
        "sigma_cm_s": sigma,
        "ci95_cm_s": (w_group - 1.96 * sigma, w_group + 1.96 * sigma),
        "out_of_range_features": oor,
        "in_range": (len(oor) == 0),
    }


if __name__ == "__main__":
    # demo: silica sand, D50=0.72 mm, uniform (Cu~1.19), CSF=0.67, water
    res = predict_settling_velocity(
        D10_mm=0.62, D50_mm=0.72, Cu=1.19, CSF=0.67,
        rho_s=2650, rho_f=998, nu=1.0e-6, c=0.0019,
    )
    print("Deff (mm)      :", round(res["Deff_mm"], 4))
    print("w_phys (cm/s)  :", round(res["w_phys"], 3))
    print("residual r_hat :", round(res["r_hat"], 3))
    print("w_pred (cm/s)  :", round(res["w_pred_cm_s"], 3),
          "+/-", round(res["sigma_cm_s"], 3))
    print("95% CI         :", tuple(round(v, 2) for v in res["ci95_cm_s"]))
    print("out-of-range   :", res["out_of_range_features"] or "none")
