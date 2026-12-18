# -*- coding: utf-8 -*-
"""
Compare the models' tensors as in the manuscript (Section 3.1, Figure 2, Table 2a).

Over the WM-related voxels (WM, brainstem) with a valid diffusion tensor (finite, sigma_1 > sigma_3 > 0 in DTI):
  s1_s3        sigma_1 / sigma_3 (anisotropy ratio)
  angle_deg    angle between the principal axes of the conductivity (C) and diffusion (D) tensors, 0-90 deg
  seff_siso    sigma_eff / sigma_iso: the spherical mean of the effective conductivity (Kangasmaa et al. 2025)
               over the isotropic value; 1 for VN-like volume and TB by construction of K, up to the bounds
  perp_siso    sigma_perp / sigma_iso, sigma_perp = (sigma_2 + sigma_3) / 2 (the Discussion's across-fiber value)
  tb_fallback  TB only: share of the voxels where TB fell back to VN (too few tracts)
voxel_values() gives the per-voxel values for the histograms of Figure 2.
"""
import numpy as np

from . import pipeline as pl

KEYS = ("s1_s3", "angle_deg", "seff_siso", "perp_siso")


def valid_wm(labels, dti):
    ok = np.isin(labels, pl.gnr.ls_wm_seg)
    if dti is not None:
        d = dti["evals"]
        ok &= np.all(np.isfinite(d), axis=-1) & (d[..., 2] > 0) & (d[..., 0] > d[..., 2])
    return ok


def voxel_values(t6, labels, dti=None):
    """{key: per-voxel values} over valid_wm (angle only with dti)."""
    from cond_models.base import eig_from_tensor6
    from core.cond.lib_effcond import eff_cond_spherical_mean
    ok = valid_wm(labels, dti)
    _, ev, V = eig_from_tensor6(np.asarray(t6)[ok])
    s_iso = np.array([pl.gnr.dict_cond_in_use[int(t)] for t in labels[ok]])
    perp = 0.5 * (ev[:, 1] + ev[:, 2])
    out = {"s1_s3": ev[:, 0] / np.maximum(ev[:, 2], 1e-12),
           "seff_siso": eff_cond_spherical_mean(ev[:, 0], perp) / s_iso,
           "perp_siso": perp / s_iso}
    if dti is not None:
        cosang = np.abs(np.sum(V[:, :, 0] * dti["evecs"][ok][:, :, 0], axis=-1))
        out["angle_deg"] = np.degrees(np.arccos(np.clip(cosang, 0.0, 1.0)))
    return out


def tb_fallback_mask(t6_tb, labels, dti, tol=1e-6):
    """Voxels where the TB tensor equals the VN tensor with TB's bounds (TB's fallback), over valid_wm."""
    from cond_models.base import to_tensor6
    from cond_models.tractbased import FALLBACK_MAX_COND_REL, FALLBACK_MAX_RATIO
    from cond_models.volumenormalized import VolumeNormalizedModel
    C_fb = VolumeNormalizedModel(max_cond=FALLBACK_MAX_COND_REL, max_ratio=FALLBACK_MAX_RATIO).compute(
        dti["evals"], dti["evecs"], segs=labels)[0]
    return np.abs(np.asarray(t6_tb) - to_tensor6(C_fb)).max(axis=-1) < tol


def model_measures(tensors, labels, dti=None):
    """One row per model: the means of KEYS over valid_wm (+ TB's fallback share). tensors: {model: [X Y Z 6]}."""
    rows = []
    ok = valid_wm(labels, dti)
    for key, t6 in tensors.items():
        v = voxel_values(t6, labels, dti)
        row = {"model": key.upper(), "n_voxels": int(ok.sum())}
        for k in KEYS:
            row[k] = round(float(np.mean(v[k])), 4) if k in v else None
        if key == "iso":
            row["angle_deg"] = None
        row["tb_fallback"] = (round(float(tb_fallback_mask(t6, labels, dti)[ok].mean()), 4)
                              if key == "tb" and dti is not None else None)
        rows.append(row)
    return rows


def format_measures(rows):
    f = lambda v, n: "-" if v is None else f"{v:.{n}f}"                       # noqa: E731
    out = [f"{'model':5s} {'s1/s3':>6s} {'angle':>6s} {'seff/siso':>9s} {'sperp/siso':>10s} {'TB fallback':>11s}"]
    for r in rows:
        fb = "-" if r["tb_fallback"] is None else f"{100 * r['tb_fallback']:.1f}%"
        out.append(f"{r['model']:5s} {f(r['s1_s3'], 2):>6s} {f(r['angle_deg'], 1):>6s} {f(r['seff_siso'], 3):>9s} "
                   f"{f(r['perp_siso'], 3):>10s} {fb:>11s}")
    out.append(f"(means over {rows[0]['n_voxels']} WM-related voxels with a valid diffusion tensor)")
    return "\n".join(out)
