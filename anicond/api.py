# -*- coding: utf-8 -*-
"""
The three things the package does, each one function (files or nibabel images in, nibabel images out):

  iso_conductivity_map(labels)                                   labels -> sigma_iso map [X Y Z]
  tensors_from_dwi(dwi, bval, bvec, labels, models)              DWI -> DTI (+ tracts) -> DM / VN / TB tensors
  tensors_from_tracts(tracts, labels, dti=..., models)           your own whole-brain tracts -> TB (and DM / VN)

Tensors are [X Y Z 6] in S/m, components xx xy xz yy yz zz along the VOXEL axes of the model grid (as in the
study and as DIPY's diffusion tensors); spaces.tensors_to_world() turns them to world axes.
All three use the study's settings (Section 2, Appendix A.1) unless told otherwise.
"""
import os
import time
import warnings

import numpy as np
import nibabel as nib

from . import pipeline as pl
from . import registration as reg
from . import spaces as sp

STUDY_VOXEL_MM = 2.0          # the study's DWI grid
WINDOW_MM = 6.0               # TB's window: 3 voxels of 2 mm in the study (sphere radius 3 mm)
VOXEL_MM_RANGE = (1.5, 2.5)   # voxel sizes for which the study's tract-count thresholds are reasonable
MAX_VOXEL_ANISOTROPY = 1.25   # largest / smallest voxel edge


def _check_voxels(vs, models, log=None):
    """Voxel requirements (README): near-isotropic, about 1.5-2.5 mm. Returns the mean voxel size (mm)."""
    vs = np.asarray(vs, float)
    if vs.max() / vs.min() > MAX_VOXEL_ANISOTROPY:
        warnings.warn(f"voxels {np.round(vs, 2)} mm are not near-isotropic: DTI, tracking and TB's spherical window "
                      "assume near-isotropic voxels; reslice (voxel_mm=2.0)")
    v = float(np.exp(np.log(vs).mean()))
    if "tb" in models and not (VOXEL_MM_RANGE[0] <= v <= VOXEL_MM_RANGE[1]):
        warnings.warn(f"voxels of {v:.2f} mm: TB's thresholds (10 tracts through a voxel, 3 in its window) were set "
                      f"on the study's 2 mm voxels; consider voxel_mm=2.0")
    if "tb" in models and abs(v - STUDY_VOXEL_MM) > 0.05:
        r, _, ml = pl.tb_window(WINDOW_MM, v)
        _say(log, f"TB window: {WINDOW_MM:g} mm (radius {r:.2f} voxels of {v:.2f} mm; min in-window length "
                  f"{ml:.2f} voxels), as the study's 3 voxels of 2 mm")
    return v


def _reslice(d, voxel_mm, log=None):
    """The DWI resliced to isotropic voxel_mm voxels (trilinear), the direction of its axes kept."""
    from dipy.align.reslice import reslice
    vs = np.linalg.norm(d.affine[:3, :3], axis=0)
    data, aff = reslice(d.data, d.affine, tuple(vs), (float(voxel_mm),) * 3, order=1)
    _say(log, f"DWI resliced: {d.data.shape[:3]} at {np.round(vs, 2)} mm -> {data.shape[:3]} at {voxel_mm:g} mm")
    return pl.DWI(data, aff, d.bvals, d.bvecs)


def _registration(register, labels, gimg, fa, lab_fn, structural=None, b0=None, log=None):
    """The transform (or None) relating the model grid to the labels: register=True always registers;
    'auto' registers when the labels miss the grid or the median FA in the WM-related labels is below 0.25."""
    if register is True or register == "always":
        need = True
    elif register == "auto":
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                lab = lab_fn(sp.labels_on_grid(labels, gimg, log=lambda m: None))
            wm = np.isin(lab, pl.gnr.ls_wm_seg) & (fa > 0)
            med = float(np.median(fa[wm])) if wm.sum() >= 100 else 0.0
            need = med < 0.25
            _say(log, f"register='auto': median FA in the WM-related labels {med:.2f} -> "
                      f"{'registering' if need else 'no registration needed'}")
        except ValueError:
            need = True
            _say(log, "register='auto': the labels do not overlap the DWI grid -> registering")
    elif register in (False, None, "never"):
        return None
    else:
        raise ValueError(f"register={register!r}: False, True or 'auto'")
    if not need:
        return None
    fa_img = nib.Nifti1Image(np.asarray(fa, np.float32), gimg.affine)
    return reg.register_labels(labels, fa=fa_img, structural=structural, b0=b0, log=log)


def _say(log, msg):
    (log or print)(msg)


def _labels_array(img, wm_labels, aniso_labels):
    if wm_labels is not None or aniso_labels is not None:
        pl.gnr.use_labels(wm=wm_labels, aniso=aniso_labels)
    return np.asarray(img.dataobj).astype(np.int32)


def _check_ids(lab, unknown):
    known = set(pl.gnr.dict_cond_in_use)
    ids = set(np.unique(lab).tolist()) - {0}
    miss = sorted(ids - known)
    if miss and unknown == "error":
        raise ValueError(f"label ids {miss} are not in the conductivity table (ids {sorted(known)}); "
                         "give your own table (cond_table=...) or unknown='zero'")
    return miss


def _image(arr, affine, descrip):
    img = nib.Nifti1Image(np.asarray(arr, np.float32), affine)
    img.header["descrip"] = descrip.encode()[:79]
    img.set_sform(affine, code=1)
    img.set_qform(affine, code=1)
    return img


def _save(img, out_dir, name, log=None):
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        p = os.path.join(out_dir, name)
        nib.save(img, p)
        _say(log, f"  saved {p}")


# =============================================================================
# 1. labels -> isotropic conductivity map
# =============================================================================
def iso_conductivity_map(labels, cond_table=None, freq="1hz", unknown="error", out=None, log=None):
    """sigma_iso of each voxel's tissue (S/m) on the labels' grid.

    labels      NIfTI (path or image) of integer tissue ids
    cond_table  CSV with tissue_id and conductivity_iso_<freq> columns (default: the study's Table A1,
                anicond/tables/conductivity_table.csv)
    freq        the column: 1hz (tDCS, default), 10khz (TMS), or any column of the table
    unknown     'error' (default): label ids missing from the table are an error; 'zero': they get 0
    out         output file (optional)
    """
    pl.use_conductivities(freq, cond_table)
    img = sp.as_image(labels)
    lab = np.asarray(img.dataobj).astype(np.int32)
    miss = _check_ids(lab, unknown)
    sig = np.zeros(lab.shape, np.float32)
    for t, c in pl.gnr.dict_cond_in_use.items():
        sig[lab == t] = c
    res = _image(sig, img.affine, f"sigma_iso S/m {freq}")
    if miss:
        _say(log, f"  label ids without a conductivity (set to 0): {miss}")
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        nib.save(res, out)
        _say(log, f"  saved {out}")
    return res


# =============================================================================
# 2. DWI -> tensors
# =============================================================================
def tensors_from_dwi(dwi, bval, bvec, labels, models=("iso", "dm", "vn", "tb"), freq="1hz", cond_table=None,
                     out_dir=None, subject="subject", wm_labels=None, aniso_labels=None, save_tracts=True,
                     voxel_mm=None, window_mm=WINDOW_MM, register=False, structural=None, log=None):
    """The study's pipeline on the DWI grid: DTI (weighted least squares) -> DM, VN; + deterministic whole-brain
    tractography -> TB. Returns {'tensors': {model: image}, 'dti': image (6 components, mm^2/s), 'fa': image,
    'labels': image on the DWI grid, 'tracts': list (world RAS mm) or None}.

    dwi, bval, bvec  processed 4D DWI (NIfTI) and its FSL-style b-values / b-vectors (README: requirements)
    labels           tissue ids; on the DWI grid or on any other grid IN THE SAME WORLD SPACE (registered),
                     then resampled to the DWI grid (nearest neighbour); see register
    cond_table       a CSV, or a preset: 'study' (default, Table A1) or 'simnibs' (SimNIBS charm labels)
    wm_labels, aniso_labels   label ids of WM-related tissues (statistics) and of the tissues TB makes
                     anisotropic, when your ids differ from the table's (study: 13, 14 and 13, 14, 4)
    voxel_mm         reslice the DWI to isotropic voxels of this size first (e.g. 2.0); the tensors are then on
                     that grid. Needed only for clearly anisotropic voxels or voxels far from 1.5-2.5 mm
    window_mm        TB's window edge in mm (default 6: the study's 3 voxels of 2 mm, radius 3 mm), kept in mm
                     on other voxel sizes
    register         False (default: labels and DWI share a world space), True (register the labels to the DWI,
                     rigid), or 'auto' (only when they miss each other or the median FA in WM is below 0.25)
    structural       for register: the T1 / T2 the labels come from (registered to the mean b0); default: an
                     FA-like image of the labels, registered to the FA
    """
    t0 = time.perf_counter()
    pl.use_conductivities(freq, cond_table)
    models = [m.lower() for m in models]
    d = pl.load_dwi(os.fspath(dwi), os.fspath(bval), os.fspath(bvec))
    if voxel_mm:
        d = _reslice(d, voxel_mm, log)
    dimg = nib.Nifti1Image(np.zeros(d.shape, np.int8), d.affine)          # the model grid
    vs = sp.voxel_size(dimg)
    _say(log, f"DWI {d.data.shape}, {int((d.bvals < pl.B0_MAX).sum())} b0 + {int((d.bvals >= pl.B0_MAX).sum())} "
              f"directions; voxels {np.round(vs, 2)} mm")
    vmean = _check_voxels(vs, models, log)
    dti = pl.fit_dti(d, log=log)
    lab_fn = lambda im: _labels_array(im, wm_labels, aniso_labels)       # noqa: E731
    M = _registration(register, labels, dimg, dti["fa"], lab_fn, structural=structural,
                      b0=reg.mean_b0(d) if structural is not None else None, log=log)
    limg = sp.labels_on_grid(labels, dimg, transform=M, log=log)
    lab = lab_fn(limg)
    _check_ids(lab, "error")
    check_registration(dti["fa"], lab, log=log)
    tracts_vox = pl.track(d, dti, lab, log=log) if "tb" in models else None
    tensors = pl.estimate(models, lab, dti, tracts_vox, freq=freq, log=log, window_mm=window_mm, voxel_mm=vmean)
    out = {"tensors": {k: _image(v, dimg.affine, f"sigma tensor6 {k} {freq} S/m voxel axes") for k, v in tensors.items()},
           "dti": _image(dti_to_tensor6(dti), dimg.affine, "D tensor6 mm2/s voxel axes"),
           "fa": _image(dti["fa"], dimg.affine, "FA"), "labels": limg,
           "tracts": None if tracts_vox is None else [nib.affines.apply_affine(dimg.affine, t) for t in tracts_vox],
           "transform": M, "_dti": dti}
    if out_dir:
        for k, img in out["tensors"].items():
            _save(img, out_dir, f"{subject}_{pl.MODELS[k]}.nii.gz", log)
        _save(out["dti"], out_dir, f"{subject}_dti_tensor.nii.gz", log)
        _save(out["fa"], out_dir, f"{subject}_dti_fa.nii.gz", log)
        if not sp.same_grid(labels, dimg) or M is not None:
            _save(limg, out_dir, f"{subject}_labels_dwi.nii.gz", log)
        if M is not None:
            reg.save_transform(M, os.path.join(out_dir, f"{subject}_dwi_to_labels.txt"))
        if out["tracts"] is not None and save_tracts:
            p = os.path.join(out_dir, f"{subject}_tracts.trk")
            pl.save_tracts(tracts_vox, dimg, p)
            _say(log, f"  saved {p}")
    _say(log, f"tensors_from_dwi: {time.perf_counter() - t0:.0f} s")
    return out


# =============================================================================
# 3. tracts (+ labels, + diffusion tensors) -> tensors
# =============================================================================
def tensors_from_tracts(tracts, labels, dti=None, models=("tb",), grid=None, space="ras", fallback="vn",
                        freq="1hz", cond_table=None, min_length_mm=20.0, out_dir=None, subject="subject",
                        wm_labels=None, aniso_labels=None, window=None, window_mm=WINDOW_MM, register=False,
                        log=None):
    """TB from your own whole-brain tracts; DM and VN too when diffusion tensors are given.

    tracts   a tract file (.trk, .tck, .trx, legacy .vtk) or a list of [P 3] arrays in world RAS mm; whole-brain,
             in the SAME WORLD SPACE as the labels (see space)
    labels   tissue ids (NIfTI); resampled to `grid` when that differs
    dti      the diffusion tensors, needed by DM and VN and by TB's VN fallback (the study's TB): a 6-component
             NIfTI (xx xy xz yy yz zz along its voxel axes, as saved by tensors_from_dwi), or a tuple
             (dwi, bval, bvec) to fit them as the study did. Without it, models = ('tb',) and fallback='iso'.
    grid     the model grid (an image or path): default the dti's grid, else the labels'. Near-isotropic
             voxels of about 1.5-2.5 mm (the study: 2 mm); resample_tensors() moves a dti to another grid.
    space    for .vtk tracts: 'ras' (default), 'lps' or 'voxel' (voxel indices of `grid`)
    fallback 'vn' (the study: voxels with too few tracts get VN with TB's bounds) or 'iso' (sigma_iso there)
    window_mm  TB's window edge in mm (default 6: the study's 3 voxels of 2 mm), kept in mm on other voxel sizes
    window   TB's window edge in voxels instead (odd: 1, 3, 5), as the study's code takes it
    register False (default), True or 'auto': rigid registration of the labels to the dti's FA (needs dti);
             the tracts are taken to be in the labels' world and are moved with them
    """
    t0 = time.perf_counter()
    pl.use_conductivities(freq, cond_table)
    models = [m.lower() for m in models]
    # --- diffusion tensors and the model grid
    dimg, dti_d = None, None
    if dti is not None:
        if isinstance(dti, (tuple, list)):
            d = pl.load_dwi(*[os.fspath(x) for x in dti])
            dimg = nib.load(os.fspath(dti[0]))
            dti_d = None                      # fitted below
        else:
            dimg = sp.as_image(dti)
            dti_d = dti_from_tensor6(np.asarray(dimg.dataobj, np.float64))
    need_dti = [m for m in models if m in ("dm", "vn")] + (["tb"] if "tb" in models and fallback == "vn" else [])
    if need_dti and dimg is None:
        raise ValueError(f"{', '.join(m.upper() for m in need_dti)} need the diffusion tensors (dti=...); "
                         "for TB alone use fallback='iso'")
    gimg = sp.as_image(grid) if grid is not None else (dimg if dimg is not None else sp.as_image(labels))
    if dimg is not None and not sp.same_grid(dimg, gimg):
        raise ValueError("grid must be the diffusion tensors' grid (resample the tensors yourself, or omit grid)")
    vmean = _check_voxels(sp.voxel_size(gimg), models, log)
    if dimg is not None and dti_d is None:
        dti_d = pl.fit_dti(d, log=log)
    lab_fn = lambda im: _labels_array(im, wm_labels, aniso_labels)       # noqa: E731
    M = None
    if register not in (False, None, "never"):
        if dti_d is None:
            raise ValueError("register needs the diffusion tensors (dti=...)")
        M = _registration(register, labels, gimg, dti_d["fa"], lab_fn, log=log)
    limg = sp.labels_on_grid(labels, gimg, transform=M, log=log)
    lab = lab_fn(limg)
    _check_ids(lab, "error")
    if dti_d is None:                          # TB with the isotropic fallback: unit isotropic diffusion
        dti_d = {"evals": np.ones(lab.shape + (3,)), "evecs": np.broadcast_to(np.eye(3), lab.shape + (3, 3)).copy(),
                 "fa": np.zeros(lab.shape)}
    else:
        check_registration(dti_d["fa"], lab, log=log)
    # --- tracts on the model grid
    lines = None
    if "tb" in models:
        lines = sp.load_tracts(tracts, reference=gimg, space=space) if not isinstance(tracts, list) else tracts
        if M is not None:                                  # labels' world -> the model grid's world
            Mi = np.linalg.inv(M)
            lines = [nib.affines.apply_affine(Mi, t) for t in lines]
        n0 = len(lines)
        if min_length_mm:
            lines = [t for t in lines if sp.tract_length(t) >= min_length_mm]
        vox = sp.tracts_to_voxels(lines, gimg.affine)
        step, step_vox = sp.median_step(vox), pl.STEP_SIZE / vmean          # the study's step, 0.875 mm
        if step * vmean > 1.0:
            vox = sp.resample_tracts(vox, step_vox)
            _say(log, f"tracts: median step {step * vmean:.2f} mm -> resampled to {pl.STEP_SIZE} mm")
        _say(log, f"tracts: {len(vox)} of {n0} kept (>= {min_length_mm:g} mm)")
        check_tracts(vox, lab, dti_d if dimg is not None else None, log=log)
        lines = vox
    tensors = {}
    for m in models:
        if m == "tb" and fallback == "iso":
            dd = {"evals": np.ones(lab.shape + (3,)), "evecs": np.broadcast_to(np.eye(3), lab.shape + (3, 3)).copy()}
        else:
            dd = dti_d
        if m == "tb" and window:
            from cond_models.tractbased import TractBasedModel
            t6 = TractBasedModel(window=window)(dd["evals"], dd["evecs"], segs=lab, streamlines=lines)
            tensors[m] = t6
            continue
        tensors.update(pl.estimate([m], lab, dd, lines, freq=freq, log=log, window_mm=window_mm, voxel_mm=vmean))
    out = {"tensors": {k: _image(v, gimg.affine, f"sigma tensor6 {k} {freq} S/m voxel axes") for k, v in tensors.items()},
           "labels": limg, "transform": M, "_dti": dti_d if dimg is not None else None}
    if out_dir:
        for k, img in out["tensors"].items():
            _save(img, out_dir, f"{subject}_{pl.MODELS[k]}.nii.gz", log)
        if M is not None:
            _save(limg, out_dir, f"{subject}_labels_grid.nii.gz", log)
            reg.save_transform(M, os.path.join(out_dir, f"{subject}_grid_to_labels.txt"))
    _say(log, f"tensors_from_tracts: {time.perf_counter() - t0:.0f} s")
    return out


def tensors_from_dti(dti, labels, models=("dm", "vn"), **kw):
    """DM / VN (and Iso) from diffusion tensors you already have: a 6-component NIfTI (mm^2/s, xx xy xz yy yz zz
    along its voxel axes; e.g. read_fsl_dtifit()), or (dwi, bval, bvec). Same options as tensors_from_tracts."""
    models = [m.lower() for m in models]
    if "tb" in models:
        raise ValueError("TB needs tracts: use tensors_from_tracts")
    return tensors_from_tracts(None, labels, dti=dti, models=models, **kw)


# =============================================================================
# Helpers
# =============================================================================
def dti_to_tensor6(dti):
    from cond_models.base import to_tensor6
    ev, V = dti["evals"], dti["evecs"]
    D = np.einsum("...ik,...k,...jk->...ij", V, ev, V)
    return to_tensor6(D)


def dti_from_tensor6(t6):
    """{'evals' descending, 'evecs', 'fa'} of a [X Y Z 6] diffusion tensor; zero where the tensor is zero
    (no fit), as DIPY gives them."""
    from cond_models.base import eig_from_tensor6
    t6 = np.nan_to_num(np.asarray(t6, np.float64))
    _, ev, V = eig_from_tensor6(t6)
    none = ~np.any(t6 != 0, axis=-1)
    ev[none] = 0.0
    V[none] = 0.0
    md = ev.mean(-1, keepdims=True)
    fa = np.sqrt(1.5 * ((ev - md) ** 2).sum(-1) / np.maximum((ev ** 2).sum(-1), 1e-30))
    return {"evals": ev, "evecs": V, "fa": np.where(none, 0.0, fa)}


def check_registration(fa, lab, log=None):
    """Warn when the WM labels do not sit on anisotropic diffusion (labels and DWI probably not registered)."""
    wm = np.isin(lab, pl.gnr.ls_wm_seg) & (fa > 0)
    if wm.sum() < 100:
        warnings.warn("no WM-related label voxel has a diffusion tensor: are the labels and the DWI registered?")
        return None
    med = float(np.median(fa[wm]))
    _say(log, f"check: median FA in the WM-related labels {med:.2f} (sample subject IXI258: 0.35)")
    if med < 0.25:
        warnings.warn(f"median FA in WM is only {med:.2f}: are the labels and the DWI registered?")
    return med


def check_tracts(vox, lab, dti=None, log=None):
    """Space checks of the tracts on the model grid: the share of their points inside the intracranial labels and,
    with diffusion tensors, the mean |cos| between the tract direction and DTI's principal axis where FA > 0.4
    (IXI258: 0.95; 0.60 when LPS tracts are read as RAS, whose mirror image still lies in the brain)."""
    pts = np.rint(np.concatenate(vox[: min(len(vox), 5000)])).astype(int) if vox else np.zeros((0, 3), int)
    ok = np.all((pts >= 0) & (pts < np.array(lab.shape)), axis=1)
    inside = np.zeros(len(pts), bool)
    inside[ok] = np.isin(lab[tuple(pts[ok].T)], pl.INTRACRANIAL_LABELS)
    share = float(inside.mean()) if len(pts) else 0.0
    _say(log, f"check: {100 * share:.0f}% of the tract points lie in intracranial labels")
    if share < 0.8:
        warnings.warn(f"only {100 * share:.0f}% of the tract points are inside the brain labels: wrong space "
                      "(try space='lps' for VTK files) or tracts not registered to the labels?")
    if dti is not None:
        cs = []
        for t in vox[: min(len(vox), 20000)]:
            d = np.diff(t, axis=0)
            n = np.linalg.norm(d, axis=1)
            mid = np.rint(0.5 * (t[1:] + t[:-1])[n > 0]).astype(int)
            d = d[n > 0] / n[n > 0, None]
            inb = np.all((mid >= 0) & (mid < np.array(lab.shape)), axis=1)
            mid, d = mid[inb], d[inb]
            sel = dti["fa"][tuple(mid.T)] > 0.4
            cs.append(np.abs(np.sum(dti["evecs"][tuple(mid[sel].T)][:, :, 0] * d[sel], axis=1)))
        cs = np.concatenate(cs) if cs else np.zeros(0)
        if len(cs):
            agree = float(cs.mean())
            _say(log, f"check: tracts vs DTI principal axis, mean |cos| {agree:.2f} where FA > 0.4 (IXI258: 0.95)")
            if agree < 0.8:
                warnings.warn(f"the tracts do not follow the diffusion tensors (mean |cos| {agree:.2f}): wrong space "
                              "(e.g. LPS read as RAS: space='lps') or tracts from another subject / registration?")
    return share
