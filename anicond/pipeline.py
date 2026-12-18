# -*- coding: utf-8 -*-
"""
The pipeline of the study, on the DWI grid:

    processed DWI + labels --> DTI (D tensors) --> DM, VN
    processed DWI + labels --> DTI + whole-brain tracts --> TB
    labels --> Iso

Each step is a plain function, so the package can be used as a library:

    import anicond
    dwi = anicond.load_dwi("dwi.nii.gz", "dwi.bval", "dwi.bvec")
    labels = anicond.load_labels("labels_on_dwi_grid.nii.gz", dwi)
    dti = anicond.fit_dti(dwi)
    tracts = anicond.track(dwi, dti, labels)
    tensors = anicond.estimate(["iso", "dm", "vn", "tb"], labels, dti, tracts, freq="1hz")

The settings are those of the study (Appendix A.1): DTI by weighted least squares inside a
dilated Otsu mask of the b0; deterministic tracking on CSA-ODF peaks (SH order 6, 724-direction
sphere, relative peak threshold 0.5, 45 deg minimum separation), one seed per voxel, step
0.875 mm, mask = FA >= 0.2 inside the intracranial labels, tracts >= 20 mm kept.
"""
import os
import sys
import time

import numpy as np
import nibabel as nib

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY_CODE = os.path.join(HERE, "models")
if STUDY_CODE not in sys.path:
    sys.path.insert(0, STUDY_CODE)

from core import general as gnr                                  # noqa: E402  (study settings)
from core.cond.lib_effcond import eff_cond_spherical_mean        # noqa: E402
from cond_models.base import eig_from_tensor6                    # noqa: E402

# --- settings of the study (p1_common/b4, b6; core/med/lib_dwi, lib_tract) ---
DTI_FIT_METHOD = "WLS"
B0_MAX = 50                          # b-values below this count as b0
FA_THR = 0.2                         # tracking mask
INTRACRANIAL_LABELS = [1, 4, 5, 6, 8, 13, 14, 15]    # blood, cerebellum, CSF, CSF/meninges, GM, WM, brainstem
                                                     # (replaced by the table's "intracranial" column, if any)
SH_ORDER = 6
PEAK_THRESHOLD = 0.5
MIN_SEPARATION_ANGLE = 45            # deg
STEP_SIZE = 0.875                    # mm
SEED_DENSITY = 1
MIN_TRACT_MM = 20.0

MODELS = {"iso": "iso_seg", "dm": "aniso_dm", "vn": "aniso_vn", "tb": "aniso_tb"}   # key -> file tag
MODEL_NAMES = {"iso": "Iso (isotropic, segmentation-based)", "dm": "DM (direct mapping)",
               "vn": "VN (volume-normalized)", "tb": "TB (tract-based, proposed)"}
FREQS = ("1hz", "10khz")             # tDCS, TMS (Table A1); other columns of the table also work


def _say(log, msg):
    (log or print)(msg)


# =============================================================================
# Inputs
# =============================================================================
class DWI:
    """Processed DWI on its grid: data [X Y Z N], affine, b-values, unit b-vectors [3 N]."""

    def __init__(self, data, affine, bvals, bvecs):
        self.data, self.affine, self.bvals, self.bvecs = data, affine, bvals, bvecs

    @property
    def shape(self):
        return self.data.shape[:3]

    def gtab(self):
        from dipy.core.gradients import gradient_table
        return gradient_table(bvals=self.bvals, bvecs=self.bvecs)


def load_dwi(dwi_fpath, bval_fpath, bvec_fpath):
    """A 4D DWI NIfTI and its FSL-style bval / bvec text files."""
    img = nib.load(dwi_fpath)
    data = img.get_fdata()
    if data.ndim != 4:
        raise ValueError(f"{dwi_fpath}: a 4D image is needed, got shape {data.shape}")
    bvals = np.loadtxt(bval_fpath).ravel()
    bvecs = np.loadtxt(bvec_fpath)
    if bvecs.shape[0] != 3 and bvecs.shape[1] == 3:
        bvecs = bvecs.T
    if data.shape[-1] != len(bvals) or bvecs.shape[1] != len(bvals):
        raise ValueError(f"{data.shape[-1]} volumes, {len(bvals)} b-values, {bvecs.shape[1]} b-vectors")
    if not np.any(bvals < B0_MAX):
        raise ValueError("no b0 volume (b < 50)")
    return DWI(data, img.affine, bvals, bvecs)


def load_labels(label_fpath, grid=None):
    """Tissue labels (ids of Table A1) on the DWI grid; checked against grid (a DWI) if given."""
    img = nib.load(label_fpath)
    labels = np.asarray(img.dataobj).astype(np.int32)
    if grid is not None and (labels.shape != grid.shape or not np.allclose(img.affine, grid.affine, atol=1e-4)):
        raise ValueError(f"{label_fpath}: labels must be on the DWI grid {grid.shape} (got {labels.shape})")
    return labels, img.affine


# =============================================================================
# Steps
# =============================================================================
def brain_mask(b0):
    """The study's DTI mask: median Otsu on the b0, dilated by 5% of the smallest dimension."""
    # DIPY takes scikit-image's Otsu threshold when installed (as in the study); its own one differs slightly
    from dipy.segment.mask import median_otsu
    from scipy.ndimage import binary_dilation
    _, mask = median_otsu(b0, median_radius=2, numpass=1)
    mask = binary_dilation(mask, iterations=int(0.05 * min(mask.shape)))
    return mask


def fit_dti(dwi, log=None):
    """Diffusion tensors: {'evals' [X Y Z 3] (descending), 'evecs' [X Y Z 3 3], 'fa' [X Y Z]}."""
    from dipy.reconst.dti import TensorModel, fractional_anisotropy
    t0 = time.perf_counter()
    gtab = dwi.gtab()
    b0 = dwi.data[..., np.flatnonzero(dwi.bvals < B0_MAX)[0]]
    mask = brain_mask(b0)
    if mask.sum() < 100:
        mask = b0 > np.percentile(b0, 30)
    fit = TensorModel(gtab, fit_method=DTI_FIT_METHOD).fit(dwi.data, mask=mask)
    evals, evecs = fit.evals, fit.evecs
    fa = np.nan_to_num(fractional_anisotropy(np.clip(evals, 1e-12, None)))
    _say(log, f"DTI: {int(mask.sum())} voxels fitted ({time.perf_counter() - t0:.1f} s)")
    return {"evals": evals, "evecs": evecs, "fa": fa}


def track(dwi, dti, labels, log=None):
    """Whole-brain deterministic tractography; tracts as [P 3] arrays in DWI voxel coordinates."""
    from dipy.data import get_sphere
    from dipy.direction import peaks_from_model
    from dipy.reconst.shm import CsaOdfModel
    from dipy.tracking import utils
    from dipy.tracking.local_tracking import LocalTracking
    from dipy.tracking.stopping_criterion import BinaryStoppingCriterion
    from dipy.tracking.streamline import Streamlines, length
    t0 = time.perf_counter()
    gtab = dwi.gtab()
    mask = ((dti["fa"] >= FA_THR) & np.isin(labels, INTRACRANIAL_LABELS)).astype(np.float64)
    peaks = peaks_from_model(model=CsaOdfModel(gtab, sh_order_max=SH_ORDER), data=dwi.data, mask=mask,
                             sphere=get_sphere(name="repulsion724"), relative_peak_threshold=PEAK_THRESHOLD,
                             min_separation_angle=MIN_SEPARATION_ANGLE, return_sh=False, return_odf=False,
                             normalize_peaks=True)
    seeds = utils.seeds_from_mask(mask, affine=dwi.affine, density=SEED_DENSITY)
    lines = Streamlines(LocalTracking(peaks, BinaryStoppingCriterion(mask), seeds, affine=dwi.affine,
                                      step_size=STEP_SIZE))
    lines = [s for s in lines if length(s) >= MIN_TRACT_MM]          # world mm
    inv = np.linalg.inv(dwi.affine)
    vox = [s @ inv[:3, :3].T + inv[:3, 3] for s in lines]            # -> voxel coordinates
    _say(log, f"Tracts: {len(vox)} (mask {int(mask.sum())} voxels; {time.perf_counter() - t0:.1f} s)")
    return vox


TABLES_DIR = os.path.join(HERE, "tables")
TABLES = {"study": os.path.join(TABLES_DIR, "conductivity_table.csv"),          # Table A1 (the study's labels)
          "simnibs": os.path.join(TABLES_DIR, "conductivity_table_simnibs.csv")}  # SimNIBS charm labels
ROLE_COLUMNS = ("wm_related", "anisotropic", "intracranial")


def table_path(table=None):
    """A conductivity table: None or 'study' (Table A1), 'simnibs' (SimNIBS charm labels) or a CSV path."""
    if table is None:
        return os.environ.get("ANICOND_COND_CSV") or TABLES["study"]
    t = os.fspath(table)
    if t.lower() in TABLES:
        return TABLES[t.lower()]
    if not os.path.isfile(t):
        raise FileNotFoundError(f"conductivity table {t!r}: not a file nor one of {list(TABLES)}")
    return t


def table_roles(table=None):
    """{role: [label ids]} from the table's 0/1 columns wm_related, anisotropic, intracranial (None if absent).
    wm_related: tensor statistics and the registration checks; anisotropic: the tissues given a tensor;
    intracranial: the tracking mask."""
    import csv
    with open(table_path(table), newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or not all(c in rows[0] for c in ROLE_COLUMNS):
        return None
    return {c: [int(r["tissue_id"]) for r in rows if str(r[c]).strip() in ("1", "1.0", "yes", "true")]
            for c in ROLE_COLUMNS}


def use_conductivities(freq="1hz", csv_fpath=None):
    """The sigma_iso column (and table) every model uses; returns {tissue id: S/m}.
    csv_fpath: a CSV, or a preset name ('study', 'simnibs'). The table's role columns, when present, set the
    WM-related, anisotropic and intracranial label ids."""
    p = table_path(csv_fpath)
    d = dict(gnr.use_conductivities(freq, p))
    roles = table_roles(p)
    if roles:
        wm = roles["wm_related"]                         # WM-related first (study order 13, 14, 4): TB takes
        aniso = [i for i in wm if i in roles["anisotropic"]] + [i for i in roles["anisotropic"] if i not in wm]
        gnr.use_labels(wm=wm, aniso=aniso)               # the first id's sigma_iso as its default
        INTRACRANIAL_LABELS[:] = roles["intracranial"]
    return d


def tb_window(window_mm=6.0, voxel_mm=2.0):
    """TB's window for a voxel size: (radius, h, min in-window tract length), all in voxels.
    The study's window (W = 3 voxels of 2 mm: radius 1.5 voxels = 3 mm, min length max(1, h) = 1 voxel) is
    window_mm = 6 on 2 mm voxels; other voxel sizes keep the same size in mm (radius window_mm / 2)."""
    r = 0.5 * float(window_mm) / float(voxel_mm)
    h = r - 0.5
    return r, h, max(1.0, h)


def make_model(key, window_mm=None, voxel_mm=None):
    """A model instance; for TB, window_mm (with voxel_mm) sets its window in mm (None: the study's 3 voxels)."""
    from cond_models.iso_seg import IsoSegModel
    from cond_models.directmapping import DirectMappingModel
    from cond_models.volumenormalized import VolumeNormalizedModel
    from cond_models.tractbased import TractBasedModel
    m = {"iso": IsoSegModel, "dm": DirectMappingModel, "vn": VolumeNormalizedModel,
         "tb": TractBasedModel}[key]()
    if key == "tb" and window_mm is not None:
        m.radius, m.h, m.win_tract_len_minlim = tb_window(window_mm, voxel_mm or 2.0)
    return m


def estimate(models, labels, dti=None, tracts=None, freq="1hz", cond_csv=None, log=None, window_mm=None,
             voxel_mm=None):
    """Conductivity tensors {key: [X Y Z 6] S/m (xx xy xz yy yz zz along the voxel axes)}.
    models: any of "iso", "dm", "vn", "tb". Iso needs labels only; DM / VN need dti; TB needs dti and tracts.
    window_mm, voxel_mm: TB's window in mm on voxels of voxel_mm (default: the study's 3 voxels)."""
    if cond_csv is not None:
        use_conductivities(freq, cond_csv)
    else:
        gnr.use_conductivities(freq)                      # keep the table (and label roles) in use
    out = {}
    for key in models:
        if key not in MODELS:
            raise ValueError(f"unknown model {key!r}: one of {list(MODELS)}")
        if key != "iso" and dti is None:
            raise ValueError(f"{key.upper()} needs the diffusion tensors (DWI input)")
        if key == "tb" and tracts is None:
            raise ValueError("TB needs the tracts")
        t0 = time.perf_counter()
        if dti is None:                                   # Iso from labels only
            evals = np.zeros(labels.shape + (3,))
            evecs = np.broadcast_to(np.eye(3), labels.shape + (3, 3)).copy()
        else:
            evals, evecs = dti["evals"], dti["evecs"]
        out[key] = make_model(key, window_mm, voxel_mm)(evals, evecs, segs=labels, streamlines=tracts)
        _say(log, f"{MODEL_NAMES[key]}: done ({time.perf_counter() - t0:.1f} s)")
    return out


def measures(t6, labels, dti=None, freq=None):
    """Means over the WM-related voxels (WM, brainstem) with a valid diffusion tensor (all of them
    without DTI): sigma_1/sigma_3, the angle between the principal axes of C and D (deg; None
    without DTI) and sigma_eff/sigma_iso. These are the measures of Table 2a."""
    if freq:
        use_conductivities(freq)
    ok = np.isin(labels, gnr.ls_wm_seg)
    if dti is not None:
        d = dti["evals"]
        ok &= np.all(np.isfinite(d), axis=-1) & (d[..., 2] > 0) & (d[..., 0] > d[..., 2])
    _, ev, evec = eig_from_tensor6(t6[ok])
    ratio = ev[:, 0] / ev[:, 2]
    angle = None
    if dti is not None:
        cosang = np.abs(np.sum(evec[:, :, 0] * dti["evecs"][ok][:, :, 0], axis=-1))
        angle = float(np.degrees(np.arccos(np.clip(cosang, 0.0, 1.0))).mean())
    s_iso = np.array([gnr.dict_cond_in_use[int(t)] for t in labels[ok]])
    k = np.array([eff_cond_spherical_mean(a, 0.5 * (b + c)) for a, b, c in ev])
    return {"n_voxels": int(ok.sum()), "s1_s3": float(ratio.mean()), "angle_deg": angle,
            "seff_siso": float((k / s_iso).mean())}


# =============================================================================
# Outputs
# =============================================================================
def save_nifti(arr, affine, fpath, descrip=""):
    img = nib.Nifti1Image(np.asarray(arr, dtype=np.float32), affine)
    img.header["descrip"] = descrip.encode()[:79]
    img.set_sform(affine, code=1)
    img.set_qform(affine, code=1)
    nib.save(img, fpath)


def save_tensor6(t6, affine, fpath):
    save_nifti(t6, affine, fpath, "tensor6 xx xy xz yy yz zz voxel axes S/m")


def save_tracts(tracts, ref_fpath, fpath):
    """Tracts (voxel coordinates) as .trk, for viewers such as DSI Studio, TrackVis or 3D Slicer."""
    from dipy.io.stateful_tractogram import Origin, Space, StatefulTractogram
    from dipy.io.streamline import save_tractogram
    sft = StatefulTractogram(tracts, reference=ref_fpath, space=Space.VOX, origin=Origin.NIFTI)
    save_tractogram(sft, fpath, bbox_valid_check=False)


def compare(t6, ref_fpath, tol=1e-3):
    """(max |difference| in S/m, voxels differing by more than tol) against a reference tensor file."""
    d = np.abs(nib.load(ref_fpath).get_fdata() - t6).max(axis=-1)
    return float(d.max()), int((d > tol).sum())
