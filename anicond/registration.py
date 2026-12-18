# -*- coding: utf-8 -*-
"""
Rigid registration of the tissue labels to the diffusion data, for inputs that are NOT in the same world space.

When is it needed?
  - labels segmented from a T1 / T2 of the same session whose header matches the DWI (the usual case, e.g. both
    converted from the same DICOM study): NOT needed; the labels are resampled to the DWI grid by their headers.
  - labels from another session, from a head-motion / eddy-corrected DWI that was moved, from a tool that rewrote
    the header, or when check_registration() warns (median FA in WM < 0.25): needed.

Two ways (dipy.align, mutual information; center of mass -> translation -> rigid):
  structural=None  the labels are turned into an FA-like image (WM-related tissues bright, other anisotropic
                   tissues mid, the rest of the brain dark; smoothed) and registered to the FA. This is how the
                   study refined its own DWI <- T2 registration.
  structural=img   the image the labels were segmented from (T1 / T2, on the labels' grid or in their world) is
                   registered to the mean b0. Better when the labels are coarse or the FA is noisy.

The result is a 4x4 matrix M: a point of the DWI world -> the same anatomical point in the labels' world
(dipy's convention: static = DWI, moving = labels). Use it with spaces.labels_on_grid(labels, dwi, transform=M);
tracts drawn in the labels' world go to the DWI world with spaces.apply_transform(tracts, inv(M)).
"""
import time

import numpy as np
import nibabel as nib
from scipy import ndimage

from . import pipeline as pl
from . import spaces as sp

PIPELINE = ("center_of_mass", "translation", "rigid")
LEVEL_ITERS = (200, 100, 50)
SIGMAS = (3.0, 1.0, 0.0)
FACTORS = (4, 2, 1)
FA_LIKE = {"wm_related": 0.45, "anisotropic": 0.25, "intracranial": 0.10}


def fa_like_image(labels):
    """An FA-like image of the labels (WM-related 0.45, other anisotropic 0.25, other intracranial 0.10),
    smoothed by 1 voxel, on the labels' grid."""
    img = sp.as_image(labels)
    lab = np.asarray(img.dataobj).astype(np.int32)
    v = np.zeros(lab.shape, np.float32)
    v[np.isin(lab, pl.INTRACRANIAL_LABELS)] = FA_LIKE["intracranial"]
    v[np.isin(lab, pl.gnr.ls_aniso_seg)] = FA_LIKE["anisotropic"]
    v[np.isin(lab, pl.gnr.ls_wm_seg)] = FA_LIKE["wm_related"]
    return nib.Nifti1Image(ndimage.gaussian_filter(v, 1.0), img.affine)


def register_labels(labels, fa=None, structural=None, b0=None, log=None):
    """4x4 M, a DWI-world point -> the labels' world (see the module text).

    labels      the tissue labels (NIfTI)
    fa          the FA image on the DWI grid (used when structural is None)
    structural  the T1 / T2 the labels come from (optional); then b0 (mean b0 image on the DWI grid) is needed
    """
    from dipy.align import affine_registration
    say = log or print
    t0 = time.perf_counter()
    if structural is not None:
        if b0 is None:
            raise ValueError("register_labels with a structural image needs the b0 image (b0=...)")
        moving, static, what = sp.as_image(structural), sp.as_image(b0), "structural image -> mean b0"
    else:
        if fa is None:
            raise ValueError("register_labels needs the FA image (fa=...) or a structural image and the b0")
        moving, static, what = fa_like_image(labels), sp.as_image(fa), "FA-like image of the labels -> FA"
    mv = np.nan_to_num(np.asarray(moving.dataobj, np.float32))
    st = np.nan_to_num(np.asarray(static.dataobj, np.float32))
    mv = mv.reshape(mv.shape[:3]) if mv.ndim > 3 and mv.shape[3] == 1 else mv
    st = st.reshape(st.shape[:3]) if st.ndim > 3 and st.shape[3] == 1 else st
    _, M = affine_registration(mv, st, moving_affine=moving.affine, static_affine=static.affine,
                               pipeline=list(PIPELINE), metric="MI", level_iters=list(LEVEL_ITERS),
                               sigmas=list(SIGMAS), factors=list(FACTORS))
    M = np.asarray(M, float)
    ang = np.degrees(np.arccos(np.clip((np.trace(M[:3, :3]) - 1) / 2, -1, 1)))
    say(f"registration ({what}): rotation {ang:.1f} deg, translation {np.round(M[:3, 3], 1)} mm "
        f"({time.perf_counter() - t0:.0f} s)")
    return M


def mean_b0(dwi):
    """The mean b0 image of a pipeline.DWI."""
    b0 = dwi.data[..., dwi.bvals < pl.B0_MAX].mean(-1)
    return nib.Nifti1Image(b0.astype(np.float32), dwi.affine)


def save_transform(M, path, note=""):
    np.savetxt(path, M, fmt="%.8f", header="4x4: a point of the DWI (model-grid) world -> the labels' world, "
                                           "RAS mm (dipy: static = DWI, moving = labels). " + note)


def load_transform(path):
    return np.loadtxt(path).reshape(4, 4)
