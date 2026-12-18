# -*- coding: utf-8 -*-
"""
Tensor-image utilities: move a tensor image to another grid, and read the diffusion tensors of FSL's dtifit.

Tensor images are [X Y Z 6] NIfTI, components xx xy xz yy yz zz along the image's VOXEL axes (the package's and
DIPY's convention). Conductivity tensors are in S/m, diffusion tensors in mm^2/s.

  resample_tensors(tensors, target, method="log-euclidean")   another grid (e.g. a finer head-model grid, or
                                                               an isotropic grid); the tensors are rotated to the
                                                               target's voxel axes
  read_fsl_dtifit(prefix)                                      dtifit's <prefix>_tensor or _L1-3/_V1-3 ->
                                                               a 6-component image in the package's convention
"""
import os
import warnings

import numpy as np
import nibabel as nib
from scipy import ndimage

from . import spaces as sp

ORDER6 = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


def to3x3(t6):
    t6 = np.asarray(t6)
    C = np.empty(t6.shape[:-1] + (3, 3), t6.dtype)
    for k, (i, j) in enumerate(ORDER6):
        C[..., i, j] = C[..., j, i] = t6[..., k]
    return C


def to6(C):
    return np.stack([C[..., i, j] for i, j in ORDER6], axis=-1)


def _fn(C, f, valid):
    """f applied to the eigenvalues of the symmetric tensors C (where valid)."""
    out = np.zeros_like(C)
    if valid.any():
        w, V = np.linalg.eigh(C[valid])
        out[valid] = np.einsum("nik,nk,njk->nij", V, f(w), V)
    return out


def resample_tensors(tensors, target, method="log-euclidean", labels=None, slab=8, out=None, log=None):
    """A tensor image on another grid.

    tensors  [X Y Z 6] image (path or nibabel), components along its voxel axes
    target   the target grid: an image (path or nibabel, its shape and affine), or a voxel size in mm (float):
             the same field of view with isotropic voxels of that size
    method   'log-euclidean' (default): linear interpolation of the matrix logarithms of the positive-definite
                                         tensors (keeps them positive definite, no swelling); voxels next to
                                         non-tensor voxels use only their valid neighbours
             'linear'                    linear interpolation of the components
             'nearest'                   the tensor of the nearest source voxel (no mixing at tissue borders)
    labels   optional label image on the TARGET grid: target voxels with label 0 get zero tensors
    Returns the image (components along the target's voxel axes); saved to `out` if given.

    Interpolation mixes neighbouring tissues at their borders. For a head model on a finer grid whose labels
    differ from the DWI's, 'nearest' (or a tissue-aware filling, as the study's solver export did) avoids
    giving a tissue its neighbour's tensor.
    """
    say = log or print
    src = sp.as_image(tensors)
    t6 = np.asarray(src.dataobj, np.float64)
    if t6.ndim != 4 or t6.shape[-1] != 6:
        raise ValueError(f"a [X Y Z 6] tensor image is needed, got {t6.shape}")
    if isinstance(target, (int, float)):
        vs = sp.voxel_size(src)
        shape = tuple(int(np.ceil(n * v / float(target))) for n, v in zip(src.shape[:3], vs))
        R = sp.world_rotation(src.affine)
        aff = np.eye(4)
        aff[:3, :3] = R * float(target)
        aff[:3, 3] = nib.affines.apply_affine(src.affine, -0.5 * np.ones(3)) - aff[:3, :3] @ (-0.5 * np.ones(3))
        tshape, taff = shape, aff
    else:
        timg = sp.as_image(target)
        tshape, taff = tuple(timg.shape[:3]), timg.affine
    if method not in ("log-euclidean", "linear", "nearest"):
        raise ValueError(f"method {method!r}: 'log-euclidean', 'linear' or 'nearest'")
    # source tensors along the world axes (then interpolation does not depend on either grid's axes)
    Cw = to3x3(sp.tensors_to_world(t6, src.affine))
    valid = np.linalg.eigvalsh(Cw)[..., 0] > 0
    if method == "log-euclidean":
        field = _fn(Cw, lambda w: np.log(np.clip(w, 1e-30, None)), valid)
    else:
        field = Cw * valid[..., None, None]
    f6 = to6(field)
    Rt = sp.world_rotation(taff)
    tgt2src = np.linalg.inv(src.affine) @ taff
    lab = None if labels is None else np.asarray(sp.as_image(labels).dataobj)
    if lab is not None and lab.shape[:3] != tshape:
        raise ValueError("labels must be on the target grid")
    order = 0 if method == "nearest" else 1
    res = np.zeros(tshape + (6,), np.float32)
    ii, jj = np.meshgrid(np.arange(tshape[0]), np.arange(tshape[1]), indexing="ij")
    for k0 in range(0, tshape[2], slab):
        k1 = min(k0 + slab, tshape[2])
        kk = np.arange(k0, k1)
        P = np.stack(np.broadcast_arrays(ii[..., None], jj[..., None], kk[None, None, :]), 0).reshape(3, -1)
        Q = tgt2src[:3, :3] @ P + tgt2src[:3, 3:4]                       # source voxel coordinates
        w = ndimage.map_coordinates(valid.astype(np.float64), Q, order=order, mode="constant", cval=0.0)
        comp = np.stack([ndimage.map_coordinates(f6[..., c], Q, order=order, mode="constant", cval=0.0)
                         for c in range(6)], -1)
        ok = w > (0.5 if order == 0 else 1e-6)
        comp[ok] /= w[ok, None]
        C = to3x3(comp)
        if method == "log-euclidean":
            C = _fn(C, np.exp, ok)
        C[~ok] = 0.0
        C = np.einsum("ji,njk,kl->nil", Rt, C, Rt)                        # world -> target voxel axes
        res[:, :, k0:k1] = to6(C).reshape(tshape[0], tshape[1], k1 - k0, 6)
    if lab is not None:
        res[lab == 0] = 0.0
    img = nib.Nifti1Image(res, taff)
    img.header["descrip"] = (src.header.get("descrip", b"").tobytes().decode(errors="ignore").strip("\x00")
                             or "tensor6 voxel axes").encode()[:79]
    img.set_sform(taff, code=1)
    img.set_qform(taff, code=1)
    say(f"tensors: {src.shape[:3]} at {np.round(sp.voxel_size(src), 2)} mm -> {tshape} at "
        f"{np.round(sp.voxel_size(img), 2)} mm ({method})")
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        nib.save(img, out)
        say(f"  saved {out}")
    return img


# =============================================================================
# FSL dtifit
# =============================================================================
def _fsl_flip(affine):
    """FSL's voxel frame is the image's voxel axes with x flipped when the affine's determinant is positive
    (FSL's bvecs, dtifit's V1-V3 and _tensor use it; SimNIBS reads FSL tensors the same way)."""
    return np.linalg.det(np.asarray(affine, float)[:3, :3]) > 0


def _find(prefix, tag):
    for ext in (".nii.gz", ".nii"):
        p = f"{prefix}_{tag}{ext}"
        if os.path.isfile(p):
            return p
    return None


def read_fsl_dtifit(prefix, out=None, log=None):
    """The diffusion tensors of FSL's dtifit as a [X Y Z 6] image (mm^2/s, xx xy xz yy yz zz along the image's
    voxel axes), usable as dti= in tensors_from_tracts / tensors_from_dti.

    prefix  dtifit's output basename (dtifit -o <prefix>): reads <prefix>_tensor.nii.gz (dtifit --save_tensor)
            or else <prefix>_L1/L2/L3 and _V1/V2/V3. FSL's voxel frame has x flipped for images with a positive
            determinant (neurological storage); the components are turned back to the image's voxel axes.
    Note    the FSL file's bvecs must have been FSL-style (as written by dcm2niix) for its V1 to be right; check
            the result in a viewer (e.g. the principal directions of the corpus callosum run left-right).
    """
    say = log or print
    p = _find(prefix, "tensor")
    if p:
        img = nib.load(p)
        t6 = np.asarray(img.dataobj, np.float64)
        if t6.ndim != 4 or t6.shape[-1] != 6:
            raise ValueError(f"{p}: 6 volumes expected (Dxx Dxy Dxz Dyy Dyz Dzz), got {t6.shape}")
        src = "_tensor"
    else:
        parts = {t: _find(prefix, t) for t in ("L1", "L2", "L3", "V1", "V2", "V3")}
        miss = [t for t, q in parts.items() if q is None]
        if miss:
            raise FileNotFoundError(f"dtifit outputs not found for prefix {prefix!r}: no _tensor and no {miss}")
        img = nib.load(parts["L1"])
        L = np.stack([np.asarray(nib.load(parts[f"L{i}"]).dataobj, np.float64) for i in (1, 2, 3)], -1)
        V = np.stack([np.asarray(nib.load(parts[f"V{i}"]).dataobj, np.float64) for i in (1, 2, 3)], -1)
        L = np.clip(L, 0.0, None)                                            # dtifit may give small negatives
        t6 = to6(np.einsum("...ik,...k,...jk->...ij", V, L, V))
        src = "_L1-3, _V1-3"
    flip = _fsl_flip(img.affine)
    if flip:
        t6[..., 1] *= -1.0                                                   # xy
        t6[..., 2] *= -1.0                                                   # xz
    med = np.median(np.trace(to3x3(t6[np.any(t6 != 0, -1)]), axis1=-2, axis2=-1)) / 3 if np.any(t6) else 0.0
    if med > 0.1 or (0 < med < 1e-5):
        warnings.warn(f"median mean diffusivity {med:.3g}: the tensors may not be in mm^2/s (expected ~7e-4)")
    res = nib.Nifti1Image(t6.astype(np.float32), img.affine)
    res.header["descrip"] = b"D tensor6 mm2/s voxel axes (from FSL dtifit)"
    res.set_sform(img.affine, code=1)
    res.set_qform(img.affine, code=1)
    say(f"FSL dtifit ({src}) read{' (x flipped back: positive determinant)' if flip else ''}")
    if out:
        nib.save(res, out)
        say(f"  saved {out}")
    return res


def write_fsl_dtifit(t6_img, prefix):
    """The inverse of read_fsl_dtifit (writes <prefix>_tensor.nii.gz in FSL's frame); used by the tests."""
    img = sp.as_image(t6_img)
    t6 = np.asarray(img.dataobj, np.float64).copy()
    if _fsl_flip(img.affine):
        t6[..., 1] *= -1.0
        t6[..., 2] *= -1.0
    nib.save(nib.Nifti1Image(t6.astype(np.float32), img.affine), f"{prefix}_tensor.nii.gz")
