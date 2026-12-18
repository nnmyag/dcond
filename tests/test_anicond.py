# -*- coding: utf-8 -*-
"""
Tests of the calculations (pytest, or plain python):

  python tests/test_anicond.py            fast checks on a synthetic phantom (about 10 s)
  python tests/test_anicond.py --sample   + the sample subject against the study's tensors, and the registration
                                          of its labels given a wrong header (about 5 min)

Phantom: a WM block (label 13) in GM (label 8) on a 2 mm grid, straight parallel tracts along a known oblique
direction u, and DTI tensors whose principal axis is u. The checks are the models' defining properties
(Section 2 of the manuscript):
  Iso     sigma = sigma_iso of the label (scalar map and tensor)
  DM, VN  principal axis = DTI's; VN keeps the tensor volume (sigma_1 sigma_2 sigma_3 = sigma_iso^3)
  TB      principal axis = the tracts' direction; parallel tracts (coherence 1) -> sigma_1 / sigma_3 = r_max = 6;
          spherical mean of the effective conductivity = sigma_iso (K normalization); too few tracts -> VN
  all     symmetric, positive definite
and the handling of grids and spaces (labels on another grid, VTK RAS / LPS, world-axis components).
"""
import os
import sys
import tempfile

import numpy as np
import nibabel as nib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import anicond                                                   # noqa: E402
from anicond import api, compare, spaces                         # noqa: E402
from anicond import pipeline as pl                               # noqa: E402

QUIET = lambda m: None                                           # noqa: E731
U = np.array([2.0, 1.0, 0.5]) / np.linalg.norm([2.0, 1.0, 0.5])   # tract and DTI direction (voxel axes)
SHAPE = (24, 24, 24)
AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])
AFFINE[:3, 3] = -24.0


def phantom():
    lab = np.full(SHAPE, 8, np.int32)
    lab[6:18, 6:18, 6:18] = 13
    e1 = U
    e2 = np.cross(e1, [0, 0, 1.0]); e2 /= np.linalg.norm(e2)
    e3 = np.cross(e1, e2)
    V = np.stack([e1, e2, e3], axis=1)                            # columns = eigenvectors
    evals = np.broadcast_to([1.1e-3, 0.6e-3, 0.5e-3], SHAPE + (3,)).copy()
    evecs = np.broadcast_to(V, SHAPE + (3, 3)).copy()
    fa = np.full(SHAPE, 0.7)
    # straight tracts along U, 0.25 voxel apart across, points every 0.4375 voxel
    g = np.arange(-20, 20.01, 0.25)
    A, B = np.meshgrid(g, g)
    c = np.array(SHAPE) / 2 - 0.5
    s = np.arange(-25, 25.01, 0.4375)
    tracts = []
    for a, b in zip(A.ravel(), B.ravel()):
        p0 = c + a * e2 + b * e3
        pts = p0 + s[:, None] * e1
        pts = pts[np.all((pts >= 0) & (pts <= np.array(SHAPE) - 1), axis=1)]
        if len(pts) > 20:
            tracts.append(pts)
    return lab, {"evals": evals, "evecs": evecs, "fa": fa}, tracts


def eig(t6):
    from cond_models.base import eig_from_tensor6
    return eig_from_tensor6(t6)


def test_iso_map():
    lab, _, _ = phantom()
    img = nib.Nifti1Image(lab, AFFINE)
    m = np.asarray(api.iso_conductivity_map(img, freq="1hz", log=QUIET).dataobj)
    assert np.allclose(m[lab == 13], 0.14) and np.allclose(m[lab == 8], 0.2)
    m10 = np.asarray(api.iso_conductivity_map(img, freq="10khz", log=QUIET).dataobj)
    assert np.allclose(m10[lab == 13], 0.06948)
    lab2 = lab.copy(); lab2[0, 0, 0] = 99
    try:
        api.iso_conductivity_map(nib.Nifti1Image(lab2, AFFINE), log=QUIET)
        raise AssertionError("an unknown label id must be an error")
    except ValueError:
        pass
    m = np.asarray(api.iso_conductivity_map(nib.Nifti1Image(lab2, AFFINE), unknown="zero", log=QUIET).dataobj)
    assert m[0, 0, 0] == 0


def test_models_on_phantom():
    from core.cond.lib_effcond import eff_cond_spherical_mean
    lab, dti, tracts = phantom()
    T = pl.estimate(["iso", "dm", "vn", "tb"], lab, dti, tracts, freq="1hz", log=QUIET)
    core = (slice(9, 15),) * 3                                     # inner WM, away from the block's edges
    for key, t6 in T.items():
        C, ev, V = eig(t6[core].reshape(-1, 6))
        assert np.allclose(C, np.swapaxes(C, -1, -2)) and (ev > 0).all(), key
        if key == "iso":
            assert np.allclose(ev, 0.14)
            continue
        cos = np.abs(V[:, :, 0] @ U)
        assert cos.min() > 0.999, (key, cos.min())                # principal axis = U
    _, ev, _ = eig(T["vn"][core].reshape(-1, 6))
    assert np.allclose(np.prod(ev, axis=1), 0.14 ** 3, rtol=1e-5)  # VN: tensor volume kept (within its bounds)
    _, ev, _ = eig(T["tb"][core].reshape(-1, 6))
    assert np.allclose(ev[:, 0] / ev[:, 2], 6.0, rtol=1e-4)        # TB: coherence 1 -> r_max
    K = eff_cond_spherical_mean(ev[:, 0], 0.5 * (ev[:, 1] + ev[:, 2]))
    assert np.allclose(K, 0.14, rtol=1e-5)                         # TB: sigma_eff averages to sigma_iso
    # too few tracts -> VN fallback (with TB's bounds)
    T2 = pl.estimate(["tb"], lab, dti, tracts[::40], freq="1hz", log=QUIET)["tb"]
    fb = compare.tb_fallback_mask(T2, lab, dti)
    assert fb[lab == 13].mean() > 0.9
    rows = compare.model_measures(T, lab, dti)
    tb = [r for r in rows if r["model"] == "TB"][0]
    assert tb["tb_fallback"] < 0.5 and abs(tb["seff_siso"] - 1) < 1e-3


def test_labels_on_other_grid():
    lab, _, _ = phantom()
    coarse = nib.Nifti1Image(lab, AFFINE)
    A1 = AFFINE @ np.diag([0.5, 0.5, 0.5, 1.0])                    # 1 mm grid; every 2 mm centre is a 1 mm centre
    fine = nib.Nifti1Image(np.repeat(np.repeat(np.repeat(lab, 2, 0), 2, 1), 2, 2)[:47, :47, :47], A1)
    # (voxel 2i of the fine grid is the centre of coarse voxel i; nearest neighbour gives the same labels back)
    back = np.asarray(spaces.labels_on_grid(fine, coarse, log=QUIET).dataobj)
    assert (back == lab).all()
    far = nib.Nifti1Image(lab, AFFINE @ np.array([[1, 0, 0, 500], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]]))
    try:
        spaces.labels_on_grid(far, coarse, log=QUIET)
        raise AssertionError("non-overlapping grids must be an error")
    except ValueError:
        pass


def test_tract_files_and_spaces():
    lab, dti, tracts = phantom()
    ras = [spaces.tracts_to_voxels([t], np.linalg.inv(AFFINE))[0] for t in tracts]     # voxel -> world
    with tempfile.TemporaryDirectory() as d:
        spaces.save_vtk_tracts(ras, os.path.join(d, "ras.vtk"))
        spaces.save_vtk_tracts([t * [-1, -1, 1] for t in ras], os.path.join(d, "lps.vtk"))
        spaces.save_vtk_tracts(tracts, os.path.join(d, "vox.vtk"))
        a = spaces.load_tracts(os.path.join(d, "ras.vtk"))
        b = spaces.load_tracts(os.path.join(d, "lps.vtk"), space="lps")
        c = spaces.load_tracts(os.path.join(d, "vox.vtk"), reference=nib.Nifti1Image(lab, AFFINE), space="voxel")
    for x in (a, b, c):
        assert len(x) == len(ras) and all(np.allclose(p, q, atol=1e-3) for p, q in zip(x, ras))
    # sparse points are resampled to the study's step
    r = spaces.resample_tracts([np.array([[0, 0, 0], [10.0, 0, 0]])], 0.4375)[0]
    assert np.diff(r[:, 0]).max() <= 0.4375 + 1e-9 and np.allclose(r[[0, -1]], [[0, 0, 0], [10, 0, 0]])


def test_tensors_to_world():
    th = np.radians(30)
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    A = np.eye(4); A[:3, :3] = 2.0 * R @ np.diag([-1, 1, 1])     # oblique and flipped
    from cond_models.base import to_tensor6
    v = np.array([1.0, 0, 0])                                     # along voxel axis i
    t6 = to_tensor6(0.1 * np.eye(3) + 0.5 * np.outer(v, v))[None]
    _, ev, V = eig(spaces.tensors_to_world(t6, A))
    w = (R @ np.diag([-1, 1, 1])) @ v                             # voxel axis i in world
    assert abs(abs(V[0, :, 0] @ w) - 1) < 1e-6 and np.isclose(ev[0, 0], 0.6)


def test_tables_and_roles():
    """The SimNIBS preset: charm ids, its label roles (WM = 1 anisotropic), and back to the study's table."""
    lab = np.zeros(SHAPE, np.int32)
    lab[2:22, 2:22, 2:22] = 3; lab[4:20, 4:20, 4:20] = 2; lab[6:18, 6:18, 6:18] = 1           # CSF, GM, WM
    img = nib.Nifti1Image(lab, AFFINE)
    m = np.asarray(api.iso_conductivity_map(img, cond_table="simnibs", freq="simnibs", log=QUIET).dataobj)
    assert np.isclose(m[lab == 1], 0.126).all() and np.isclose(m[lab == 3], 1.654).all()
    m = np.asarray(api.iso_conductivity_map(img, cond_table="simnibs", freq="1hz", log=QUIET).dataobj)
    assert np.isclose(m[lab == 1], 0.14).all() and np.isclose(m[lab == 2], 0.2).all()       # Table A1 values
    assert pl.gnr.ls_wm_seg == [1] and pl.gnr.ls_aniso_seg == [1] and pl.INTRACRANIAL_LABELS == [1, 2, 3, 9]
    _, dti, tracts = phantom()
    t = pl.estimate(["tb"], lab, dti, tracts, log=QUIET)["tb"]
    C, ev, _ = eig(t[(slice(9, 15),) * 3].reshape(-1, 6))
    assert np.allclose(ev[:, 0] / ev[:, 2], 6.0, rtol=1e-4)                                   # TB in charm's WM
    pl.use_conductivities("1hz")                                                               # the study's again
    assert pl.gnr.ls_wm_seg == [13, 14] and pl.gnr.ls_aniso_seg == [13, 14, 4]


def test_window_mm():
    """window_mm = 6 on 2 mm voxels is the study's window (3 voxels); other voxel sizes keep it in mm."""
    assert pl.tb_window(6.0, 2.0) == (1.5, 1.0, 1.0)
    r, h, ml = pl.tb_window(6.0, 1.5)
    assert np.isclose(r * 1.5, 3.0) and np.isclose(ml, 1.5)
    lab, dti, tracts = phantom()
    a = pl.estimate(["tb"], lab, dti, tracts, log=QUIET)["tb"]
    b = pl.estimate(["tb"], lab, dti, tracts, log=QUIET, window_mm=6.0, voxel_mm=2.0)["tb"]
    assert np.array_equal(a, b)


def test_resample_tensors():
    from anicond import tensors as tn
    from cond_models.base import to_tensor6
    lab, _, _ = phantom()
    Cw = 0.1 * np.eye(3) + 0.5 * np.outer(U, U)                     # one tensor, world axes (AFFINE is axis-aligned)
    t6 = np.zeros(SHAPE + (6,)); t6[lab == 13] = to_tensor6(Cw)
    src = nib.Nifti1Image(t6.astype(np.float32), AFFINE)
    for method in ("log-euclidean", "linear", "nearest"):
        same = np.asarray(tn.resample_tensors(src, src, method=method, log=QUIET).dataobj)
        assert np.allclose(same, t6, atol=1e-6), method                                    # identity
    th = np.radians(25)
    R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    A = np.eye(4); A[:3, :3] = 1.5 * R; A[:3, 3] = -20.0                                   # oblique 1.5 mm grid
    tgt = nib.Nifti1Image(np.zeros((28, 28, 28), np.int8), A)
    out = tn.resample_tensors(src, tgt, method="log-euclidean", log=QUIET)
    o6 = np.asarray(out.dataobj, np.float64)
    w = spaces.tensors_to_world(o6, A)
    inner = np.zeros(o6.shape[:3], bool)                           # target voxels well inside the WM block
    ijk = np.stack(np.meshgrid(*[np.arange(28)] * 3, indexing="ij"), -1).reshape(-1, 3)
    vox_src = nib.affines.apply_affine(np.linalg.inv(AFFINE) @ A, ijk).reshape(28, 28, 28, 3)
    inner = np.all((vox_src > 7) & (vox_src < 16), -1)
    assert inner.sum() > 100 and np.allclose(w[inner], to_tensor6(Cw), atol=1e-5)          # same world tensor
    iso = tn.resample_tensors(src, 1.0, method="nearest", log=QUIET)
    assert iso.shape[:3] == (48, 48, 48) and np.allclose(spaces.voxel_size(iso), 1.0)


def test_fsl_dtifit():
    """Both dtifit output forms (_tensor; _L1-3 / _V1-3), for positive and negative determinants."""
    from anicond import tensors as tn
    _, dti, _ = phantom()
    t6 = api.dti_to_tensor6(dti)
    with tempfile.TemporaryDirectory() as d:
        for k, A in enumerate((AFFINE, AFFINE @ np.diag([-1.0, 1, 1, 1]))):
            img = nib.Nifti1Image(t6.astype(np.float32), A)
            tn.write_fsl_dtifit(img, os.path.join(d, f"a{k}"))
            back = np.asarray(tn.read_fsl_dtifit(os.path.join(d, f"a{k}"), log=QUIET).dataobj)
            assert np.allclose(back, t6, atol=1e-9)
            flip = np.diag([-1.0, 1, 1]) if np.linalg.det(A[:3, :3]) > 0 else np.eye(3)
            for i in range(3):                                                  # FSL's L1-3, V1-3 files
                nib.save(nib.Nifti1Image(dti["evals"][..., i].astype(np.float32), A),
                         os.path.join(d, f"b{k}_L{i + 1}.nii.gz"))
                nib.save(nib.Nifti1Image((dti["evecs"][..., i] @ flip).astype(np.float32), A),
                         os.path.join(d, f"b{k}_V{i + 1}.nii.gz"))
            back = np.asarray(tn.read_fsl_dtifit(os.path.join(d, f"b{k}"), log=QUIET).dataobj)
            assert np.allclose(back, t6, atol=1e-9)


def test_registration_sample():
    """The sample's labels given a wrong header (rotated 6 deg, shifted 6 mm): registration undoes it to ~1 voxel."""
    from anicond import registration as rg
    s = anicond.sample_inputs()
    limg = nib.load(s["labels"])
    th = np.radians(6.0)
    T = np.eye(4)
    T[:3, :3] = [[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]]
    T[:3, 3] = [5.0, -3.0, 2.0]
    moved = nib.Nifti1Image(np.asarray(limg.dataobj), T @ limg.affine)          # the labels' world = T (DWI world)
    d = pl.load_dwi(s["dwi"], s["bval"], s["bvec"])
    dti = pl.fit_dti(d, log=QUIET)
    fa = nib.Nifti1Image(dti["fa"].astype(np.float32), d.affine)
    M = rg.register_labels(moved, fa=fa, log=QUIET)
    pts = nib.affines.apply_affine(d.affine, np.argwhere(np.asarray(limg.dataobj) == 13)[::50])
    err = np.linalg.norm(nib.affines.apply_affine(M, pts) - nib.affines.apply_affine(T, pts), axis=1)
    err0 = np.linalg.norm(pts - nib.affines.apply_affine(T, pts), axis=1)
    print(f"    registration: WM points off by {err0.mean():.1f} mm before, {err.mean():.2f} mm after (2 mm voxels)")
    # precision ~1-2 mm: even unmoved labels settle ~1 mm from the study's T2-based alignment
    assert err.mean() < 2.5 and err.mean() < 0.4 * err0.mean()
    back = np.asarray(spaces.labels_on_grid(moved, fa, transform=M, log=QUIET).dataobj)
    ref = np.asarray(limg.dataobj)
    dice = 2 * ((back == 13) & (ref == 13)).sum() / ((back == 13).sum() + (ref == 13).sum())
    print(f"    WM Dice after registration {dice:.3f}")
    assert dice > 0.8


def test_sample_subject():
    """The whole pipeline on IXI258 against the study's tensors, then TB again from the saved tracts."""
    s = anicond.sample_inputs()
    with tempfile.TemporaryDirectory() as d:
        r = api.tensors_from_dwi(s["dwi"], s["bval"], s["bvec"], s["labels"], out_dir=d, subject="IXI258", log=QUIET)
        for key, img in r["tensors"].items():
            ref = nib.load(os.path.join(s["reference_dir"], f"IXI258_{pl.MODELS[key]}___dwi.nii.gz")).get_fdata()
            diff = np.abs(np.asarray(img.dataobj) - ref).max()
            print(f"    {key}: max |diff| vs the study {diff:.1e} S/m")
            assert diff < 1e-3, key
        r2 = api.tensors_from_tracts(os.path.join(d, "IXI258_tracts.trk"), s["labels"],
                                     dti=os.path.join(d, "IXI258_dti_tensor.nii.gz"), log=QUIET)
        diff = np.abs(np.asarray(r2["tensors"]["tb"].dataobj) - np.asarray(r["tensors"]["tb"].dataobj)).max(-1)
        print(f"    TB from the saved tracts: max |diff| {diff.max():.1e} S/m, {(diff > 1e-3).sum()} voxels > 1e-3 "
              "(float32 files)")
        assert (diff > 1e-3).mean() < 1e-4


if __name__ == "__main__":
    tests = [test_iso_map, test_models_on_phantom, test_labels_on_other_grid, test_tract_files_and_spaces,
             test_tensors_to_world, test_tables_and_roles, test_window_mm, test_resample_tensors, test_fsl_dtifit] + \
        ([test_registration_sample, test_sample_subject] if "--sample" in sys.argv else [])
    bad = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:                                       # noqa: BLE001
            bad += 1
            print(f"FAIL {t.__name__}: {type(e).__name__} {e}")
    print(f"{len(tests) - bad}/{len(tests)} passed")
    sys.exit(1 if bad else 0)
