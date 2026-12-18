# -*- coding: utf-8 -*-
"""
Grids, spaces and tract files.

Every model works on ONE voxel grid (the "model grid"): the labels and the diffusion tensors are put on it,
and the tracts are converted to its voxel coordinates. The study's model grid was the DWI grid (2 mm).

  as_image(x)                     a path or a nibabel image -> nibabel image
  same_grid(a, b)                 the same shape and affine
  labels_on_grid(labels, grid)    nearest-neighbour resampling of a label image onto another grid (same world space)
  load_tracts(path, reference, space)   tract file -> list of [P 3] arrays in world RAS mm
  tracts_to_voxels(tracts, affine)      world RAS mm -> voxel coordinates of a grid
  resample_tracts(tracts, step)         points every `step` (same units as the tracts)
  tensors_to_world(t6, affine)          components along the voxel axes -> along the world (x, y, z) axes
  save_vtk_tracts(tracts, path)         legacy VTK POLYDATA (binary), world RAS mm

World space: the scanner (RAS, mm) space of the NIfTI affines. Two images can be combined only when they are
in the same world space (registered); this module resamples between grids but never registers images.
"""
import os
import warnings

import numpy as np
import nibabel as nib

TRACT_EXTS = (".trk", ".tck", ".trx", ".vtk")


def as_image(x):
    return x if isinstance(x, nib.spatialimages.SpatialImage) else nib.load(os.fspath(x))


def same_grid(a, b, atol=1e-3):
    a, b = as_image(a), as_image(b)
    return a.shape[:3] == b.shape[:3] and np.allclose(a.affine, b.affine, atol=atol)


def voxel_size(img):
    return np.sqrt((as_image(img).affine[:3, :3] ** 2).sum(axis=0))


def _world_box(img):
    shp = np.array(img.shape[:3])
    corners = np.array([[i, j, k] for i in (0, shp[0] - 1) for j in (0, shp[1] - 1) for k in (0, shp[2] - 1)], float)
    w = nib.affines.apply_affine(img.affine, corners)
    return w.min(0), w.max(0)


def labels_on_grid(labels, grid, transform=None, log=None):
    """The label image on `grid` (nearest neighbour). Both must be in the same world space, or `transform` (4x4,
    a point of the grid's world -> the labels' world, as registration.register_labels() returns) relates them;
    a grid that does not overlap the labels at all is an error (unregistered images)."""
    from nibabel.processing import resample_from_to
    lab, ref = as_image(labels), as_image(grid)
    if transform is not None:
        lab = nib.Nifti1Image(np.asarray(lab.dataobj), np.linalg.inv(np.asarray(transform, float)) @ lab.affine)
    if same_grid(lab, ref):
        return nib.Nifti1Image(np.asarray(lab.dataobj).astype(np.int32), lab.affine)
    (a0, a1), (b0, b1) = _world_box(lab), _world_box(ref)
    inter = np.clip(np.minimum(a1, b1) - np.maximum(a0, b0), 0, None)
    frac = float(np.prod(inter) / max(np.prod(b1 - b0), 1e-9))
    if frac == 0:
        raise ValueError("the labels and the model grid do not overlap in world space: register them first")
    if frac < 0.5:
        warnings.warn(f"the labels cover only {100 * frac:.0f}% of the model grid's box: are they registered?")
    vl, vg = voxel_size(lab), voxel_size(ref)
    (log or print)(f"labels: {lab.shape[:3]} at {np.round(vl, 2)} mm -> model grid {ref.shape[:3]} at "
                   f"{np.round(vg, 2)} mm (nearest neighbour)")
    src = nib.Nifti1Image(np.asarray(lab.dataobj).astype(np.int32), lab.affine)
    out = resample_from_to(src, (ref.shape[:3], ref.affine), order=0, mode="constant", cval=0)
    return nib.Nifti1Image(np.rint(out.get_fdata()).astype(np.int32), ref.affine)


# =============================================================================
# Tensors
# =============================================================================
def world_rotation(affine):
    """The rotation (with any flip) of the voxel axes in world space: affine[:3, :3] with unit columns."""
    m = np.asarray(affine, float)[:3, :3]
    return m / np.linalg.norm(m, axis=0)


def tensors_to_world(t6, affine):
    """[..., 6] tensors along the voxel axes of `affine`'s grid -> along the world axes: R C R^T.
    Needed whenever the affine is not diagonal (oblique grids) or flips an axis, e.g. before giving the tensors
    to a solver that reads them in world coordinates. Check what your solver expects."""
    from cond_models.base import from_tensor6, to_tensor6
    R = world_rotation(affine)
    C = from_tensor6(np.asarray(t6, np.float64))
    return to_tensor6(np.einsum("ij,...jk,lk->...il", R, C, R)).astype(np.float32)


# =============================================================================
# Tracts
# =============================================================================
def _read_vtk_legacy(path):
    """Points and lines of a legacy VTK POLYDATA file (ASCII or BINARY; file versions 3-5)."""
    with open(path, "rb") as f:
        raw = f.read()
    head = raw[:1000].split(b"\n")
    binary = head[2].strip().upper() == b"BINARY"
    if b"POLYDATA" not in head[3].upper():
        raise ValueError(f"{path}: not a POLYDATA VTK file")
    pos = 0

    def line():
        nonlocal pos
        while True:
            e = raw.index(b"\n", pos)
            s, pos = raw[pos:e].strip(), e + 1
            if s:
                return s.decode("ascii", "replace")

    def numbers(n, dtype, size):
        nonlocal pos
        if binary:
            a = np.frombuffer(raw, dtype=np.dtype(dtype).newbyteorder(">"), count=n, offset=pos)
            pos += n * size
            if pos < len(raw) and raw[pos:pos + 1] == b"\n":
                pos += 1
            return a.astype(np.float64 if dtype.startswith("f") else np.int64)
        vals = []
        while len(vals) < n:
            vals += line().split()
        return np.array(vals[:n], dtype=np.float64 if dtype.startswith("f") else np.int64)

    dt = {"float": ("f4", 4), "double": ("f8", 8), "int": ("i4", 4), "vtktypeint64": ("i8", 8), "long": ("i8", 8),
          "vtktypeint32": ("i4", 4)}
    for _ in range(4):
        line()
    pts, lines = None, None
    while pos < len(raw):
        try:
            s = line().split()
        except ValueError:
            break
        key = s[0].upper()
        if key == "POINTS":
            n, typ = int(s[1]), s[2].lower()
            pts = numbers(3 * n, *dt[typ]).reshape(n, 3)
        elif key == "LINES":
            n, size = int(s[1]), int(s[2])
            nxt = raw[pos:pos + 40].split(b"\n")[0].strip().upper()
            if nxt.startswith(b"OFFSETS"):                         # VTK 5 layout
                t = line().split()[1].lower()
                off = numbers(n, *dt[t])
                t = line().split()[1].lower()
                con = numbers(size, *dt[t])
                lines = [con[off[i]:off[i + 1]] for i in range(n - 1)]
            else:                                                  # VTK <= 4: n, ids, n, ids, ...
                cells = numbers(size, "i4", 4)
                lines, k = [], 0
                while k < len(cells):
                    m = int(cells[k])
                    lines.append(cells[k + 1:k + 1 + m])
                    k += m + 1
            break
        elif key in ("POINT_DATA", "CELL_DATA"):
            break
    if pts is None or lines is None:
        raise ValueError(f"{path}: no POINTS / LINES found")
    return [pts[ids] for ids in lines if len(ids) > 1]


def save_vtk_tracts(tracts, path):
    """Tracts (world RAS mm) as a legacy binary VTK POLYDATA file (readable by ParaView, 3D Slicer (as RAS
    when told so), this package)."""
    tracts = [np.asarray(t, np.float32) for t in tracts if len(t) > 1]
    n = sum(len(t) for t in tracts)
    with open(path, "wb") as f:
        f.write(b"# vtk DataFile Version 3.0\nanicond tracts, world RAS mm\nBINARY\nDATASET POLYDATA\n")
        f.write(f"POINTS {n} float\n".encode())
        f.write(np.concatenate(tracts).astype(">f4").tobytes() + b"\n")
        f.write(f"LINES {len(tracts)} {n + len(tracts)}\n".encode())
        cells, k = [], 0
        for t in tracts:
            cells.append(np.concatenate([[len(t)], np.arange(k, k + len(t))]))
            k += len(t)
        f.write(np.concatenate(cells).astype(">i4").tobytes() + b"\n")


def load_tracts(path, reference=None, space="ras"):
    """Whole-brain tracts as a list of [P 3] arrays in world RAS mm.

    .trk / .tck / .trx: the file defines its space (read with DIPY; .tck / .trx need `reference`, an image in
    the same world space, e.g. the labels).
    .vtk (legacy POLYDATA, ASCII or binary): VTK has no space header, so `space` says what the points are:
        "ras"   world RAS mm (scanner space of the NIfTI images; e.g. DIPY, MRtrix, this package)
        "lps"   world LPS mm (x and y negated; e.g. ITK-based tools, some 3D Slicer exports)
        "voxel" voxel indices of `reference`
    """
    ext = os.path.splitext(os.fspath(path))[1].lower()
    if ext == ".vtk":
        lines = _read_vtk_legacy(path)
        space = space.lower()
        if space == "lps":
            lines = [p * np.array([-1.0, -1.0, 1.0]) for p in lines]
        elif space == "voxel":
            if reference is None:
                raise ValueError("space='voxel' needs the reference image")
            A = as_image(reference).affine
            lines = [nib.affines.apply_affine(A, p) for p in lines]
        elif space != "ras":
            raise ValueError("space: 'ras', 'lps' or 'voxel'")
        return lines
    if ext in (".trk", ".tck", ".trx"):
        from dipy.io.streamline import load_tractogram
        ref = "same" if ext == ".trk" else (os.fspath(reference) if isinstance(reference, (str, os.PathLike))
                                             else as_image(reference))
        if ref is None:
            raise ValueError(f"{ext} needs a reference image in the same world space")
        sft = load_tractogram(os.fspath(path), ref, bbox_valid_check=False)
        sft.to_rasmm()
        return [np.asarray(s, np.float64) for s in sft.streamlines]
    raise ValueError(f"{path}: tract files {TRACT_EXTS}")


def tracts_to_voxels(tracts, affine):
    inv = np.linalg.inv(np.asarray(affine, float))
    return [np.asarray(t, np.float64) @ inv[:3, :3].T + inv[:3, 3] for t in tracts]


def tract_length(t):
    return float(np.linalg.norm(np.diff(t, axis=0), axis=1).sum()) if len(t) > 1 else 0.0


def resample_tracts(tracts, step):
    """Linear resampling so consecutive points are at most `step` apart (ends kept)."""
    out = []
    for t in tracts:
        t = np.asarray(t, np.float64)
        seg = np.linalg.norm(np.diff(t, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        n = max(2, int(np.ceil(s[-1] / step)) + 1)
        u = np.linspace(0.0, s[-1], n)
        out.append(np.stack([np.interp(u, s, t[:, d]) for d in range(3)], axis=1))
    return out


def median_step(tracts, n=2000):
    seg = [np.linalg.norm(np.diff(t, axis=0), axis=1) for t in tracts[:n] if len(t) > 1]
    return float(np.median(np.concatenate(seg))) if seg else 0.0


def _vtk_selftest():  # pragma: no cover - used by the tests
    a = [np.array([[0, 0, 0], [1, 2, 3.5]], float), np.array([[1, 1, 1], [2, 2, 2], [3, 3, 4]], float)]
    p = "_anicond_vtk_selftest.vtk"
    save_vtk_tracts(a, p)
    b = _read_vtk_legacy(p)
    os.remove(p)
    return all(np.allclose(x, y) for x, y in zip(a, b))


__all__ = ["as_image", "same_grid", "voxel_size", "labels_on_grid", "tensors_to_world", "world_rotation",
           "load_tracts", "save_vtk_tracts", "tracts_to_voxels", "resample_tracts", "tract_length", "median_step"]
