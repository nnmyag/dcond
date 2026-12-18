# -*- coding: utf-8 -*-
"""
Compare the models' tensors as in the manuscript (Section 3.1, Figure 2, Table 2a), for one subject.

  python examples/compare_models.py [--dir anicond_output/IXI258] [--subject IXI258] [--labels L.nii.gz] [--out DIR]

Input  (an output folder of example 2 / 'anicond dwi'): <subj>_{iso_seg,aniso_dm,aniso_vn,aniso_tb}.nii.gz,
       <subj>_dti_tensor.nii.gz; the labels on the same grid (default: the sample's)
Output (default <dir>/comparison):
  tensor_measures.csv     per model, means over the WM-related voxels with a valid diffusion tensor:
                          sigma_1/sigma_3, C-D angle (deg), sigma_eff/sigma_iso, sigma_perp/sigma_iso, TB's VN-fallback share
  tensor_histograms.png   the per-voxel distributions of the first three (Figure 2 shows them pooled over 50 subjects)
  tensor_slices.png       one axial slice per model: mean conductivity, principal direction, sigma_1/sigma_3
The manuscript's values (50 subjects, mean): sigma_1/sigma_3 DM 2.37, VN 2.25, TB 4.09; sigma_eff/sigma_iso DM 0.963,
VN 1.088, TB 1.014; TB fell back to VN in 40% of the voxels.
"""
import argparse
import csv
import os
import sys

import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import anicond  # noqa: E402
from anicond import api, compare  # noqa: E402
from anicond import pipeline as pl  # noqa: E402

COLOR = {"iso": "#000000", "dm": "#0072B2", "vn": "#009E73", "tb": "#D55E00"}     # as in the manuscript
LABEL = {"iso": "Iso", "dm": "DM", "vn": "VN", "tb": "TB"}
HIST = {"s1_s3": (np.linspace(1, 10, 91), r"$\sigma_1/\sigma_3$"),
        "angle_deg": (np.linspace(0, 90, 91), "C–D angle (°)"),
        "seff_siso": (np.linspace(0.4, 1.6, 121), r"$\sigma_\mathrm{eff}/\sigma_\mathrm{iso}$")}
GREY_MAX = 0.4                                   # S/m at full brightness

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=os.path.join("anicond_output", "IXI258"))
ap.add_argument("--subject", default="IXI258")
ap.add_argument("--labels", default=None, help="labels on the tensors' grid (default: the sample's)")
ap.add_argument("--freq", default="1hz")
ap.add_argument("--out", default=None)
a = ap.parse_args()
out = a.out or os.path.join(a.dir, "comparison")
os.makedirs(out, exist_ok=True)
pl.use_conductivities(a.freq)
f = lambda name: os.path.join(a.dir, f"{a.subject}_{name}.nii.gz")              # noqa: E731
labels_path = a.labels or (f("labels_dwi") if os.path.isfile(f("labels_dwi")) else anicond.sample_inputs()["labels"])
lab = np.asarray(nib.load(labels_path).dataobj).astype(np.int32)
dti = api.dti_from_tensor6(np.asarray(nib.load(f("dti_tensor")).dataobj))
T = {k: np.asarray(nib.load(f(pl.MODELS[k])).dataobj) for k in pl.MODELS if os.path.isfile(f(pl.MODELS[k]))}

# --- measures (Table 2a)
rows = compare.model_measures(T, lab, dti)
with open(os.path.join(out, "tensor_measures.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(compare.format_measures(rows))

# --- histograms (Figure 2's quantities)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
for ax, (k, (edges, xl)) in zip(axes, HIST.items()):
    for m in ("dm", "vn", "tb"):
        if m not in T:
            continue
        v = compare.voxel_values(T[m], lab, dti)[k]
        h, _ = np.histogram(np.clip(v, edges[0], edges[-1] - 1e-9), edges)
        ax.stairs(100 * h / h.sum(), edges, color=COLOR[m], lw=1.4, label=LABEL[m])
        ax.axvline(v.mean(), color=COLOR[m], ls="--", lw=1)
    ax.set_xlabel(xl)
    ax.set_ylabel("% of the voxels")
    if k == "angle_deg":
        ax.set_yscale("log")
axes[0].legend(frameon=False)
fig.suptitle(f"{a.subject}: WM-related voxels with a valid diffusion tensor ({rows[0]['n_voxels']}); dashed = mean",
             fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(out, "tensor_histograms.png"), dpi=200)
plt.close(fig)

# --- slices
from cond_models.base import eig_from_tensor6  # noqa: E402
z = int(np.argmax(np.isin(lab, pl.gnr.ls_wm_seg).sum(axis=(0, 1))))
models = [m for m in pl.MODELS if m in T]
fig, axes = plt.subplots(len(models), 3, figsize=(8.4, 2.6 * len(models)))
for r, m in enumerate(models):
    s = T[m][:, :, z, :]
    _, ev, V = eig_from_tensor6(s)
    md = ev.mean(-1)
    cfa = np.sqrt(1.5 * ((ev - md[..., None]) ** 2).sum(-1) / np.maximum((ev ** 2).sum(-1), 1e-20))
    brain = lab[:, :, z] > 0
    rgb = np.abs(V[..., :, 0]) * np.clip(cfa / 0.5, 0, 1)[..., None] * brain[..., None]
    ratio = np.where(brain, ev[..., 0] / np.maximum(ev[..., 2], 1e-12), np.nan)
    cm = plt.get_cmap("magma").copy()
    cm.set_bad("black")
    panels = [(np.clip(md / GREY_MAX, 0, 1), dict(cmap="gray", vmin=0, vmax=1)), (rgb, {}),
              (ratio, dict(cmap=cm, vmin=1, vmax=6))]
    for c, (img, kw) in enumerate(panels):
        ax = axes[r, c]
        im = ax.imshow(np.swapaxes(img, 0, 1), origin="lower", interpolation="nearest", **kw)
        ax.set_xticks([]); ax.set_yticks([])
        for sp_ in ax.spines.values():
            sp_.set_visible(False)
        if c == 0:
            ax.set_ylabel(LABEL[m], color=COLOR[m], fontsize=12)
        if r == 0:
            ax.set_title(["mean σ (0–0.4 S/m)", "σ₁ direction (R–L red, A–P green, S–I blue)", "σ₁/σ₃ (1–6)"][c],
                         fontsize=9)
        if c == 2 and r == len(models) - 1:
            fig.colorbar(im, cax=ax.inset_axes([0.15, -0.09, 0.7, 0.05]), orientation="horizontal")
fig.suptitle(f"{a.subject}, axial slice {z} of the DWI grid (voxel axes)", fontsize=10)
fig.savefig(os.path.join(out, "tensor_slices.png"), dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"saved {out}/tensor_measures.csv, tensor_histograms.png, tensor_slices.png")
