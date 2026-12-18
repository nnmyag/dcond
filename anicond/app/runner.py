# -*- coding: utf-8 -*-
"""
run(): one subject with files in and files out (used by the command line and the web app).

Inputs  tissue labels (all models); processed 4D DWI + bval + bvec (DM, VN, TB)
Outputs in out_dir:
  <subj>_sigma_iso.nii.gz        sigma_iso map (S/m) on the labels' grid
  <subj>_<model>.nii.gz          conductivity tensors [X Y Z 6], S/m, xx xy xz yy yz zz along the voxel axes
                                 (model: iso_seg, aniso_dm, aniso_vn, aniso_tb)
  <subj>_dti_tensor.nii.gz, <subj>_dti_fa.nii.gz   diffusion tensors (6 components, mm^2/s) and FA
  <subj>_tracts.trk              whole-brain tracts (TB)
  <subj>_summary.csv             tensor measures per model (compare.py) + agreement with reference tensors
"""
import csv
import os
import time

import numpy as np

from .. import api
from .. import compare as cmpm
from .. import pipeline as pl

SAMPLE_DIRS = (os.environ.get("ANICOND_SAMPLE", ""),
               os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "IXI258"),
               os.path.join(os.getcwd(), "data", "IXI258"))


def sample_dir():
    for d in SAMPLE_DIRS:
        if d and os.path.isfile(os.path.join(d, "inputs", "IXI258_dwi.nii.gz")):
            return os.path.normpath(d)
    raise FileNotFoundError("data/IXI258 not found: run from the package folder, or set ANICOND_SAMPLE")


def sample_inputs():
    """The sample subject's files (IXI258)."""
    d = sample_dir()
    i = os.path.join(d, "inputs")
    return {"subject": "IXI258", "dwi": os.path.join(i, "IXI258_dwi.nii.gz"), "bval": os.path.join(i, "IXI258.bval"),
            "bvec": os.path.join(i, "IXI258.bvec"), "labels": os.path.join(i, "IXI258_label_dwi.nii.gz"),
            "reference_dir": os.path.join(d, "reference")}


def reference_file(reference_dir, subject, key):
    return os.path.join(reference_dir, f"{subject}_{pl.MODELS[key]}___dwi.nii.gz")


def run(labels, dwi=None, bval=None, bvec=None, models=("iso", "dm", "vn", "tb"), freq="1hz", out_dir="anicond_output",
        subject="subject", cond_csv=None, reference_dir=None, save_tracts=True, voxel_mm=None,
        window_mm=api.WINDOW_MM, register=False, structural=None, log=None):
    """Run the pipeline; returns the summary rows (list of dicts). log: a function taking one line of text."""
    say = log or print
    t_start = time.perf_counter()
    models = [m.lower() for m in models]
    os.makedirs(out_dir, exist_ok=True)
    if any(m != "iso" for m in models) and not (dwi and bval and bvec):
        raise ValueError("DM, VN and TB need the DWI, bval and bvec files (Iso needs the labels only)")
    api.iso_conductivity_map(labels, cond_table=cond_csv, freq=freq,
                             out=os.path.join(out_dir, f"{subject}_sigma_iso.nii.gz"), log=say)
    if dwi:
        res = api.tensors_from_dwi(dwi, bval, bvec, labels, models=models, freq=freq, cond_table=cond_csv,
                                   out_dir=out_dir, subject=subject, save_tracts=save_tracts, voxel_mm=voxel_mm,
                                   window_mm=window_mm, register=register, structural=structural, log=say)
        dti = res["_dti"]
    else:
        img = api.sp.as_image(labels)
        lab = np.asarray(img.dataobj).astype(np.int32)
        t6 = pl.estimate(["iso"], lab, None, None, freq=freq, cond_csv=cond_csv, log=say)["iso"]
        res = {"tensors": {"iso": api._image(t6, img.affine, f"sigma tensor6 iso {freq} S/m")}, "labels": img}
        api._save(res["tensors"]["iso"], out_dir, f"{subject}_{pl.MODELS['iso']}.nii.gz", say)
        dti = None
    lab = np.asarray(res["labels"].dataobj).astype(np.int32)
    arrays = {k: np.asarray(v.dataobj) for k, v in res["tensors"].items()}
    rows = cmpm.model_measures(arrays, lab, dti)
    for r, key in zip(rows, arrays):
        r["file"] = f"{subject}_{pl.MODELS[key]}.nii.gz"
        r["reference"] = ""
        ref = reference_file(reference_dir, subject, key) if reference_dir else None
        if ref and os.path.isfile(ref) and freq == "1hz":
            dmax, nbad = pl.compare(arrays[key], ref)
            r["reference"] = f"max |diff| {dmax:.1e} S/m; {nbad} voxels > 1e-3 S/m"
    with open(os.path.join(out_dir, f"{subject}_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    say(f"Done in {time.perf_counter() - t_start:.0f} s; outputs in {os.path.abspath(out_dir)}")
    return rows


def run_sample(models=("iso", "dm", "vn", "tb"), freq="1hz", out_dir=None, log=None):
    """The whole pipeline on the sample subject, checked against the study's tensors (1 Hz)."""
    s = sample_inputs()
    out_dir = out_dir or os.path.join("anicond_output", "IXI258")
    return run(s["labels"], s["dwi"], s["bval"], s["bvec"], models=models, freq=freq, out_dir=out_dir,
               subject=s["subject"], reference_dir=s["reference_dir"], log=log)


def format_rows(rows):
    """The summary as a small text table."""
    text = cmpm.format_measures(rows)
    refs = [f"{r['model']:5s} {r['reference']}" for r in rows if r.get("reference")]
    return text + ("\nagreement with the study's tensors (1 Hz):\n" + "\n".join(refs) if refs else "")
