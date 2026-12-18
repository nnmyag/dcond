# -*- coding: utf-8 -*-
"""
Example 3 -- your own whole-brain tracts + labels (+ diffusion tensors) -> TB tensors.

Uses the tracts and diffusion tensors of example 2 (run it first), and shows the three ways in:
  a) .trk tracts + the 6-component DTI file           -> TB with the VN fallback (the study's TB)
  b) the same tracts as a legacy VTK file in LPS mm    -> space="lps" (as from ITK-based tools)
  c) VTK tracts without any diffusion data             -> TB with the isotropic fallback (fallback="iso")
Each result is compared with example 2's TB.

  python examples/example_3_tensors_from_tracts.py [--dir DIR]
"""
import argparse
import os
import sys

import numpy as np
import nibabel as nib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import anicond  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=os.path.join("anicond_output", "IXI258"), help="example 2's output folder")
a = ap.parse_args()
d = a.dir
trk, dti = os.path.join(d, "IXI258_tracts.trk"), os.path.join(d, "IXI258_dti_tensor.nii.gz")
if not os.path.isfile(trk):
    sys.exit(f"{trk} not found: run example_2_tensors_from_dwi.py first")
labels = anicond.sample_inputs()["labels"]
tb2 = nib.load(os.path.join(d, "IXI258_aniso_tb.nii.gz")).get_fdata()


def report(name, res):
    t = np.asarray(res["tensors"]["tb"].dataobj)
    diff = np.abs(t - tb2).max(-1)
    print(f"==> {name}: vs example 2's TB max |diff| {diff.max():.1e} S/m, {(diff > 1e-3).sum()} voxels > 1e-3 S/m\n")


report("a) trk + DTI", anicond.tensors_from_tracts(trk, labels, dti=dti, out_dir=os.path.join(d, "from_tracts"),
                                                    subject="IXI258"))
vtk = os.path.join(d, "IXI258_tracts_lps.vtk")
anicond.save_vtk_tracts([p * np.array([-1.0, -1.0, 1.0]) for p in anicond.load_tracts(trk)], vtk)
report("b) VTK (LPS) + DTI", anicond.tensors_from_tracts(vtk, labels, dti=dti, space="lps"))
report("c) VTK (LPS), no DTI, isotropic fallback (differs where TB fell back to VN)",
       anicond.tensors_from_tracts(vtk, labels, space="lps", fallback="iso"))
