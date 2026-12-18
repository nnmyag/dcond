# -*- coding: utf-8 -*-
"""
Example 4: tensors on another grid, FSL dtifit tensors, and SimNIBS labels.

  python examples/example_4_grids_and_files.py [--dir anicond_output/IXI258]

Input  (an output folder of example 2): IXI258_aniso_tb.nii.gz, IXI258_dti_tensor.nii.gz
Output (in <dir>/example_4):
  IXI258_aniso_tb_1mm.nii.gz      TB tensors resampled to 1 mm isotropic voxels (log-Euclidean)
  fsl/IXI258_tensor.nii.gz         the DTI tensors written as FSL dtifit would (--save_tensor), then read back
  IXI258_aniso_vn_from_fsl.nii.gz  VN tensors from those FSL tensors (= example 2's VN)
"""
import argparse
import os
import sys

import numpy as np
import nibabel as nib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import anicond  # noqa: E402
from anicond import tensors  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=os.path.join("anicond_output", "IXI258"))
a = ap.parse_args()
s = anicond.sample_inputs()
out = os.path.join(a.dir, "example_4")
os.makedirs(os.path.join(out, "fsl"), exist_ok=True)

# 1. another grid: 1 mm isotropic, the same field of view
tb = os.path.join(a.dir, "IXI258_aniso_tb.nii.gz")
anicond.resample_tensors(tb, 1.0, method="log-euclidean", out=os.path.join(out, "IXI258_aniso_tb_1mm.nii.gz"))

# 2. FSL dtifit tensors: written in FSL's frame (x flipped: the sample's affine has a positive determinant),
#    read back, and used for VN
dti = os.path.join(a.dir, "IXI258_dti_tensor.nii.gz")
tensors.write_fsl_dtifit(dti, os.path.join(out, "fsl", "IXI258"))
fsl = anicond.read_fsl_dtifit(os.path.join(out, "fsl", "IXI258"))
r = anicond.tensors_from_dti(fsl, s["labels"], models=("vn",), out_dir=out, subject="IXI258_from_fsl")
vn = nib.load(os.path.join(a.dir, "IXI258_aniso_vn.nii.gz")).get_fdata()
print(f"VN from the FSL tensors vs example 2: max |diff| {np.abs(r['tensors']['vn'].get_fdata() - vn).max():.1e} S/m")

# 3. SimNIBS labels: the preset table (charm ids: 1 WM, 2 GM, 3 CSF, ...); here just its conductivities
print("SimNIBS preset:", anicond.table_roles("simnibs"))
