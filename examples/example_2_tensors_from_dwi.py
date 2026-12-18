# -*- coding: utf-8 -*-
"""
Example 2 -- DWI + labels -> DTI, whole-brain tracts and the Iso, DM, VN, TB tensors (the study's pipeline),
checked against the study's tensors of the sample subject.

  python examples/example_2_tensors_from_dwi.py [--out DIR]        (about 2 minutes)

Outputs in <out>: IXI258_<model>.nii.gz (tensors), IXI258_dti_tensor.nii.gz, IXI258_dti_fa.nii.gz,
IXI258_tracts.trk (input of example 3), IXI258_sigma_iso.nii.gz, IXI258_summary.csv.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import anicond  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=os.path.join("anicond_output", "IXI258"))
a = ap.parse_args()
print("\n" + anicond.format_rows(anicond.run_sample(out_dir=a.out)))
