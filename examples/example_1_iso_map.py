# -*- coding: utf-8 -*-
"""
Example 1 -- labels -> isotropic conductivity map (sigma_iso, S/m), at 1 Hz (tDCS) and 10 kHz (TMS).

  python examples/example_1_iso_map.py [--labels L.nii.gz] [--cond-table T.csv] [--out DIR]

Default input: the sample subject's labels (data/IXI258/inputs/IXI258_label_dwi.nii.gz, ids of Table A1).
Output: <out>/IXI258_sigma_iso_<freq>.nii.gz
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import anicond  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--labels", default=anicond.sample_inputs()["labels"])
ap.add_argument("--cond-table", default=None, help="own table: tissue_id, conductivity_iso_<freq> columns")
ap.add_argument("--out", default=os.path.join("anicond_output", "IXI258"))
a = ap.parse_args()
for freq in ("1hz", "10khz"):
    anicond.iso_conductivity_map(a.labels, cond_table=a.cond_table, freq=freq,
                                 out=os.path.join(a.out, f"IXI258_sigma_iso_{freq}.nii.gz"))
