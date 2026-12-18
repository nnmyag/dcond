# -*- coding: utf-8 -*-
"""
anicond -- isotropic conductivity maps and DM / VN / TB (tract-based) anisotropic conductivity tensors of the brain.

    import anicond
    anicond.iso_conductivity_map("labels.nii.gz", out="sigma_iso.nii.gz")                  # labels -> sigma_iso
    r = anicond.tensors_from_dwi("dwi.nii.gz", "dwi.bval", "dwi.bvec", "labels.nii.gz",
                                 models=("dm", "vn", "tb"), out_dir="out")                   # DWI -> tensors
    r = anicond.tensors_from_tracts("tracts.tck", "labels.nii.gz", dti="out/subject_dti_tensor.nii.gz",
                                    models=("tb",), out_dir="out")                            # tracts -> TB
    anicond.tensors_from_dti(anicond.read_fsl_dtifit("dti"), "labels.nii.gz")              # FSL dtifit -> DM, VN
    anicond.resample_tensors(t6_img, "head_grid.nii.gz")   # another grid (log-Euclidean)
    anicond.tensors_to_world(t6, affine)            # components along the world axes (oblique grids)

Tables: cond_table="study" (Table A1, default), "simnibs" (SimNIBS charm labels) or a CSV.
The conductivity models themselves (the study's code) are in anicond/models/; the study's pipeline steps in
anicond.pipeline, registration in anicond.registration, the manuscript's tensor measures in anicond.compare,
grid / space / tract-file helpers in anicond.spaces.
"""
from .pipeline import FREQS, MODELS, MODEL_NAMES                                              # noqa: F401
from .api import (iso_conductivity_map, tensors_from_dwi, tensors_from_tracts, tensors_from_dti,  # noqa: F401
                  dti_from_tensor6, dti_to_tensor6)
from .pipeline import TABLES, table_roles                                                    # noqa: F401
from .tensors import resample_tensors, read_fsl_dtifit                                      # noqa: F401
from .registration import register_labels                                                   # noqa: F401
from .spaces import (labels_on_grid, load_tracts, save_vtk_tracts, tensors_to_world)        # noqa: F401
from .compare import model_measures, format_measures, voxel_values                          # noqa: F401
from .app.runner import format_rows, run, run_sample, sample_inputs                             # noqa: F401

__version__ = "1.2.0"
