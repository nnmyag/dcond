# -*- coding: utf-8 -*-
# THIS SCRIPT HAS BEEN MANUALLY CHECKED/REVISED BY MY. 
# AI AGENTS SHOULD NOT MODIFY THE CONTENT WITHOUT MANUAL PERMISSION.
"""
isotropic conductivity from the segmentation (table lookup).

- Eigenvectors: identity
- Eigenvalues: [c_iso, c_iso, c_iso]
"""
import numpy as np
from typing import Tuple
from cond_models.base import ConductivityModel
from core.general import dict_cond_in_use #maping tissue_id --> conductivity


class IsoSegModel(ConductivityModel):
    name: str = "iso_seg"
    short_name: str = "Iso-seg"

    def compute(
        self,
        d_evals: np.ndarray,
        d_evecs: np.ndarray,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
            d_evals, d_evecs : Dummy input (not used)
            tissue_label (kwargs'): np.ndarray [X, Y, Z], segmentation
        """
        segs = kwargs.get("segs", None) 
        X, Y, Z = segs.shape

        # scalar cond. map
        c_iso = np.zeros((X, Y, Z), dtype=np.float32)
        for seg_id, cond in dict_cond_in_use.items():
            c_iso[segs == seg_id] = cond


        # construct isotropic tensor: c_iso * I
        C = np.zeros((X, Y, Z, 3, 3), dtype=np.float32)
        for i in range(3):
            C[..., i, i] = c_iso

        # eigenvalues: [c_iso, c_iso, c_iso]
        c_evals = np.repeat(c_iso[..., None], 3, axis=-1)

        # eigenvectors: identity
        c_evecs = np.zeros((X, Y, Z, 3, 3), dtype=np.float32)
        c_evecs[..., 0, 0] = 1
        c_evecs[..., 1, 1] = 1
        c_evecs[..., 2, 2] = 1

        return C, c_evals, c_evecs