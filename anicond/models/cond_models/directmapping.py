# THIS SCRIPT HAS BEEN MANUALLY CHECKED/REVISED BY MY. 
# AI AGENTS SHOULD NOT MODIFY THE CONTENT WITHOUT MANUAL PERMISSION.
"""
Diffusion-to-conductivity mapping. Every voxel is mapped, regardless of tissue type.

Follows SimNIBS 4.6 anisotropy type "dir", with max_cond = 2 S/m and max_ratio = 10.

Inputs:
- d_evals: diffusion eigenvalues [X,Y,Z,3]
- d_evecs: diffusion eigenvectors [X,Y,Z,3,3]
- segs: tissue labels [X,Y,Z]

Outputs:
- C: conductivity tensor field
- c_evals: conductivity eigenvalues
- c_evecs: eigenvectors (the diffusion's; identity where the DTI fit failed)
"""

import numpy as np
from typing import Tuple, Optional, List
from cond_models.base import ConductivityModel, fill_missing_evecs
from core import general as gnr
from core.cond.lib_eigfix import fix_eigv, SIMNIBS_MAX_COND, SIMNIBS_MAX_RATIO


class DirectMappingModel(ConductivityModel):
    name: str = "directmapping"
    short_name: str = "DM"

    def __init__(
        self,
        dict_cond: dict = None,
        WM_segs: List[int] = None,
        GM_segs: List[int] = None,
        clip_min: float = 0.0,
        eps: float = 1e-12,
        max_cond: float = SIMNIBS_MAX_COND,
        max_ratio: float = SIMNIBS_MAX_RATIO,
    ):
        """
        Params:
            dict_cond: Mapping tissue_id -> isotropic conductivity
            WM_segs, GM_segs   : list of WM/GM label IDs
            clip_min : Minimum conductivity (stability constraint)
            eps      : Numerical stability constant
            max_cond : Largest conductivity eigenvalue allowed (S/m; SimNIBS 2)
            max_ratio: Largest sigma_1/sigma_3 allowed (SimNIBS 10)
        """
        self.dict_cond = dict_cond if dict_cond is not None else gnr.dict_cond_in_use
        self.WM_segs = WM_segs if WM_segs is not None else gnr.ls_aniso_seg #[13, 14, 15, 4]
        self.GM_segs = GM_segs if GM_segs is not None else gnr.ls_gm_seg #[8]
        self.clip_min = clip_min
        self.eps = eps
        self.max_cond = float(max_cond)
        self.max_ratio = float(max_ratio)

    def global_scale(self, d_evals: np.ndarray, segs: np.ndarray):
        """Whole-brain scale factor k (sigma_i = k * lambda_i) and the
        WM/GM geometric diffusion coefficients it is built from.

        The ids of WM_segs and GM_segs are grouped by conductivity value; each
        group is one tissue term, as each tissue tag is in SimNIBS.

        Returns (k, k_WM, k_GM); k_WM / k_GM are the coefficients of the pooled
        WM / GM voxels, for display only. 
        """
        wm_mask = np.isin(segs, self.WM_segs)
        gm_mask = np.isin(segs, self.GM_segs)
        if not np.any(wm_mask):
            raise ValueError("WM mask is empty")
        if not np.any(gm_mask):
            raise ValueError("GM mask is empty")

        # Geometric diffusion coefficient per label: cbrt(mean(prod of eigenvalues)).
        tissues = {}                         # conductivity -> ids
        for t in dict.fromkeys(list(self.WM_segs) + list(self.GM_segs)):
            tissues.setdefault(float(self.dict_cond.get(t, 0.0)), []).append(t)
        num, den = 0.0, 0.0
        for sigma_t, ids in tissues.items():
            sel = np.isin(segs, ids)
            if not np.any(sel):
                continue
            k_t = float(np.cbrt(np.mean(np.prod(d_evals[sel], axis=1))))
            num += k_t * sigma_t
            den += k_t ** 2
        k = float(num / (den + self.eps))

        k_WM = float(np.cbrt(np.mean(np.prod(d_evals[wm_mask], axis=1))))
        k_GM = float(np.cbrt(np.mean(np.prod(d_evals[gm_mask], axis=1))))
        return k, k_WM, k_GM

    def guard_diffusion(self, d_evals: np.ndarray) -> np.ndarray:
        """before the scale is fitted: ratio floor only, no upper bound."""
        fixed, self.fix_counts_diffusion = fix_eigv(d_evals, 1e10, self.max_ratio, -1e-6)
        return fixed

    def compute(
        self,
        d_evals: np.ndarray,
        d_evecs: np.ndarray,
        segs: Optional[np.ndarray] = None,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

        if segs is None:
            raise ValueError("segmentation is required for tissue-aware scaling")

        X, Y, Z, _ = d_evals.shape
        c_evecs = fill_missing_evecs(d_evecs)   # identity where the DTI fit failed

        self.validate_input(d_evals, d_evecs)

        # global scaling factor from WM/GM diffusion statistics (guarded evals)
        d_fixed = self.guard_diffusion(d_evals)
        k, _, _ = self.global_scale(d_fixed, segs)
        self.k = k

        # ------------------------------------------
        # eigenvalue mapping & tensor reconstruction
        # ------------------------------------------
        c_iso = np.zeros((X, Y, Z), dtype=np.float64)
        for seg_id, cond in self.dict_cond.items():
            c_iso[segs == seg_id] = cond
        c_evals, self.fix_counts = fix_eigv(d_fixed * k, self.max_cond, self.max_ratio, c_iso)
        c_evals = np.maximum(c_evals, self.clip_min)
        
        C = np.zeros((X, Y, Z, 3, 3), dtype=np.float32)
        for i in range(3):
            for j in range(3):
                C[..., i, j] = (
                    c_evals[..., 0] * c_evecs[..., i, 0] * c_evecs[..., j, 0] +
                    c_evals[..., 1] * c_evecs[..., i, 1] * c_evecs[..., j, 1] +
                    c_evals[..., 2] * c_evecs[..., i, 2] * c_evecs[..., j, 2]
                )
        

        return C, c_evals, c_evecs