# THIS SCRIPT HAS BEEN MANUALLY CHECKED/REVISED BY MY. 
# AI AGENTS SHOULD NOT MODIFY THE CONTENT WITHOUT MANUAL PERMISSION.
import numpy as np
from typing import Tuple, Optional
from cond_models.base import ConductivityModel, fill_missing_evecs

from core.general import dict_cond_in_use #maping tissue_id --> conductivity
from core.cond.lib_eigfix import fix_eigv, SIMNIBS_MAX_COND, SIMNIBS_MAX_RATIO


class VolumeNormalizedModel(ConductivityModel):
    """
    Volume-normalized conductivity mapping (Güllmar et al., 2010).
    Every voxel with a diffusion tensor is mapped, regardless of tissue.

    Key idea:
        det(c_aniso​)=det(c_iso​)
        with det() is the product of three eigenvalues, or the tensor volume.

    Voxel-wise mapping:
        c_evals = alpha * d_evals
        alpha = c_iso / cbrt(prod(d_evals))

    This preserves anisotropy while matching isotropic conductivity locally.

    Follows SimNIBS 4.6 "vn" exactly, with max_cond = 2 and max_ratio = 10.
    """

    name: str = "volumenormalized"
    short_name: str = "VN"
    def __init__(
        self,
        dict_cond: dict = None,
        clip_min: float = 0.0,
        eps: float = 1e-12,
        max_cond: float = SIMNIBS_MAX_COND,
        max_ratio: float = SIMNIBS_MAX_RATIO,
    ):
        """
        Params:
            dict_cond: Mapping tissue_id -> isotropic conductivity
            clip_min : Minimum conductivity
            eps      : Numerical stability constant
            max_cond : Bound of the normalised eigenvalues, sigma_1 <= max_cond * c_iso
            max_ratio: Largest lambda_1/lambda_3 allowed
        """
        self.dict_cond = dict_cond if dict_cond is not None else dict_cond_in_use
        self.clip_min = clip_min
        self.eps = eps
        self.max_cond = float(max_cond)
        self.max_ratio = float(max_ratio)

    def compute(
        self,
        d_evals: np.ndarray,
        d_evecs: np.ndarray,
        segs: Optional[np.ndarray] = None,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

        self.validate_input(d_evals, d_evecs)

        if segs is None:
            raise ValueError("segmentation is required for tissue-wise conductivity")

        X, Y, Z, _ = d_evals.shape
        c_evecs = fill_missing_evecs(d_evecs)   # identity where the DTI fit failed

        # Isotropic conductivity map (use instance mapping if provided)
        c_iso = np.zeros((X, Y, Z), dtype=np.float32)
        for seg_id, cond in self.dict_cond.items():
            c_iso[segs == seg_id] = cond

        # ----------------------------------
        # an all-zero tensor is isotropic
        # ----------------------------------
        e = np.array(d_evals, dtype=np.float64, copy=True)
        zero = np.all(np.isclose(e, 0.0), axis=-1)
        e[zero] = 1.0

        # ----------------------------------
        # Normalise by the tensor volume (TV = λ1 * λ2 * λ3), fix, twice
        # ----------------------------------
        tv_cbr = np.cbrt(np.abs(np.prod(e, axis=-1)))   # (X, Y, Z)
        # a single zero eigenvalue makes TV 0 => apply the ratio floor to fix the divide-by-0
        flat = tv_cbr <= self.eps
        if np.any(flat):
            e[flat] = np.maximum(e[flat], e[flat][:, :1] / self.max_ratio)
            tv_cbr[flat] = np.cbrt(np.abs(np.prod(e[flat], axis=-1)))
        e /= np.maximum(tv_cbr, self.eps)[..., None]
        e, self.fix_counts = fix_eigv(e, self.max_cond, self.max_ratio, 1.0)
        e /= np.cbrt(np.prod(e, axis=-1))[..., None]
        e, _ = fix_eigv(e, self.max_cond, self.max_ratio, 1.0)
        self.fix_counts["zero_tensor"] = int(zero.sum())

        # ----------------------------------
        # Diffusion-to-conductivity mapping
        # ----------------------------------
        c_evals = e * c_iso[..., None]
        c_evals = np.maximum(c_evals, self.clip_min)

        # -----------------------------
        # Tensor reconstruction
        # -----------------------------
        C = np.zeros((X, Y, Z, 3, 3), dtype=np.float32)

        for i in range(3):
            for j in range(3):
                C[..., i, j] = (
                    c_evals[..., 0] * c_evecs[..., i, 0] * c_evecs[..., j, 0] +
                    c_evals[..., 1] * c_evecs[..., i, 1] * c_evecs[..., j, 1] +
                    c_evals[..., 2] * c_evecs[..., i, 2] * c_evecs[..., j, 2]
                )

        return C, c_evals, c_evecs