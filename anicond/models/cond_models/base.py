# THIS SCRIPT HAS BEEN MANUALLY CHECKED/REVISED BY MY. 
# AI AGENTS SHOULD NOT MODIFY THE CONTENT WITHOUT MANUAL PERMISSION.
"""
Standard interface for all conductivity models.

Returns: ONE array, the conductivity tensor in the order xx, xy, xz, yy, yz, zz. 
Eigenvalues / eigenvectors, when a caller needs them, come from eig_from_tensor6.

Which voxels are anisotropic: DM and VN map EVERY voxel with a diffusion tensor; TB and
the isotropic model give sigma_iso * I outside the anisotropic tissues (WM,
cerebellum, brainstem). 

Where the DTI fit failed (no diffusion eigenvectors: all zero) a model's tensor is
sigma_iso * I with identity eigenvectors (fill_missing_evecs).
"""

from abc import ABC, abstractmethod
from typing import Tuple
import numpy as np

#: (FSL dtifit's order).
TENSOR6_ORDER = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
TENSOR6_NAMES = ("xx", "xy", "xz", "yy", "yz", "zz")


def to_tensor6(C):
    """[..., 3, 3] symmetric -> [..., 6] (TENSOR6_ORDER)."""
    C = np.asarray(C)
    return np.stack([C[..., i, j] for i, j in TENSOR6_ORDER], axis=-1)


def from_tensor6(t6):
    """[..., 6] (TENSOR6_ORDER) -> [..., 3, 3] symmetric."""
    t6 = np.asarray(t6)
    C = np.empty(t6.shape[:-1] + (3, 3), dtype=t6.dtype)
    for k, (i, j) in enumerate(TENSOR6_ORDER):
        C[..., i, j] = t6[..., k]
        C[..., j, i] = t6[..., k]
    return C


def eig_from_tensor6(t6):
    """(C [..., 3, 3], evals [..., 3], evecs [..., 3, 3]) of a [..., 6] tensor:
    eigenvalues in DESCENDING order, evecs[..., :, k] the unit eigenvector of evals[..., k]. """
    C = from_tensor6(np.asarray(t6, dtype=np.float64))
    w, v = np.linalg.eigh(C)              # ascending
    return C, w[..., ::-1].copy(), v[..., :, ::-1].copy()


def fill_missing_evecs(d_evecs):
    c_evecs = np.array(d_evecs, copy=True)
    none = np.all(c_evecs == 0, axis=(-1, -2))
    c_evecs[none] = np.eye(3, dtype=c_evecs.dtype)
    return c_evecs


class ConductivityModel(ABC):
    """
    Base class for diffusion → conductivity tensor mapping.

    Input:
        d_evals: [X, Y, Z, 3]
        d_evecs: [X, Y, Z, 3, 3] will be reused for cond. tensor

    Output of model(...)  : [X, Y, Z, 6] conductivity tensor (TENSOR6_ORDER, S/m)
    Output of compute(...): C [X, Y, Z, 3, 3], c_evals [X, Y, Z, 3], c_evecs [X, Y, Z, 3, 3]
                            (the model's own eigen-representation; internal / debug use)
    """
    #: lib_cond.load_cond_model resolves cond_models/<name>.py by it.
    name: str = "base_model"

    #: Compact tag, where the full `name` is too long
    short_name: str = "Base"

    @abstractmethod
    def compute(
        self,
        d_evals: np.ndarray,
        d_evecs: np.ndarray,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Perform diffusion → conductivity mapping: (C, c_evals, c_evecs)."""
        pass

    def __call__(self, d_evals: np.ndarray, d_evecs: np.ndarray, **kwargs) -> np.ndarray:
        """The conductivity tensor [..., 6]."""
        C, _, _ = self.compute(d_evals, d_evecs, **kwargs)
        return to_tensor6(C)

    def validate_input(self, d_evals, d_evecs):
        if d_evals.shape[-1] != 3:
            raise ValueError("Diffusion evals must have shape [..., 3]")
        if d_evecs.shape[-2:] != (3, 3):
            raise ValueError("Diffusion evecs must have shape [..., 3, 3]")
        if d_evals.shape[:-1] != d_evecs.shape[:-2]:
            raise ValueError("Mismatch between d_evals and d_evecs spatial shape")