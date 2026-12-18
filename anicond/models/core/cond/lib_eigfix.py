# -*- coding: utf-8 -*-
"""
Eigenvalue guards for DTI-derived conductivity tensors, as SimNIBS applies them.

Mirrors simnibs/utils/cond_utils.py (SimNIBS 4.6) `_fix_eigv`, the step
`cond2elmdata` runs on every anisotropic tensor before a simulation, with the
SimNIBS defaults (sim_struct.SimuList: aniso_maxcond = 2, aniso_maxratio = 10):

    1. a tensor whose eigenvalues are all <= 0 (or all ~0) is unusable and
       becomes isotropic: every eigenvalue := fill (the tissue's conductivity)
    2. eigenvalues above max_value are capped at max_value
    3. eigenvalues below lambda_1 / max_ratio (zero or negative included) are
       raised to lambda_1 / max_ratio

Used by cond_models/directmapping.py (SimNIBS "dir") and
cond_models/volumenormalized.py (SimNIBS "vn") so that their tensors match what
SimNIBS would build from the same diffusion tensor.

Eigenvalues must be sorted descending along the last axis (dipy's order).
"""
import numpy as np

SIMNIBS_MAX_COND = 2.0     # S/m, sim_struct.SimuList.aniso_maxcond
SIMNIBS_MAX_RATIO = 10.0   # sim_struct.SimuList.aniso_maxratio
# TB's VN fallback bounds (cond_models/tractbased.py); the VN model itself uses
# SimNIBS's defaults above
DESIGN_MAX_COND_REL = 3.0  # sigma_1 <= 3 * sigma_iso: top of the design document's
                           # along-fibre range [sigma_iso, 3 sigma_iso] (VN, normalised)
DESIGN_MAX_RATIO = 9.0     # top of hypothesis H1's band sigma_along/sigma_cross in [6, 9]
                           # (20260820_Tract_based_model_x_Model_scores.pdf)


def fix_eigv(evals, max_value, max_ratio, fill):
    """SimNIBS `_fix_eigv` for an array of eigenvalue triples.

    Params:
        evals     : [..., 3] eigenvalues, descending. Not modified.
        max_value : upper bound of any eigenvalue
        max_ratio : upper bound of lambda_1 / lambda_2 and lambda_1 / lambda_3
        fill      : scalar or [...] array; the isotropic value given to a
                    tensor that is negative semi-definite
    Returns (fixed [..., 3] float64 array, counts dict of what was changed).
    """
    e = np.array(evals, dtype=np.float64, copy=True)
    fill = np.broadcast_to(np.asarray(fill, dtype=np.float64), e.shape[:-1])

    bad = np.all(e <= 0.0, axis=-1) | np.all(np.isclose(e, 0.0), axis=-1)
    e[bad] = fill[bad][..., None]

    large = e > max_value
    e[large] = max_value

    floor = e[..., 0] / max_ratio
    small = e[..., 1:] < floor[..., None]
    e[..., 1:] = np.where(small, floor[..., None], e[..., 1:])

    counts = {"semidefinite": int(bad.sum()), "too_large": int(large.sum()),
              "too_small": int(small.sum())}
    return e, counts
