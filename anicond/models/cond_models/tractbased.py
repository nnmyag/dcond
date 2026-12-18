# -*- coding: utf-8 -*-
# THIS SCRIPT HAS BEEN MANUALLY CHECKED/REVISED BY MY. 
# AI AGENTS SHOULD NOT MODIFY THE CONTENT WITHOUT MANUAL PERMISSION.
"""
Tract-Based Conductivity Model (TB, original)

Per anisotropic voxel (WM, brainstem, cerebellum):
    1. the tracts through the voxel's window give an orientation tensor T;
       eigenvalues lambda_1 >= lambda_2 >= lambda_3 (sum 1), coherence c = lambda_1 - lambda_3
    2. the anisotropy: r = 1 + (r_max - 1) c, shape factors
           s_i = r ** ((3 lambda_i - 1) / (3 c))          (s_1 / s_3 = r)
    3. the magnitude: sigma_i = sigma_iso * s_i / K(s_para, s_perp), K the spherical
       average of the EFFECTIVE conductivity (Kangasmaa et al., 2025), s_para = s_1,
       s_perp = (s_2 + s_3) / 2. K is homogeneous of degree 1 in (s_para, s_perp), so
       the spherical average of sigma_eff comes out at exactly sigma_iso.
    4. eigenvectors: T's.

    Fallbacks: too few tracts through the voxel, or too few in-window tangents 
    -> the VN of the voxel, with TB's design bounds (sigma_1 <= 3 sigma_iso).

Inputs:
    d_evals    : [X, Y, Z, 3]      diffusion eigenvalues
    d_evecs    : [X, Y, Z, 3, 3]   diffusion eigenvectors
    segs       : [X, Y, Z]         tissue segmentation
    streamlines: list of (P, 3)    whole-brain tracts in DWI VOX space
Outputs:
    C       : [X, Y, Z, 3, 3]  conductivity tensor
    c_evals : [X, Y, Z, 3]     eigenvalues (descending; [..., 0] = along)
    c_evecs : [X, Y, Z, 3, 3]  eigenvectors ([..., i, k] = i-th comp. of k-th evec)
"""

import time
from typing import List, Optional, Tuple

import numpy as np

from cond_models.base import ConductivityModel
from cond_models.volumenormalized import VolumeNormalizedModel
from core import general as gnr
from core.cond import lib_tractref as ltref
from core.cond.lib_eigfix import DESIGN_MAX_COND_REL, DESIGN_MAX_RATIO
from core.cond.lib_effcond import eff_cond_spherical_mean
from core.cond.lib_tractbased_debug import TractBasedDebugMixin

# The VN fallback's bounds
FALLBACK_MAX_COND_REL = DESIGN_MAX_COND_REL   # 3: sigma_1 <= 3 sigma_iso
FALLBACK_MAX_RATIO = DESIGN_MAX_RATIO         # 9: the top of H1's band


class TractBasedModel(ConductivityModel, TractBasedDebugMixin):
    name: str = "tractbased"
    short_name: str = "TB"

    def __init__(
        self,
        dict_cond: dict = None,
        window: int = None,
        r_max: float = 6.0,
        wm_id: List[int] = None,
        min_center_tracts: int = None,
        min_tangent_tracts: int = None,
        win_tract_len_minlim: float = None,
        eps: float = 1e-12,
        coh_eps: float = 1e-6,
    ):
        """
        Params:
            dict_cond      : Mapping tissue_id -> isotropic conductivity
            window         : Window edge length W (voxels); W in {1, 3, 5}.
            r_max          : Upper limit for the along/cross conductivity ratio
            wm_id          : anisotropic tissue id(s) (defaults to gnr.ls_aniso_seg)  # Added by Claude AI: WM + cerebellum
            min_center_tracts : Voxels with N_x < min_center_tracts fall back to volume-normalized.
                             Defaults to gnr.tract_min_center_tracts.
            min_tangent_tracts: below this the structure tensor is untrustworthy.
                             Defaults to gnr.tract_min_tangent_tracts.
            win_tract_len_minlim: Min in-window traversal length (voxels). Default h (>=1.0).
            coh_eps        : Coherence below this -> isotropic
        """
        self.dict_cond = dict_cond if dict_cond is not None else gnr.dict_cond_in_use
        # Window geometry comes from lib_tractref
        self.window, self.h, self.radius, self.win_tract_len_minlim = \
            ltref.window_geometry(window, win_tract_len_minlim)
        self.r_max = float(r_max)
        self.wm_id = wm_id if wm_id is not None else gnr.ls_aniso_seg  # Added by Claude AI: was gnr.ls_wm_seg
        if np.isscalar(self.wm_id):
            self.wm_id = [int(self.wm_id)]
        self.min_center_tracts = int(
            min_center_tracts if min_center_tracts is not None
            else gnr.tract_min_center_tracts)
        self.min_tangent_tracts = int(
            min_tangent_tracts if min_tangent_tracts is not None
            else gnr.tract_min_tangent_tracts)
        self.eps = eps
        self.coh_eps = coh_eps
        self._compute_time_s = 0.0      # wall time of the last compute(), whole volume

    # --- tract directions -> three conductivities ---
    def _shape_factors(self, lam: np.ndarray, c: float) -> Tuple[np.ndarray, float]:
        """Relative conductivities, with lam: T's eigenvalues, sum 1; c: coherence"""
        r = 1.0 + (self.r_max - 1.0) * c
        expo = (3.0 * lam - 1.0) / (3.0 * c)
        return r ** expo, r

    def _eigen_conductivity(self, lam: np.ndarray, c: float, sigma_iso: float):
        """The voxel conductivities (S/m)"""
        s, _r = self._shape_factors(lam, c)
        s_para = float(s[0])                      # along
        s_perp = 0.5 * float(s[1] + s[2])         # across
        K = float(eff_cond_spherical_mean(s_para, s_perp, eps=self.eps))

        return np.asarray(sigma_iso * s / max(K, self.eps), dtype=np.float64)

    def _build_voxel_index(self, streamlines, wm_mask):
        """Voxel (i, j, k) -> ids of the tracts through it."""
        return ltref.build_voxel_index(streamlines, wm_mask)

    def _structure_tensor(self, center, sids, streamlines):
        """T: summarizes tract tangents in a spherical window.
        Returns (T, n_used); T None -> too few tracts."""
        return ltref.structure_tensor(
            center, sids, streamlines,
            radius=self.radius,
            min_tangent_tracts=self.min_tangent_tracts,
            win_tract_len_minlim=self.win_tract_len_minlim,
            eps=self.eps,
        )

    def compute(
        self,
        d_evals: np.ndarray,
        d_evecs: np.ndarray,
        segs: Optional[np.ndarray] = None,
        streamlines: Optional[list] = None,
        affine: Optional[np.ndarray] = None,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Conductivity tensors on the DWI grid. All voxels start at sigma_iso * I;
        anisotropic voxels get the TB tensor, or VN when tracts are too few."""
        self.validate_input(d_evals, d_evecs)
        if segs is None:
            raise ValueError("segmentation is required")
        if streamlines is None:
            raise ValueError("whole-brain tracts (VOX space) are required")

        t_start = time.perf_counter()
        X, Y, Z, _ = d_evals.shape
        shape = (X, Y, Z)

        # 0. intial at every voxel: sigma_iso * I
        c_iso = np.zeros(shape, dtype=np.float64)
        for seg_id, cond in self.dict_cond.items():
            c_iso[segs == seg_id] = cond
        c_evals = np.repeat(c_iso[..., None], 3, axis=-1).astype(np.float32)
        c_evecs = np.zeros((X, Y, Z, 3, 3), dtype=np.float32)
        for i in range(3):
            c_evecs[..., i, i] = 1.0

        # 1. anisotropic voxels
        wm_mask = np.isin(segs, self.wm_id)
        if not np.any(wm_mask):
            raise ValueError("WM mask is empty for the given wm_id")
        # sigma_iso per voxel; this default only where the WM-like tissue has no table value.
        sigma_iso_default = float(self.dict_cond.get(self.wm_id[0], gnr.WM_ISO_COND)) 

        # 2. VN tensors for the fallback, with TB's design bounds
        vn_model = VolumeNormalizedModel(dict_cond=self.dict_cond,
                                         max_cond=FALLBACK_MAX_COND_REL,
                                         max_ratio=FALLBACK_MAX_RATIO)
        _, vn_evals, vn_evecs = vn_model.compute(d_evals, d_evecs, segs=segs)

        # 3. tracts through each voxel
        voxel2sl = self._build_voxel_index(streamlines, wm_mask)
        wm_voxels = np.argwhere(wm_mask)
        N_map = np.zeros(shape, dtype=np.int64)
        for (i, j, k) in wm_voxels:
            N_map[i, j, k] = len(voxel2sl.get((i, j, k), ()))

        # 4. voxel by voxel
        for (i, j, k) in wm_voxels:
            N_x = N_map[i, j, k]

            # too few tracts -> VN
            if N_x < self.min_center_tracts:
                c_evals[i, j, k] = vn_evals[i, j, k]
                c_evecs[i, j, k] = vn_evecs[i, j, k]
                continue

            # structure tensor T of the window
            sids = voxel2sl.get((i, j, k), ())
            T, n_used = self._structure_tensor((i, j, k), sids, streamlines)
            if T is None:                       # -> VN
                c_evals[i, j, k] = vn_evals[i, j, k]
                c_evecs[i, j, k] = vn_evecs[i, j, k]
                continue

            # eigenvalues / directions, largest first
            evals, evecs = np.linalg.eigh(T)
            order = np.argsort(evals)[::-1]
            lam = np.clip(evals[order], 0.0, None)
            vecs = evecs[:, order]

            c = float(lam[0] - lam[2])          # coherence, 0..1
            sigma_iso = float(c_iso[i, j, k]) or sigma_iso_default  
            if c < self.coh_eps:
                sig = np.full(3, sigma_iso, dtype=np.float64)   # isotropic
            else:
                sig = self._eigen_conductivity(lam, c, sigma_iso)

            c_evals[i, j, k] = sig.astype(np.float32)
            c_evecs[i, j, k] = vecs.astype(np.float32)

        # 5. Then complete conductivity tensor (C)
        C = np.zeros((X, Y, Z, 3, 3), dtype=np.float32)
        for i in range(3):
            for j in range(3):
                C[..., i, j] = (
                    c_evals[..., 0] * c_evecs[..., i, 0] * c_evecs[..., j, 0] +
                    c_evals[..., 1] * c_evecs[..., i, 1] * c_evecs[..., j, 1] +
                    c_evals[..., 2] * c_evecs[..., i, 2] * c_evecs[..., j, 2]
                )
        self._compute_time_s = time.perf_counter() - t_start
        print(f"[{self.short_name}] whole volume: {self._compute_time_s:.1f} s")
        return C, c_evals, c_evecs
