# -*- coding: utf-8 -*-
# MANUALLY CHECKED BY MY. AI SHOULD NOT MODIFY THIS FILE WITHOUT PERMISSION PER TIME.
"""
Effective conductivity of an axially symmetric tensor, averaged over directions
(Kangasmaa et al., 2025, doi:10.1088/1361-6560/adfe31).
"""
import numpy as np


def eff_cond_spherical_mean(s_para, s_perp, eps=1e-12):
    """Spherical average of the effective conductivity. 
    
        sigma_eff(alpha) = sqrt((sigma_para cos a)^2 + (sigma_perp sin a)^2)
        K = (1 / 4pi) * Integral sigma_eff dOmega        (doi:10.1088/1361-6560/adfe31)

    Evaluated in closed form. With u = cos(alpha),
        K = Int_0^1 sqrt(sigma_perp^2 + (sigma_para^2 - sigma_perp^2) u^2) du
          = sigma_para/2 + (sigma_perp^2 / 2a) * ln((sigma_para + a) / sigma_perp),
        with a = sqrt(sigma_para^2 - sigma_perp^2)

    Three regimes, all handled:
      - prolate (sigma_para > sigma_perp, the physical case here): the log form above.
      - a -> 0 (isotropic): a removable singularity, so the limit K -> sigma is
        substituted rather than computed.
      - oblate (sigma_para < sigma_perp): a is imaginary and the same integral
        continues as arcsin((sqrt(sigma_perp^2 - sigma_para^2)) / sigma_perp).
        Not reachable from the tract-based models (their s_1 >= mean(s_2, s_3)),
        but the branch keeps the helper valid for any tensor handed to it.

    Mathematic note on the logarithmic form of arcsin: 
        arcsinh(x) = ln(x + √(x² + 1))

    Params:
        s_para, s_perp : scalars or broadcastable arrays; along- / cross-fiber
                         conductivity. Must be positive.
        eps            : relative cutoff selecting the degenerate branch.
    Returns: array (or 0-d array) of the same broadcast shape.
    """
    sp = np.asarray(s_para, dtype=np.float64)
    sq = np.asarray(s_perp, dtype=np.float64)

    d2 = sp ** 2 - sq ** 2
    a = np.sqrt(np.abs(d2))
    degenerate = a <= eps * np.maximum(np.abs(sp), eps)

    # Keep every branch finite: the guarded values are discarded by np.where.
    a_safe = np.where(degenerate, 1.0, a)
    sq_safe = np.where(sq > eps, sq, 1.0)

    # ln((sigma_para + a) / sigma_perp) == arcsinh(a / sigma_perp) when
    # sigma_para = sqrt(a^2 + sigma_perp^2); arcsinh stays accurate for small a.
    prolate = 0.5 * sp + (sq ** 2 / (2.0 * a_safe)) * np.arcsinh(a_safe / sq_safe)
    oblate = 0.5 * sp + (sq ** 2 / (2.0 * a_safe)) * np.arcsin(
        np.clip(a_safe / sq_safe, -1.0, 1.0))

    return np.where(degenerate, 0.5 * (sp + sq),
                    np.where(d2 > 0.0, prolate, oblate))
