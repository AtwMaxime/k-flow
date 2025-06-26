import torch
import sys
sys.path.append(".")
from data.loader_wavelet import WaveletMultiScaleDataset

def finite_diff_wavelet(coeffs, k, eps=1e-3, noise_dict=None):
    """
    Computes finite difference approximation of dPhi/dk using fixed noise.
    Args:
        coeffs: wavelet coeff dict
        k: scale parameter
        eps: small step for finite difference
        noise_dict: fixed noise dict to ensure consistency across phi_k and phi_k+eps
    Returns:
        dphi: Dict[int][str] -> Tensor
    """
    # Prevent crossing interpolation boundary
    max_eps = 1.0 - (k % 1.0)
    eps = min(eps, max_eps - 1e-6)  # small margin for floating point safety

    phi_k     = WaveletMultiScaleDataset.apply_k_mask(coeffs, k,       noise_dict=noise_dict)
    phi_k_eps = WaveletMultiScaleDataset.apply_k_mask(coeffs, k + eps, noise_dict=noise_dict)

    dphi = {}
    for level in phi_k:
        dphi[level] = {}
        for band in phi_k[level]:
            dphi[level][band] = (phi_k_eps[level][band] - phi_k[level][band]) / eps
    return dphi
