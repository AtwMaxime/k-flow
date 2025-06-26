import torch
import torch.nn.functional as F
import sys
import math
sys.path.append(".")
from data.loader_wavelet import WaveletMultiScaleDataset


class KFlowMethod:
    def __init__(self, derivative_function, mu_prime=lambda t: 1.0):
        """
        Args:
            derivative_function: function(coeffs, k, eps) → dPhi/dk dict in wavelet space
            mu_prime: bump function derivative μ′(t), defaults to constant 1
        """
        self.derivative_fn = derivative_function
        self.mu_prime = mu_prime

    def apply_k_mask(self, coeffs, k: float, noise_dict=None):
        return WaveletMultiScaleDataset.apply_k_mask(coeffs, k, noise_dict=noise_dict)

    def compute_dphi_dk(self, coeffs, k: float, eps: float = 1e-3, noise_dict=None):
        """
        Computes dPhi_k/dk using the user-defined derivative function with fixed noise.
        Returns:
            Dict[int, Dict[str, Tensor]] same structure as coeffs
        """
        return self.derivative_fn(coeffs, k, eps, noise_dict=noise_dict)

    def compute_rhs_eq11(self, coeffs, k: float, noise_dict=None):
        """
        Computes the analytical RHS of Equation (11) in wavelet space:
        mu'(t) * (epsilon - real) for interpolated band, 0 elsewhere
        Returns:
            Dict[int, Dict[str, Tensor]]
        """
        k_floor = int(k)
        t = k - k_floor
        mu_prime_val = self.mu_prime(t)

        rhs = {}
        for level in coeffs:
            rhs[level] = {}
            for band in coeffs[level]:
                real = coeffs[level][band]
                if level == k_floor + 1:
                    noise = noise_dict[level][band] if noise_dict is not None else torch.randn_like(real)
                    rhs[level][band] = mu_prime_val * (noise - real)
                else:
                    rhs[level][band] = torch.zeros_like(real)
        return rhs
    
    