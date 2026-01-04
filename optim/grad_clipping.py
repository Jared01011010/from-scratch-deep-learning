"""
Gradient clipping utilities (e.g., global norm clipping).

Design:
- Part of a from-scratch deep learning framework training utilities.
- Operates directly on core.Parameter.grad tensors.

Public API:
- Exported symbols are listed in __all__.
"""

from __future__ import annotations

from typing import Iterator

from core.parameter import Parameter

__all__ = ["GradNorm"]



class GradNorm:
    """
    Clips the global norm of the gradients.
    
    Scales all gradients tensors in place such that the global
    L2 norm does not exceed `max_norm`.
    """
    def __init__(self, parameters: Iterator[Parameter], max_norm: float, epsilon: float = 1e-8):
        """
        Args:
            parameters (Iterator): Model parameters.
            max_norm (float): The maximum allowable norm.
            epsilon (float): Small constant for numerical stability.
        """
        self.params = list(parameters)
        self.max_norm = max_norm
        self.eps = epsilon


    def __call__(self):
        """
        Calculates and clips gradient norm.
        """
        sum_sq_grad = 0.0

        for param in self.params:
            grad = param.grad
            sum_sq_grad += grad.pow(2).sum()

        grad_norm = sum_sq_grad.sqrt()

        # Clip if the total norm exceeds max_norm
        if grad_norm > self.max_norm:
            scale_factor = self.max_norm / grad_norm + self.eps

            for param in self.params:
                param.grad.mul_(scale_factor)

        return grad_norm.item()
    


# End of grad_clipping.py