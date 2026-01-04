"""
Linear (dense) layers with explicit forward/backward passes.

Design:
- Part of a from-scratch deep learning framework with explicit gradient propagation.
- Parameter gradients are accumulated into core.Parameter.grad.

Public API:
- Exported symbols are listed in __all__.
"""

from __future__ import annotations

import torch
from torch import Tensor

from optim.initialization import initialize
from core.module import Module

__all__ = ["Linear"]
    


class Linear(Module):
    """
    Applies a linear transformation using matrix multiplication
    """
    def __init__(self, in_dim: int, out_dim: int, use_bias: bool = True, variant: str = 'xavier'):
        """
        Args:
            in_dim (int): Number of input features.
            out_dim (int): Number of output features.
            use_bias (bool): If true, adds a learnable bias to the output.
            variant (str): Initialization strategy.
        """
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.use_bias = use_bias

        std = initialize(in_dim, out_dim, variant)
        self.weight = self.reg_param('w', torch.randn(in_dim, out_dim) * std)
        
        if use_bias:
            self.bias = self.reg_param('b', torch.zeros(out_dim))


    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Shapes:
            x:   (..., in_dim)
            out: (..., out_dim)
        """

        # Matrix multiplication
        # out = x @ weight
        out = x.matmul(self.weight.data) 

        if self.use_bias:
            out.add_(self.bias.data)
            
        self.save_ctx({'x': x})
        return out


    def backward(self, out_grad: Tensor) -> Tensor:
        """
        Backward pass.

        Shapes:
            out_grad: (..., out_dim)
            in_grad:  (..., in_dim)
        """
        x = self.get_ctx()['x']

        # All leading dimensions are flattened into one dimension
        # to perform a standard 2D matrix multiplication
        x_flat = x.reshape(-1, self.in_dim)
        out_grad_flat = out_grad.reshape(-1, self.out_dim)
        
        # Weight gradient.
        weight_grad = x_flat.T @ out_grad_flat
        self.weight.grad.add_(weight_grad)

        # Bias gradient
        # Sum over all dimensions except the feature dimension
        if self.use_bias:
            r_dims = list(range(out_grad.dim() - 1))
            bias_grad = out_grad.sum(dim=r_dims)
            self.bias.grad.add_(bias_grad)

        # Input gradient.
        # in_grad = grad @ W.T
        in_grad = out_grad.matmul(self.weight.data.T) 
        return in_grad
    


# End of linear.py