"""
Normalization modules implemented with explicit forward and backward passes.

Design:
- Part of a from-scratch deep learning framework with explicit forward/backward passes.
- Uses torch.Tensor as a numerical backend, but does not rely on torch.autograd.
- Stores backward context only when in training mode.

Public API:
- Exported symbols are listed in __all__.

Notes:
- BatchNorm maintains running statistics during training and uses them during inference.
"""

from __future__ import annotations

import torch
from torch import Tensor

from core.module import Module

__all__ = [
    "StandardScaler",
    "BatchNorm",
    "LayerNorm",
    "RMSNorm",
    "Dropout"
]



class Normalization(Module):
    """
    Base class for normalization modules.
    """
    def __init__(self):
        super().__init__()



class StandardScaler(Normalization):
    """
    Applies standard normalization (z-score) over specified dimensions.
    """
    def __init__(self, dim: tuple, eps: float = 1e-8):
        """
        Args:
            dim (tuple): Dimensions to reduce for mean/var computation.
            eps (float): Epsilon for numerical stability.
        """
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.stats = None


    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass:
        
        Shape pipeline:
            x:   (...)
            out: (...)
        """
        mean = x.mean(dim=self.dim, keepdim=True)
        var = x.var(dim=self.dim, keepdim=True, unbiased=False)
        std_inv = 1 / torch.sqrt(var + self.eps)

        self.stats = (mean, var)

        out = (x - mean) * std_inv

        self.save_ctx({'out': out, 'std_inv': std_inv})
        return out
        

    def backward(self, out_grad: Tensor) -> Tensor:
        """
        Backward pass.

        Shapes:
            out_grad: (...)
            in_grad:  (...)
        """
        ctx = self.get_ctx()
        out, std_inv = ctx['out'], ctx['std_inv']

        # Z-score gradient
        mean_grad = out_grad.mean(self.dim, keepdim=True)
        mean_proj = (out_grad * out).mean(self.dim, keepdim=True)
        
        in_grad = std_inv * (out_grad - mean_grad - out * mean_proj)
        return in_grad



class BatchNorm(Normalization):
    """
    Applies Batch Normalization over the main feature dimension.
    
    Maintains running statistics during training and uses them during inference.
    """
    def __init__(self, dim: int, momentum: float = 0.9, eps: float = 1e-8):
        """
        Args:
            dim (int): Number of input features.
            momentum (float): Momentum for the running mean/var updates.
            eps (float): Epsilon for numerical stability.
        """
        super().__init__()
        self.mom = momentum
        self.eps = eps

        self.weight = self.reg_param('w', torch.ones(dim))
        self.bias = self.reg_param('b', torch.zeros(dim))

        self.run_mean = self.reg_buffer('r_mean', torch.zeros(dim))
        self.run_var = self.reg_buffer('r_var', torch.ones(dim))

        self.stds = self.reg_module('StandardScaler()', StandardScaler((0,), eps))


    def forward(self, x: Tensor) -> Tensor:
        """
        Foward pass.
        
        Shape pipeline:
            x:     (B, C, ...)
            x_std: (B, C, ..)
            out:   (B, C, ...)
        """
        # Reduction dims for calculating mean/var over batch and spatial dimensions
        r_dim = (0,) + tuple(range(2, x.dim()))
        self.stds.dim = r_dim
        
        rm, rv = self.run_mean.data, self.run_var.data

        # View (broadcast) dimensions for affine parameters
        v_dim = (1, -1) + (1,) * (x.dim() - 2)

        if self.training:
            x_std = self.stds(x)

            # Update running statistics
            mean, var = self.stds.stats
            rm.mul_(self.mom).add_((1 - self.mom) * mean.view(-1))
            rv.mul_(self.mom).add_((1 - self.mom) * var.view(-1))

            self.save_ctx({'x_std': x_std, 'r_dim': r_dim, 'v_dim': v_dim})
        else:
            x_std = (x - rm.view(v_dim)) / (rv.view(v_dim) + self.eps).sqrt()

        w = self.weight.data.view(v_dim)
        b = self.bias.data.view(v_dim)

        out = w * x_std + b
        return out    
    

    def backward(self, out_grad: Tensor) -> Tensor:
        """
        Backward pass.
        
        Shape pipeline:
            out_grad:  (B, C, ...)
            in_grad:   (B, C, ...)
        """
        ctx = self.get_ctx()
        x_std, r_dim, v_dim = ctx['x_std'], ctx['r_dim'], ctx['v_dim']

        # Weight gradient, sum over reduct dimensions (r_dim)
        w_grad = (out_grad * x_std).sum(r_dim)
        self.weight.grad.add_(w_grad)

        # Bias gradient, sum over reduct dimensions (r_dim)
        b_grad = out_grad.sum(r_dim)
        self.bias.grad.add_(b_grad)

        # Input gradient
        x_std_grad = out_grad * self.weight.data.view(v_dim)
        in_grad = self.stds.backward(x_std_grad)
        return in_grad



class LayerNorm(Normalization):
    """
    Applies Layer Normalization over the last dimension.
    """
    def __init__(self, dim: int, eps: float =1e-8):
        """
        Args:
            dim (int): Number of features in the last dimension.
            eps (float): Epsilon for numerical stability.
        """
        super().__init__()

        self.weight = self.reg_param('w', torch.ones(dim))
        self.bias = self.reg_param('b', torch.zeros(dim))

        self.stds = self.reg_module('StandardScaler()', StandardScaler((-1,), eps))


    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.
        
        Shape pipeline:
            x:   (B, ..., D)
            out: (B, ..., D)
        """
        # View (broadcast) dimensions for affine parameters
        v_dim = (1,) * (x.dim() - 1) + (-1,)

        x_std = self.stds(x)

        w = self.weight.data.view(v_dim)
        b = self.bias.data.view(v_dim)
        out = w * x_std + b

        self.save_ctx({'x_std': x_std, 'v_dim': v_dim})
        return out
    

    def backward(self, out_grad: Tensor) -> Tensor:
        """
        Backward pass.
        
        Shape pipeline:
            out_grad: (B, ..., D)
            in_grad:  (B, ..., D)
        """
        ctx = self.get_ctx()
        x_std = ctx['x_std']
        v_dim = ctx['v_dim']

        # Reduction dimensions for gradient accumulation
        r_dim = tuple(range(out_grad.dim() - 1))

        # Weight gradient, sum over reduct dimensions (r_dim)
        w_grad = (out_grad * x_std).sum(r_dim)
        self.weight.grad.add_(w_grad)

        # Bias gradient, sum over reduct dimensions (r_dim)
        b_grad = out_grad.sum(r_dim)
        self.bias.grad.add_(b_grad)

        # Input gradient
        x_std_grad = out_grad * self.weight.data.view(v_dim)
        in_grad = self.stds.backward(x_std_grad)
        return in_grad
    


class RMSNorm(Normalization):
    """
    Applies Root Mean Square Normalization over the last dimension.
    """
    def __init__(self, dim: int, eps: float = 1e-8):
        """
        Args:
            dim (int): Number of features in the last dimension.
            eps (float): Epsilon for numerical stability.
        """
        super().__init__()
        self.eps = eps

        self.weight = self.reg_param('w', torch.ones(dim))


    def forward(self, x: Tensor) -> Tensor:
        """
        Foward pass.
        
        Shape pipeline:
            x:   (B, ..., D)
            out: (B, ..., D)
        """
        # View (broadcast) dimensions for affine parameters
        v_dim = (1,) * (x.dim() - 1) + (-1,)
        w = self.weight.data.view(v_dim)

        mean_sq = (x**2).mean(dim=-1, keepdim=True)
        rms = (mean_sq + self.eps).sqrt()
        out = w * (x / rms)

        self.save_ctx({'x': x, 'rms': rms, 'v_dim': v_dim})
        return out


    def backward(self, out_grad: Tensor) -> Tensor:
        """
        Backward pass.
        
        Shape pipeline:
            out_grad: (B, ..., D)
            in_grad:  (B, ..., D)
        """
        ctx = self.get_ctx()
        x, rms, v_dim = ctx['x'], ctx['rms'], ctx['v_dim']

        x_norm = x / rms

        # Reduction dimensions for gradient accumulation
        r_dim = tuple(range(out_grad.dim() - 1))

        # Weight gradient, sum over reduct dimensions (r_dim)
        w_grad = (x_norm * out_grad).sum(r_dim)
        self.weight.grad.add_(w_grad)

        # Input gradient
        gw = out_grad * self.weight.data.view(v_dim)
        gx_mean = (gw * x).mean(dim=-1, keepdim=True)

        inv_rms = 1.0 / rms
        inv_rms3 = inv_rms / (rms * rms)

        in_grad = (gw * inv_rms - x * gx_mean * inv_rms3)
        return in_grad



class Dropout(Normalization):
    """
    Applies Inverted Dropout.
    
    During training, randomly zeroes elements of the input tensor with probability 
    `drop_rate` and scales the rest to maintain expected values.
    """
    def __init__(self, dropout_rate: float = 0.1):
        """
        Args:
            dropout_rate (float): dropout probability.
        """
        super().__init__()
        self.drop_rate = dropout_rate


    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.
        
        Shape pipeline:
            x:   (...)
            out: (...)
        """
        if not self.training or self.drop_rate <= 0.0:
            return x
        
        mask = (torch.rand_like(x) > self.drop_rate).float()
        # Scale output
        out = x * mask / (1.0 - self.drop_rate)

        self.save_ctx({'mask': mask})
        return out


    def backward(self, out_grad: Tensor) -> Tensor:
        """
        Backward pass.
        
        Shape pipeline:
            out_grad: (...)
            in_grad:  (...)
        """
        if self.drop_rate <= 0.0:
            return out_grad
        
        mask = self.get_ctx()['mask']
        
        # Scale gradient
        in_grad = out_grad * mask / (1.0 - self.drop_rate)
        return in_grad
    


# End of normalization.py