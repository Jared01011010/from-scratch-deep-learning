"""
Activation functions implemented with explicit forward and backward passes.

Design:
- Part of a from-scratch deep learning framework with explicit forward/backward passes.
- Uses torch.Tensor as a numerical backend, but does not rely on torch.autograd.
- Stores backward context only when in training mode.

Public API:
- Exported symbols are listed in __all__.
"""

from __future__ import annotations

import torch
from torch import Tensor
import torch.nn.functional as F
import math

from core.module import Module

__all__ = [
    'Sigmoid',
    'ReLU',
    'Tanh',
    'GELU',
    'SiLU',
    'Softmax'
]



class Activation(Module):
    """
    Base class for activation functions.
    """
    def __init__(self, opt: bool):
        """
        Args:
            opt (bool): If True, uses a PyTorch's optimized implementation.
                        If False, uses a manual arithmetic implementation.
        """
        super().__init__()
        self.opt = opt



class Sigmoid(Activation):
    """
    Applies the Sigmoid function element-wise.
    """
    def __init__(self, opt: bool = True):
        super().__init__(opt)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.
        
        Shape pipeline:
            x:   (...)
            out: (...)
        """
        if self.opt:
            out = torch.sigmoid(x)
        else:
            out = 1.0 / (1.0 + torch.exp(-x))

        self.save_ctx({'out': out})
        return out
    
    def backward(self, out_grad: Tensor) -> Tensor:
        """
        Backward pass.
        
        Shapes:
            out_grad: (...)
            in_grad:  (...)
        """
        out = self.get_ctx()['out']

        in_grad = out_grad * out * (1 - out)
        return in_grad
    


class ReLU(Activation):
    """
    Applies the Rectifies Linear Unit function element-wise.
    """
    def __init__(self, opt: bool = True):
        super().__init__(opt)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.
        
        Shapes pipeline:
            x:   (...)
            out: (...)
        """
        if self.opt:
            out = torch.relu(x)
        else:
            out = x.clamp(min=0)

        self.save_ctx({'x': x})
        return out
    
    def backward(self, out_grad):
        """
        Backward pass.
        
        Shape pipeline:
            out_grad: (...)
            in_grad:  (...)
        """
        x = self.get_ctx()['x']

        in_grad = out_grad * (x > 0.0).float()
        return in_grad
    


class Tanh(Activation):
    """
    Aplies the Hyperbolic Tangent function element-wise.
    """
    def __init__(self, opt: bool =True):
        super().__init__(opt)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.
        
        Shape pipeline:
            x:   (...)
            out: (...)
        """
        if self.opt:
            out = torch.tanh(x)
        else:
            a = torch.exp(x)
            b = torch.exp(-x)
            out = (a - b) / (a + b)

        self.save_ctx({'out': out})
        return out

    def backward(self, out_grad: Tensor) -> Tensor:
        """
        Backward pass.
        
        Shape pipeline:
            out_grad: (...)
            in_grad:  (...)
        """
        out = self.get_ctx()['out']

        in_grad = out_grad * (1.0 - out**2)
        return in_grad
    


class Softmax(Activation):
    """
    Applies the Softmax function.
    """
    def __init__(self, dim: int = -1, opt: bool = True):
        """
        Args:
            dim (int): The dimension along which Sofmax will be computed.
        """
        super().__init__(opt)
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.
        
        Shape pipeline:
            x:   (...)
            out: (...)
        """
        if self.opt:
            out = torch.softmax(x, dim=self.dim)
        else:
            # Numerical stability shift: substract max(x) to prevent overflow
            shifted_x = x - x.max(dim=self.dim, keepdim=True).values
            exp_x = torch.exp(shifted_x)
            out = exp_x / exp_x.sum(dim=self.dim, keepdim=True)

        self.save_ctx({'out': out})
        return out
    
    def backward(self, out_grad: Tensor) -> Tensor:
        """
        Backward pass.
        
        Shape pipeline:
            out_grad: (...)
            in_grad:  (...)
        """
        out = self.get_ctx()['out']

        dot = (out_grad * out).sum(dim=self.dim, keepdim=True)
        in_grad = out * (out_grad - dot)
        return in_grad



class GELU(Activation):
    """
    Applies the Gaussian Error Linear Unit function.
    """
    def __init__(self, opt):
        super().__init__(opt)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.
        
        Shape pipeline:
            x:   (...)
            out: (...)
        """
        if self.opt:
            out = F.gelu(x, approximate='none')
        else:
            # Cummulative distribution function of x
            cdf_x = 0.5 * (1 + torch.erf(x / math.sqrt(2)))
            out = x * cdf_x

        self.save_ctx({'x': x})
        return out
    
    def backward(self, out_grad: Tensor) -> Tensor:
        """
        Backward pass.
        
        Shape pipeline:
            out_grad: (...)
            in_grad:  (...)
        """
        x = self.get_ctx()['x']

        # Cummulative distribution function of x
        cdf_x = 0.5 * (1 + torch.erf(x / math.sqrt(2)))
        # Probability distribution function of x
        pdf_x = (1.0 / math.sqrt(2.0 * math.pi)) * torch.exp(-0.5 * x**2)

        in_grad = out_grad * (cdf_x + x * pdf_x)
        return in_grad
    


class SiLU(Activation):
    """
    Applies the Sigmoid Linear Unit (Swish) function element-wise.
    """
    def __init__(self, opt: bool = True):
        super().__init__(opt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Shape pipeline:
            x:   (...)
            out: (...)
        """
        if self.opt:
            out = F.silu(x)
        else:
            sig_x = torch.sigmoid(x)
            out = x * sig_x

        self.save_ctx({'x': x})
        return out
    
    def backward(self, out_grad: torch.Tensor) -> torch.Tensor:
        """
        Backward pass.
        
        Shape pipeline:
            out_grad: (...)
            in_grad:  (...)
        """
        x = self.get_ctx()['x']

        sig_x = torch.sigmoid(x)
        sig_grad = out_grad * sig_x * (1 - sig_x)

        in_grad = out_grad * sig_x + sig_grad * x
        return in_grad
    


# End of activation.py