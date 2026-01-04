"""
Learnable Parameter wrapper with gradient storage and device transfer.

Design:
- Part of a from-scratch deep learning framework with explicit gradient propagation.
- Stores tensor data and an explicit grad buffer for manual backprop.

Public API:
- Exported symbols are listed in __all__.
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = ["Parameter"]



class Parameter:
    """
    Wraps ad PyTorch tensor to track learnable parameters and their gradients.
    """
    def __init__(self, data: Tensor, name: str):
        """
        Args:
            data (Tensor): The underlying tensor containing parameter values.
            name (str): Unique identifier for the parameter.
        """
        self.data = data
        self.grad = torch.zeros_like(data)
        self.name = name

    def zero_grad(self):
        """
        Resets gradients to zero.
        """
        self.grad.zero_()

    def to(self, device):
        """
        Moves data and gradients to the specified device.
        """
        self.data = self.data.to(device)
        self.grad = self.grad.to(device)

    def __repr__(self):
        return f"Parameter(name={self.name}, shape={tuple(self.data.shape)})"
