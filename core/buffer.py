"""
Non-learnable Buffer wrapper for persistent module state (e.g., running statistics).

Design:
- Part of a from-scratch deep learning framework with explicit forward/backward passes.
- Buffers are included in state_dict but are not optimized.

Public API:
- Exported symbols are listed in __all__.
"""

from __future__ import annotations

from torch import Tensor

__all__ = ["Buffer"]



class Buffer:
    """
    Wraps a PyTorch tensor for non-learnable state tensor (e.g., running mean/var).
    """
    def __init__(self, data: Tensor, name: str):
        """
        Args:
            data (Tensor): The underlying tensor containing state values.
            name (str): Unique indentifier for the buffer.
        """
        self.data = data
        self.name = name

    def to(self, device):
        """
        Moves data to the specified device.
        """
        self.data = self.data.to(device)

    def __repr__(self):
        return (f"Buffer(name={self.name}, shape={tuple(self.data.shape)})")
    


# End of buffer.py