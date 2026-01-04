"""
Sequential container for composing modules in a feed-forward chain.

Design:
- Part of a from-scratch deep learning framework with explicit forward/backward passes.
- Propagates gradients through contained modules in reverse order.

Public API:
- Exported symbols are listed in __all__.
"""

from __future__ import annotations

from torch import Tensor

from core.module import Module

__all__ = ["Sequential"]



class Sequential(Module):
    """
    A container that processes modules sequentially.
    
    Passes the output of one module as the input to the next in the order
    they were passed to the constructor.
    """
    def __init__(self, *layers: Module):
        super().__init__()
        
        for i, layer in enumerate(layers):
            self.reg_module(f"Layer[{i+1}]", layer)


    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.
        
        Shape pipeline:
            x:   (B, ...)   (Input to first layer).
            out: (B, ...)   (Output to last layer).
        """
        for layer in self._modules.values():
            x = layer(x)
        return x


    def backward(self, out_grad: Tensor) -> Tensor:
        """
        Backward pass.
        
        Shape pipeline:
            out_grad: (B, ...)    (Gradient w.r.t. last layer output).
            in_grad:  (B, ...)    (Gradient w.r.t. first layer input).
        """
        for layer in reversed(list(self._modules.values())):
            out_grad = layer.backward(out_grad)
        return out_grad


    def __len__(self):
        return len(self._modules) 


    def __getitem__(self, idx: int):
        return list(self._modules.values())[idx]



# End of sequential.py