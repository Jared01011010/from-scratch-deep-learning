"""
Embedding layers and lookup utilities with explicit forward/backward passes.

Design:
- Part of a from-scratch deep learning framework with explicit gradient propagation.
- Embedding updates accumulate gradients into the embedding matrix parameter.

Public API:
- Exported symbols are listed in __all__.
"""

from __future__ import annotations

import torch
from torch import Tensor

from optim.initialization import initialize
from core.module import Module

__all__ = ["Embedding"]



class Embedding(Module):
    """
    Applies a lookup table to map discrete integer indices to fixed-size dense embedding vectors.
    """
    def __init__(self, num_embeddings: int, embdedding_dim: int, variant: str = 'xavier'):
        """
        Args:
            num_embeddings (int): Size of the dictionary (vocab size).
            embedding_dim (int): Size of each embedding vector.
            variant (str): Initialization strategy.
        """
        super().__init__()

        std = initialize(num_embeddings, embdedding_dim, variant)
        self.embds = self.reg_param('w', torch.randn(num_embeddings, embdedding_dim) * std)


    def forward(self, x: Tensor) -> Tensor:
        """
        Foward pass.
        
        Shape pipeline:
            x:   (B, T)   (Integer indices)
            out: (B, T, D)  where D = embedding_dim
        """
        out = self.embds.data[x]

        self.save_ctx({'x': x})
        return out
    

    def backward(self, out_grad: Tensor) -> None:
        """
        Backward pass.
        
        Shape pipeline:
            out_grad: (B, T, D)
            return:   None  (Indices are not differentiable)
        """
        x = self.get_ctx()['x']
        
        # Accumulate gradients for repeated indices
        # embds_grad[idx] += out_grad[x] where x == idx
        self.embds.grad.index_add_(0, x.flatten(), out_grad.view(-1, out_grad.shape[-1]))



# End of embedding.py