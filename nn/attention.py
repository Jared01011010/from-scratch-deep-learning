"""
Attention mechanisms implemented with explicit forward/backward passes.

Design:
- Part of a from-scratch deep learning framework with explicit gradient propagation.
- Intended for transformer-style experimentation (e.g., scaled dot-product attention).

Public API:
- Exported symbols are listed in __all__.
"""

from __future__ import annotations

import torch
from torch import Tensor
import math
from typing import Tuple

from core.module import Module
from nn.activation import Softmax
from nn.normalization import Dropout

__all__ = ["ScaledDotAttention"]



class ScaledDotAttention(Module):
    """
    Applies Scaled Dot Product Attention.
    
    Supports both Multihead-Attention (MHA) and Grouped Query Attention (GQA)
    by automatically broadcasting Keys and Values to match Queary heads if needed.
    """
    def __init__(self, dropout_rate: float = 0.1):
        """
        Args:
            dropout_rate (float): Dropout probability at attention weights.
        """
        super().__init__()
        self.drop_rate = dropout_rate
        self.num_groups = None

        self.softmax = self.reg_module('Softmax()', Softmax())

        if dropout_rate > 0.0:
            self.drop = self.reg_module('Dropout()', Dropout(dropout_rate))


    def forward(self, QKV: Tuple[Tensor, Tensor, Tensor], mask = None) -> Tensor:
        """
        Forward pass.
        
        Shape pipeline:
            Q:           (B, H, L, D)
            K, V:        (B, H_qk, L, D) / (B, H, L, D)
            att_weights: (B, H, L, L)
            out:         (B, H, L, D)
        """
        Q, K, V = QKV

        Q_heads = Q.shape[1]
        K_heads = K.shape[1]
        V_heads = V.shape[1]

        # Handle Grouped Query Attention (GQA) or Multi-Query Attention (MQA)
        # If Q has more heads that K/V, repeat K/V to match Q
        if (Q_heads != K_heads) and (Q_heads % K_heads == 0) and (K_heads == V_heads):
            self.num_groups = Q_heads // K_heads
            K = K.repeat_interleave(self.num_groups, dim=1)
            V = V.repeat_interleave(self.num_groups, dim=1)

        elif (Q_heads == K_heads == V_heads):
            pass

        else:
            raise RuntimeError("Invalid Q/K/V head configuration.")

        # Attention scores
        scale = 1. / math.sqrt(Q.shape[-1])
        att_weights = (Q @ K.transpose(-2, -1)) * scale

        if mask is not None:
            att_weights = att_weights + mask

        att_weights = self.softmax(att_weights)

        if self.drop_rate > 0.0:
            att_weights = self.drop(att_weights)

        out = att_weights @ V

        self.save_ctx({
            'QKV': (Q, K, V), 
            'att_w': att_weights, 
            'scl': scale
        })
        return out
    

    def backward(self, out_grad: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Backward pass.
        
        Shape pipeline:
            out_grad: (B, H, L, D).
            in_grad:  (B, H, L, D).
        """
        ctx = self.get_ctx()
        Q, K, V = ctx['QKV']
        att_weights = ctx['att_w']
        scale = ctx['scl']

        # V_grad[b, h] = att_weights[b, h].T @ out_grad[b, h]
        V_grad = torch.einsum("bhil,bhid->bhld", att_weights, out_grad)

        # att_grad[b, h] = out_grad[b, h] @ V[b, h].T
        att_grad = torch.einsum("bhid,bhld->bhil", out_grad, V)

        if self.drop_rate > 0.0:
            att_grad = self.drop.backward(att_grad)

        att_grad = self.softmax.backward(att_grad)
        att_grad = att_grad * scale

        # Q_grad[b, h] = att_grad[b, h] @ K[b, h]
        Q_grad = torch.einsum("bhil,bhld->bhid", att_grad, K)

        # K_grad[b, h] = (Q[b, h].T @ att_grad[b, h]).T
        K_grad = torch.einsum("bhid,bhil->bhld", Q, att_grad)

        # If GQA or MQA were used, reduce gradients back to original V/K head shape
        if self.num_groups is not None:
            B, H, L, D = K_grad.shape
            
            K_grad = K_grad.view(B, -1, self.num_groups, L, D).sum(dim=2)
            V_grad = V_grad.view(B, -1, self.num_groups, L, D).sum(dim=2)

        return Q_grad, K_grad, V_grad
    


# End of attention.py