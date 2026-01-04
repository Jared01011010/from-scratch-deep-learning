"""
Pooling layers (max/avg) with explicit forward/backward passes.

Design:
- Part of a from-scratch deep learning framework with explicit gradient propagation.
- Max pooling stores argmax indices (or equivalent) for backward routing.

Public API:
- Exported symbols are listed in __all__.
"""

from __future__ import annotations

import torch
from torch import Tensor
import torch.nn.functional as F

from core.module import Module

__all__ = [
    'MaxPool2D',
    'AveragePool2D',
    'GlobalAveragePool2D'
]



class MaxPool2D(Module):
    """
    Applies 2D max pooling using the im2col technique.
    """
    def __init__(self, kernel_size: int, stride: int, padding: int = 0):
        """
        Args:
            kernel_size (int): Size of the pooling kernel (K).
            stride (int): Stride of the kernel.
            padding (int): Zero-padding added to both sides of the input.
        """
        super().__init__()
        self.K = kernel_size
        self.stride = stride
        self.pad = padding


    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass
        
        Shape pipeline:
            x:     (B, C, H_in, W_in)
            x_pad: (B, C, H_pad, W_pad)
            cols:  (B, C, K * K, L)
            out:   (B, C, H_out, W_out)
        """
        B, C, H_in, W_in = x.shape

        if self.pad > 0:
            # Use -inf instead of 0 to prevent it being max over negative values.
            x_pad = F.pad(x, self.pad, mode='constant', value=float('-inf'))
        else:
            x_pad = x

        H_pad, W_pad = x_pad.shape[-2], x_pad.shape[-1]

        # Unfold (im2col): extract sliding K x K patches into columns
        cols = F.unfold(
            x_pad, kernel_size=self.K, 
            padding=0, stride=self.stride
        )

        L = cols.shape[-1]
        cols = cols.view(B, C, self.K * self.K, L)

        # Max reduction along the kernel dimensions (K * K)
        max_val, max_idx = cols.max(dim=2)
 
        # Compute output spatial dimensions.
        H_out = (H_pad - self.K) // self.stride + 1
        W_out = (W_pad - self.K) // self.stride + 1

        out = max_val.view(B, C, H_out, W_out)

        self.save_ctx({'max_idx': max_idx, 'shape': (H_pad, W_pad, L)})
        return out
    

    def backward(self, out_grad: Tensor) -> Tensor:
        """
        Backward pass.
        
        Shape pipeline:
            out_grad: (B, C, H_out, W_out)
            in_grad:  (B, C, H_in, W_in)
        """
        ctx = self.get_ctx()
        max_idx, (H_pad, W_pad, L) = ctx['max_idx'], ctx['shape']

        B, C, H_out, W_out = out_grad.shape
        
        # Flatten gradients to match the unfolded column shape.
        out_grad = out_grad.view(B, C, L)

        # Reconstruct pre-max shape
        cols_grad = torch.zeros(
            (B, C, self.K * self.K, L),
            device=out_grad.device,
            dtype=out_grad.dtype
        )
        # Route gradients only to the indices that achieved the max
        cols_grad.scatter_(2, max_idx.unsqueeze(2), out_grad.unsqueeze(2))

        cols_grad = cols_grad.view(B, C * self.K * self.K, L)

        # Fold columns back into the input shape
        x_pad_grad = F.fold(
            cols_grad, output_size=(H_pad, W_pad), 
            kernel_size=self.K, padding=0, stride=self.stride
        )

        if self.pad > 0:
            in_grad = x_pad_grad[:, :, self.pad:-self.pad, self.pad:-self.pad]
        else:
            in_grad = x_pad_grad
        return in_grad



class AveragePool2D(Module):
    """
    Applies 2D average pooling using the im2col technique.
    """
    def __init__(self, kernel_size: int, padding: int, stride: int = 1):
        """
        Args:
            kernel_size (int): Size of the pooling kernel (K).
            stride (int): Stride of the kernel.
            padding (int): Zero-padding added to both sides of the input.
        """
        super().__init__()
        self.K = kernel_size
        self.pad = padding
        self.stride = stride


    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass
        
        Shape pipeline:
            x:     (B, C, H_in, W_in)
            x_pad: (B, C, H_pad, W_pad)
            cols:  (B, C, K * K, L)
            out:   (B, C, H_out, W_out)
        """
        B, C, H_in, W_i = x.shape

        if self.pad > 0:
            x_pad = F.pad(x, self.pad, mode='constant', value=0.0)
        else:
            x_pad = x

        H_pad, W_pad = x_pad.shape[-1], x_pad.shape[-1]

        # Unfold (im2col): extract sliding K x K patches into columns
        cols = F.unfold(
            x, kernel_size=self.K, 
            padding=0, stride=self.stride
        )

        L = cols.shape[-1]
        cols = cols.view(B, C, self.K * self.K, L)
        
        # Average along the kernel dimension (K * K)
        out = cols.mean(dim=2)

        # Compute output spatial dimensions.
        H_out = (H_pad - self.K) // self.stride + 1
        W_out = (W_pad - self.K) // self.stride + 1

        out = out.view(B, C, H_out, W_out)

        self.save_ctx({'shape': (H_pad, W_pad, L)})
        return out
    

    def backward(self, out_grad: Tensor) -> Tensor:
        """
        Backward pass.
        
        Shape pipeline:
            out_grad: (B, C, H_out, W_out)
            in_grad:  (B, C, H_in, W_in)
        """
        H_pad, W_pad, L = self.get_ctx()['shape']

        B, C, H_out, W_out = out_grad.shape

        # Distribute gradients equally across the kernel dimension
        out_grad = out_grad.view(B, C, 1, L)
        out_grad = out_grad.expand(B, C, self.K * self.K, L).contiguous()
        out_grad = out_grad.view(B, C * self.K * self.K, L)

        # Scale by 1 / (K * K) (average derivative)
        out_grad = out_grad * (1.0 / (self.K * self.K))

        # Fold columns back into the input shape
        x_pad_grad = F.fold(
            out_grad, output_size=(H_pad, W_pad), 
            kernel_size=self.K, padding=0, stride=self.stride
        )

        if self.pad > 0:
            in_grad = x_pad_grad[:, :, self.pad:-self.pad, self.pad:-self.pad]
        else:
            in_grad = x_pad_grad
        return in_grad



class GlobalAveragePool2D(Module):
    """
    Applies Global Average Pooling.
    """
    def __init__(self):
        super().__init__()


    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.
        
        Shape pipeline:
            x:   (B, C, H, W)
            out: (B, C)
        """
        out = x.mean(dim=(-2, -1))

        self.save_ctx({'shape': x.shape})
        return out
    

    def backward(self, out_grad: Tensor) -> Tensor:
        """
        Backward pass.
        
        Shape pipeline:
            out_grad: (B, C)
            in_grad:  (B, C, H, W)
        """
        B, C, H, W = self.get_ctx()['shape']
        
        # Broadcast gradient average 1/(H * W) to all spatial positions
        in_grad = out_grad[:, :, None, None] * (1.0 / (H * W))
        in_grad = in_grad.expand(B, C, H, W)
        return in_grad
    


# End of pooling.py