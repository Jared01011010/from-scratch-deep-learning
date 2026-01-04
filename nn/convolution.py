"""
Convolutional layers with explicit forward/backward passes (e.g., im2col-based Conv2D).

Design:
- Part of a from-scratch deep learning framework with explicit gradient propagation.
- Uses torch.Tensor ops for numerical kernels, but gradients are computed manually.

Public API:
- Exported symbols are listed in __all__.
"""

from __future__ import annotations

import torch
from torch import Tensor
import torch.nn.functional as F

from core.module import Module
from optim.initialization import initialize

__all__ = ["Conv2D"]



class Conv2D(Module):
    """
    Applies a 2D convolution using the im2col technique.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, 
                 padding: int = 0, use_bias: bool = True, variant: str = 'he'):
        """
        Args:
            in_channels (int): Number of channels in the input (C_in).
            out_channels (int): Number of channels produced by the convolution (C_out).
            kernel_size (int): Size of the convolving kernel (K).
            stride (int): Stride for the convolution.
            padding (int): Zero-padding added to both sides of the input.
            use_bias (bool): If true, adds a learnable bias to the output.
            variant (str): Weight initialization strategy.
        """
        super().__init__()
        self.C_out = out_channels
        self.K = kernel_size
        self.stride = stride
        self.pad = padding
        self.use_bias = use_bias

        std = initialize(in_channels * kernel_size * kernel_size, out_channels, variant)
        self.weight = self.reg_param(
            'w', torch.randn(out_channels, in_channels, kernel_size, kernel_size) * std
        )

        if use_bias:
            self.bias = self.reg_param('b', torch.zeros(out_channels))


    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Shape pipeline:
            x:      (B, C_in, H_in, W_in)
            cols:   (B, D, L)    where D = C_in * K * K
            out:    (B, C_out, L)    where L = H_out * W_out
            return: (B, C_out, H_out, W_out)
        """
        B, C_in, H_in, W_in = x.shape

        # Unfold (im2col): extract sliding K x K patches into columns
        cols = F.unfold(
            x, 
            kernel_size=self.K, 
            padding=self.pad, 
            stride=self.stride
        )

        # Flatten weights (C_out, D)
        w_flat = self.weight.data.reshape(self.C_out, -1)

        # Convolution as matrix multiplication
        # out[b] = w_flat @ cols[b]
        out = torch.einsum('cd,bdl->bcl', w_flat, cols)

        if self.use_bias:
            out.add_(self.bias.data.view(1, -1, 1))

        # Compute output spatial dimensions.
        H_out = (H_in + 2 * self.pad - self.K) // self.stride + 1
        W_out = (W_in + 2 * self.pad - self.K) // self.stride + 1

        # Restore spatial layout.
        out = out.reshape(B, self.C_out, H_out, W_out)

        self.save_ctx({'cols':cols, 'shape': (H_in, W_in)})
        return out


    def backward(self, out_grad: Tensor) -> Tensor:
        """
        Backward pass.

        Shape pipeline:
            out_grad: (B, C_out, H_out, W_out)
            cols_grad: (B, D, L)
            in_grad: (B, C_in, H_in, W_in)
        """
        ctx = self.get_ctx()
        cols = ctx['cols']
        H_in, W_in = ctx['shape']

        B, C_out, H_out, W_out = out_grad.shape

        # Flatten out_grad (B, C_out, L)
        out_grad_flat = out_grad.reshape(B, C_out, H_out * W_out)

        # Weight gradient (shared across batch/spatial positions).
        # weight_grad[b] = out_grad_flat[b] @ cols[b].T  -> sum_b weight_grad[b]
        w_grad = torch.einsum('bcl,bdl->cd', out_grad_flat, cols)
        self.weight.grad.add_(w_grad.reshape_as(self.weight.data))

        # Bias gradient
        # Sum gradient over batch and spatial dimensions.
        if self.use_bias:
            bias_grad = out_grad_flat.sum(dim=(0, 2))
            self.bias.grad.add_(bias_grad)

        # Flatten weight (C_out, D)
        w_flat = self.weight.data.reshape(C_out, -1)

        # Columns gradient
        # cols_grad[b] = w_flat.T @ out_grad_flat[b]
        cols_grad = torch.einsum('cd,bcl->bdl', w_flat, out_grad_flat)

        # Fold columns back into the input shape
        in_grad = F.fold(
            cols_grad,
            output_size=(H_in, W_in),
            kernel_size=self.K,
            padding=self.pad,
            stride=self.stride
        )
        return in_grad
    


# End of convolution.py