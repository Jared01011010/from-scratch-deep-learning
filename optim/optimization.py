"""
Optimizers operating on core.Parameter objects (e.g., SGD, momentum, weight decay).

Design:
- Part of a from-scratch deep learning framework with explicit gradient propagation.
- Updates param.data in-place using param.grad buffers.

Public API:
- Exported symbols are listed in __all__.
"""

from __future__ import annotations

import torch
from typing import Iterator

from core.parameter import Parameter

__all__ = [
    "SGD",
    "Adam",
    "AdamW"
]



class Optimizer:
    """
    Base class for optimizers.
    """
    def __init__(self):
        super().__init__()

    def zero_grad(self):
        for param in self.params:
            param.zero_grad()

    def set_lr(self, lr):
        self.lr = lr



class SGD(Optimizer):
    """
    Implements Stochastic Gradient Descent (SGD).
    
    Supports optional momentum and weight decay (L2 regularization).
    """
    def __init__(self, parameters: Iterator[Parameter], lr: float = 0.01, 
                 momentum: float = 0.0, weight_decay: float = 0.0):
        super().__init__()
        """
        Args:
            parameters (Iterator): Model parameters.
            lr (float): Learning rate.
            momentum (float): Momentum factor (0.0 for vanilla SGD).
            weight_decay (float): L2 penalty coefficient.
        """
        self.params = list(parameters)
        self.lr = lr
        self.momentum = momentum
        self.w_d = weight_decay
        self.momentum_buffers = {}


    def step(self):
        """
        Performs a single optimization step.
        """
        for param in self.params:
            grad = param.grad

            # Apply weight decay directly to gradient
            if self.w_d > 0:
                grad = grad + self.w_d * param.data

            # Apply momentum
            if self.momentum != 0:
                pid = id(param)
                buf = self.momentum_buffers.setdefault(pid, torch.zeros_like(param.data))
                buf.mul_(self.momentum).add_(grad)
                grad = buf

            # In-place parameter update
            param.data.add_(grad, alpha=-self.lr)



class Adam(Optimizer):
    """
    Implements Adaptive Moment Estimation (Adam).
    
    Computes individual adaptive learning rates using first
    and second momentum stimates.
    """
    def __init__(self, parameters: Iterator[Parameter], lr: float = 0.001, 
                 betas: tuple = (0.9, 0.999), weight_decay: float = 0.0, eps: float = 1e-8):  
        super().__init__()
        """
        Args:
            parameters (Iterator): Model parameters.
            lr (float): Learning rate.
            betas (tuple): Coefficients used for computing running averages of gradients.
            weight_decay (float): L2 penalty.
            eps (float): Epsilon for numerical stability.
        """
        self.params = list(parameters)
        self.lr = lr
        self.b1, self.b2 = betas
        self.w_d = weight_decay
        self.eps = eps

        self.t = 0
        self.momentum_buffers = {}
        self.velocity_buffers = {}


    def step(self):
        """
        Performs a single optimization step.
        """
        self.t += 1

        for param in self.params:
            grad = param.grad

            # Apply weight decay directly to gradient
            if self.w_d != 0:
                grad = grad + self.w_d * param.data

            pid = id(param)

            m = self.momentum_buffers.setdefault(pid, torch.zeros_like(param.data))
            v = self.velocity_buffers.setdefault(pid, torch.zeros_like(param.data))

            # Update first and second moment stimate
            m.mul_(self.b1).add_(grad, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(grad, grad, value=1 - self.b2)

            # Compute bias-corrected learning rate
            bias_correction1 = 1 - self.b1 ** self.t
            bias_correction2 = 1 - self.b2 ** self.t
            step_size = self.lr * (bias_correction2 ** 0.5) / bias_correction1

            # In-place parameter update
            denom = v.sqrt().add_(self.eps)
            param.data.addcdiv_(m, denom, value=-step_size)


class AdamW(Adam):
    """
    Implements AdamW (Adam with decoupled Weight Decay).
    
    Applies weight decay directly to the weights rather that incorporating in to the gradients.
    """
    def step(self):
        """
        Performs a single optimization step.
        """
        self.t += 1

        for param in self.params:
            grad = param.grad
            
            pid = id(param)

            m = self.momentum_buffers.setdefault(pid, torch.zeros_like(param.data))
            v = self.velocity_buffers.setdefault(pid, torch.zeros_like(param.data))

            # Update first and second moment stimate
            m.mul_(self.b1).add_(grad, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(grad, grad, value=1-self.b2)

            # Compute bias-corrected learning rate 
            bias_correction1 = 1 - self.b1 ** self.t
            bias_correction2 = 1 - self.b2 ** self.t
            step_size = self.lr * (bias_correction2 ** 0.5) / bias_correction1

            # Apply Weight Decay (decoupled from gradient adaptation)
            if self.w_d != 0:
                param.data.mul_(1 - self.lr * self.w_d)

            # In-place paramete update
            denom = v.sqrt().add_(self.eps)
            param.data.addcdiv_(m, denom, value=-step_size)



# End of optimization.py