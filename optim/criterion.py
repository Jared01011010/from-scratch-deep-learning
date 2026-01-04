"""
Loss (criterion) functions with explicit forward/backward behavior.

Design:
- Part of a from-scratch deep learning framework with explicit gradient propagation.
- Produces gradients w.r.t. model outputs without torch.autograd.

Public API:
- Exported symbols are listed in __all__.
"""

from __future__ import annotations

import torch
from torch import Tensor

__all__ = [
    "CrossEntropyLoss",
    "BinaryCrossEntropyLoss"
]



class Loss:
    """
    Base class for loss functions.
    """
    def __init__(self):
        self.ctx = None

    def __call__(self, *args, **kwds):
        return self.forward(*args, **kwds)
    
    

class CrossEntropyLoss(Loss):
    """
    Computes the Cross Entropy loss between logits and integer targets.
    
    Combines LogSoftmax and Negatie Log Likelihood (NLL) in one numerical stable pass.
    """
    def __init__(self):
        super().__init__()


    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """
        Forward pass.
        
        Shape pipeline:
            logits:  (B, C)
            targets: (B)
            return:  (1)
        """
        B = logits.shape[0]

        # Numerical stability: shift logits by max to avoid overflow
        max_logits = torch.max(logits, dim=1, keepdim=True)[0]
        shifted_logits = logits - max_logits

        # log_softmax(x) = x - log(sum(exp(x)))
        log_sum_exp = torch.log(torch.sum(torch.exp(shifted_logits), dim=1, keepdim=True))
        log_probs = shifted_logits - log_sum_exp

        # NLL: Select log probability of the correct class
        loss = -log_probs[range(B), targets].mean()

        self.ctx = [log_probs, targets]
        return loss
    
    
    def backward(self) -> Tensor:
        """
        Backward pass.
        
        Shape pipeline:
            return: (B, C)   (Gredient w.r.t logits)"""
        log_probs, targets = self.ctx
        B = targets.shape[0]

        in_grad = torch.exp(log_probs)
        in_grad[range(B), targets] -= 1
        in_grad /= B
        return in_grad



class BinaryCrossEntropyLoss(Loss):
    """
    Computes Binary Cross Entropy Loss between logits and targets
    
    Implements the stable 'BCEWithLogits' formulation to prevent numerical overflow.
    """
    def __init__(self):
        super().__init__()


    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """
        Forward pass.
        
        Shape pipeline:
            logits:  (B, C)
            targets: (B)
            return:  (1)
        """
        # Stable BCE formulation using the log-sum-exp trick:
        # loss = max(x, 0) - x * y + log(1 + exp(-|x|))
        max_val = torch.clamp(logits, min=0)
        log_1p_exp_pos = torch.log1p(torch.exp(-torch.abs(logits)))

        loss = (max_val - logits * targets + log_1p_exp_pos).mean()

        self.ctx = [logits, targets]
        return loss


    def backward(self) -> Tensor:
        """
        Backward pass.
        
        Shape pipeline:
            return: (B, C)   (Gradient w.r.t logits)
        """
        logits, targets = self.ctx
        B = logits.shape[0]

        in_grad = (torch.sigmoid(logits) - targets)
        in_grad /= B
        return in_grad
    


# End of criterion.py