"""
Learning rate schedulers for optimizers.

Design:
- Part of a from-scratch deep learning framework training utilities.
- Adjusts optimizer learning rate according to a schedule.

Public API:
- Exported symbols are listed in __all__.
"""

from __future__ import annotations

import math
from optim.optimization import Optimizer

__all__ = ["WarmupCosineAnnealing"]



class LRScheduler:
    def __init__(self):
        self.t = -1


class WarmupCosineAnnealing(LRScheduler):
    """
    Implements LInear Warmup followed by Cosine Annealing learning rate decay.
    
    The learning rate increases leanearly from `warmup_start_lr` to `base_lr`
    during the warmup phase, then decays to `lr_min` following a cosine curve.
    """
    def __init__(self, optimizer: Optimizer, lr_max: float, warmup_steps: int,
                 total_steps: int, lr_min: float = 0.0, lr_start: float = 0.0):
        """
        Args:
            optimizer (Optimizer): The optimizer whose learning rate will be updated.
            lr_min (float): Minimum learning rate at the end of training.
            lr_max (float): The peak learning rate after warmup.
            lr_start (float): Initial learning rate at step 0.
            warmup_steps (int): Number of steps for the linear warmup phase.
            total_steps (int): Total number of training steps.
        """
        super().__init__()
        self.optimizer = optimizer
        self.lr_min = lr_min
        self.lr_max = lr_max
        self.lr_start = lr_start
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps


    def step(self):
        """
        Updates the learning rate based on the current step `t`.
        Should be called after every batch update.
        """
        self.t += 1

        # End of training: keep LR at minimum
        if self.t >= self.total_steps:
            lr = self.lr_min
            self.optimizer.set_lr(lr)
            return lr
            
        # Warmup phase: Linear interpolation
        if self.t <= self.warmup_steps:
            alpha = self.t / self.warmup_steps
            lr = self.lr_start + alpha * (self.lr_max - self.lr_start)

        # Annealing phase: Cosine decay
        else:
            progress = (self.t - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            cosine = 0.5 * (1 + math.cos(math.pi * progress))
            lr = self.lr_min + cosine * (self.lr_max - self.lr_min)

        self.optimizer.set_lr(lr)
        return lr
    


# End of lr_scheduler.py