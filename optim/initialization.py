"""
Weight initialization strategies (e.g., He, Xavier, etc.).

Design:
- Part of a from-scratch deep learning framework utilities.
- Provides deterministic, reusable initialization helpers for modules.
"""

from __future__ import annotations

import math


def initialize(fan_in: int, fan_out: int, variant: str):
    """
    Calculates the standard deviation for weight initialization.
    
    Supports LeCun, Xavier (Glorot), and He (Kaiming) initization schemes
    """
    """
    Args:
        fan_in (int): Number of input units.
        fan_out (int): Number of output units.
        variant (str): Initialization strategy (e.g. 'lecun').
    """
    variant = variant.lower()

    if variant == 'lecun':
        # Efficient Backpropation
        std = math.sqrt(1.0 / fan_in)
    elif variant == 'xavier':
        # Best for symmetric activation functions like Tanh and Sigmoid
        std = math.sqrt(2.0 / (fan_in + fan_out))
    elif variant == 'he':
        # Best for ReLU and its variants
        std = math.sqrt(2.0 / fan_in)
    else:
        raise ValueError(f'Unknown mode: {variant}')
    
    return std


# End of initialization.py