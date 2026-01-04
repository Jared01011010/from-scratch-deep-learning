"""
Vanilla RNN cells and layers with explicit forward/backward passes.

Design:
- Part of a from-scratch deep learning framework with explicit gradient propagation.
- Supports sequence processing with manual backprop through time.

Public API:
- Exported symbols are listed in __all__.
"""

from __future__ import annotations

import torch
from torch import Tensor

from core.module import Module
from nn.linear import Linear
from nn.normalization import LayerNorm, Dropout
from nn.activation import Tanh

__all__ = [
    "RNNCell",
    "RNNLayers",
    "RNN"
]



class RNNCell(Module):
    """
    A single Elman RNN cell.
    """
    def __init__(self, in_dim: int, hidden_dim: int, use_bias: bool, use_layer_norm: bool):
        """
        Args:
            in_dim (int): Input feature size.
            hidden_dim (int):  Hidden state size.
            use_bias (bool): If True, adds a learnable bias.
            use_layer_norm (bool): If True, applies LayerNorm to the pre-activation.
        """
        super().__init__()
        self.in_dim = in_dim
        self.h_dim = hidden_dim
        self.use_ln = use_layer_norm

        self.W = self.reg_module('Linear()', Linear(in_dim + hidden_dim, hidden_dim, use_bias))
        self.tanh = self.reg_module('Tanh()', Tanh())

        if use_layer_norm:
            self.LN = self.reg_module('LayerNorm()', LayerNorm(hidden_dim))


    def forward(self, x: Tensor, h_prev: Tensor) -> Tensor:
        """
        Forward pass:

        Shape pipeline:
            x:      (B, D)     where D = in_dim
            h_prev: (B, H)     where H = hidden_dim
            xh:     (B, D + H)
            out:    (B, H)
        """
        xh = torch.cat((x, h_prev), dim=1)
        z = self.W(xh)

        if self.use_ln:
            z = self.LN(z)

        h_next = self.tanh(z)
        return h_next


    def backward(self, h_next_grad: Tensor) -> Tensor:
        """
        Backward pass.
        
        Shape pipeline:
            h_next_grad: (B, H)
            in_grad:     (B, D)
            h_prev_grad: (B, H)
        """
        z_grad = self.tanh.backward(h_next_grad)

        if self.use_ln:
            z_grad = self.LN.backward(z_grad)

        xh_grad = self.W.backward(z_grad)

        # Split gradients back to input and hidden components
        in_grad, h_prev_grad = xh_grad.split((self.in_dim, self.h_dim), dim=1)
        return in_grad, h_prev_grad
    


class RNNLayers(Module):
    """
    A stack of RNN cells (Multi-layer RNN) for a single time step.
    """
    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int, 
                 dropout_rate: float, use_bias: bool, use_layer_norm: bool):
        """
        Args:
            in_dim (int): Input feature size.
            hidden_dim (int): Hidden state size.
            num_layers (int): Number of stacked RNN layers.
            dropout_rate (float): Dropout probability between layers.
            use_bias (bool): If True, adds bias.
            use_layer_norm (bool): If True, applies LayerNorm inside cells.
        """
        super().__init__()
        self.num_layers = num_layers
        self.drop_rate = dropout_rate

        self.cells = []
        for i in range(num_layers):
            cell = self.reg_module(f'RNNCell[{i}]', RNNCell(
                in_dim=(in_dim if i == 0 else hidden_dim),
                hidden_dim=hidden_dim,
                use_bias=use_bias,
                use_layer_norm=use_layer_norm
            ))
            self.cells.append(cell)

        self.drop = self.reg_module('Dropout()', Dropout(dropout_rate))


    def forward(self, x: Tensor, h_prev: Tensor) -> Tensor:
        """
        Forward pass.
        
        Shape pipeline:
            x:      (B, D)
            h_prev: (B, T, H)
            h_next: (B, T, H)
        """
        h_next = []

        current_input = x
        for i in range(self.num_layers):
            # Extract state for the current layer
            current_h_prev = h_prev[:, i, :]

            cell = self.cells[i]
            current_h_next = cell(current_input, current_h_prev)

            if self.drop_rate > 0.0 and i < self.num_layers - 1:
                current_h_next = self.drop(current_h_next) 

            # Stack next states
            h_next.append(current_h_next)
 
            # Output of this layer becomes input to the next
            current_input = current_h_next

        h_next = torch.stack(h_next, dim=1)
        return h_next
    

    def backward(self, out_grad: Tensor, h_next_grad: Tensor) -> Tensor:
        """
        Backward pass.
        
        Shape pipeline:
            out_grad:    (B, H)
            h_next_grad: (B, T, H)
            in_grad:     (B, D)
            h_prev_grad: (B, T, H)
        """
        h_prev_grad = []

        current_out_grad = out_grad

        # Backpropagate through layers from top to bottom
        for i in reversed(range(self.num_layers)):
            current_h_next_grad = h_next_grad[:, i, :]

            # Combine gradients from above (vertical) and next to (horizontal)
            total_h_next_grad = current_out_grad + current_h_next_grad

            if self.drop_rate > 0.0 and i < self.num_layers - 1:
                total_h_next_grad = self.drop.backward(total_h_next_grad)
               
            cell = self.cells[i]
            current_in_grad, current_h_prev_grad = cell.backward(total_h_next_grad)
            h_prev_grad.append(current_h_prev_grad)

            # Input grad of this layer becomes output grad for the layer below
            current_out_grad = current_in_grad
        
        # Reverse list to match layer order (bottom-up)
        h_prev_grad = torch.stack(h_prev_grad[::-1], dim=1)
        return current_in_grad, h_prev_grad
    


class RNN(Module):
    """
    A full multilayer RNN unrolled over a time sequence.
    """
    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int,
                 dropout_rate: float = 0.1, use_bias: bool = True, use_layer_norm: bool = False):
        """
        Args:
            in_dim (int): Input feature size.
            hidden_dim (int): Hidden state size.
            num_layers (int): Number of stacked RNN layers.
            dropout_rate (float): Dropout probability.
            use_bias (bool): If True, adds bias.
            use_layer_norm (bool): If True, applies LayerNorm.
        """
        super().__init__()
        self.layers = self.reg_module('RNNLayers()', RNNLayers(
            in_dim,
            hidden_dim,
            num_layers,
            dropout_rate,
            use_bias,
            use_layer_norm
        ))


    def forward(self, x: Tensor, h_prev: Tensor) -> Tensor:
        """
        Forward pass.
        
        Shape pipeline:
            x:      (B, T, D)
            h_prev: (B, T, H)
            out:    (B, T, H)    (Top layer outputs for all steps)
            h_next: (B, T, H)
        """
        B, T, D = x.shape

        out = []

        current_h_prev = h_prev
        for t in range(T):
            current_x = x[:, t, :]

            # The output of the RNN at this step is the top layer's state
            h_next = self.layers(current_x, current_h_prev)
            out.append(h_next[:, -1, :])

            current_h_prev = h_next

        out = torch.stack(out, dim=1)
        return out, h_next
    

    def backward(self, out_grad: Tensor, h_next_grad: Tensor) -> Tensor:
        """
        Backward pass (Back Propagation Through Time).
        
        Shape pipeline:
            out_grad:    (B, T, H)
            h_next_grad: (B, T, H)
            c_next_grad: (B, T, H)
            in_grad:     (B, T, D)
            h_prev_grad: (B, T, H)
            c_prev_grad: (B, T, H)
        """
        B, T, H = out_grad.shape

        in_grad = []

        current_h_next_grad = h_next_grad
        for t in reversed(range(T)):
            current_out_grad = out_grad[:, t, :]

            current_in_grad, h_prev_grad = self.layers.backward(current_out_grad, current_h_next_grad)
            in_grad.append(current_in_grad)

            current_h_next_grad = h_prev_grad

        in_grad = torch.stack(in_grad[::-1], dim=1)
        return in_grad, h_prev_grad
    


# End of rnn.py