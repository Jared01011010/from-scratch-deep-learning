"""
LSTM cells and layers with explicit forward/backward passes.

Design:
- Part of a from-scratch deep learning framework with explicit gradient propagation.
- Implements gating mechanics and backprop through time manually.

Public API:
- Exported symbols are listed in __all__.
"""

from __future__ import annotations

import torch
from torch import Tensor
from typing import Tuple

from core.module import Module
from nn.linear import Linear
from nn.normalization import LayerNorm, Dropout
from nn.activation import Tanh, Sigmoid

__all__ = [
    "LSTMCell",
    "LSTMLayers",
    "LSTM"
]



class LSTMCell(Module):
    """
    A single Long Short-Term Memory (LSTM) cell.
    """
    def __init__(self, in_dim: int, hidden_dim: int, use_bias: bool, use_layer_norm: bool):
        """
        Args:
            in_dim (int): Input feature size.
            hidden_dim (int): Hidden/Cell state size.
            use_bias (bool): If True, adds learnable bias.
            use_layer_norm (bool): If True, applies LayerNorm to the gates.
        """
        super().__init__()
        self.in_dim = in_dim
        self.h_dim = hidden_dim
        self.use_ln = use_layer_norm

        # Project input + hidden into 4 * hidden for the 4 gates
        self.W = self.reg_module('Linear()', Linear(in_dim + hidden_dim, 4 * hidden_dim, use_bias))
        if use_bias:
            torch.nn.init.ones_(self.W.bias.data[:hidden_dim])
            
        self.sig = self.reg_module('Sigmoid()', Sigmoid())
        self.tanh = self.reg_module('Tanh()', Tanh())

        if use_layer_norm:
            self.LN = self.reg_module('LayerNorm()', LayerNorm(4 * hidden_dim))


    def forward(self, x: Tensor, h_prev: Tensor, c_prev: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Forward pass.
        
        Shape pipeline:
            x:     (B, D)
            h_prev: (B, H)
            c_prev: (B, H)
            pre:    (B, 4 * H)
            h_next: (B, H)
            c_next: (B, H)
        """
        # 1. Projection
        xh = torch.cat((x, h_prev), dim=1)
        pre = self.W(xh)

        if self.use_ln:
            pre = self.LN(pre)

        # 2. Gate Splitting
        # F: Forget, I: Input, O: Output, G: Cell gate
        f_pre, i_pre, o_pre, g_pre = pre.split(self.h_dim, dim=1)

        F = self.sig(f_pre)
        I = self.sig(i_pre)
        O = self.sig(o_pre)
        G = self.tanh(g_pre)
  
        # 3. State updates
        c_next = F * c_prev + I * G
        c_act = self.tanh(c_next)
        h_next = O * c_act
        
        self.save_ctx({
            'FIOG': [F, I, O, G],
            'c_prev': c_prev,
            'c_act': c_act
        })
        return h_next, c_next
    

    def backward(self, h_next_grad: Tensor, c_next_grad: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Backward pass.
        
        Shapes:
            h_next_grad: (B, H)
            c_next_grad: (B, H)
            in_grad:     (B, D)
            h_prev_grad: (B, H)
            c_prev_grad: (B, H)
        """
        ctx = self.get_ctx()
        F, I, O, G = ctx['FIOG']
        c_prev = ctx['c_prev']
        c_act = ctx['c_act']

        # Gradient flow through h_next
        O_grad = h_next_grad * c_act
        c_act_grad = h_next_grad * O

        # Gradient flow through tanh(c_next)
        c_from_h_grad = self.tanh.backward(c_act_grad)

        # Combine gradients arriving at cell state
        c_total_grad = c_from_h_grad + c_next_grad

        # Gradients for the four gates
        F_grad = c_total_grad * c_prev
        I_grad = c_total_grad * G
        G_grad = c_total_grad * I
        c_prev_grad = c_total_grad * F

        g_pre_grad = self.tanh.backward(G_grad)
        o_pre_grad = self.sig.backward(O_grad)
        i_pre_grad = self.sig.backward(I_grad)
        f_pre_grad = self.sig.backward(F_grad)

        # Re-concatenate gradients
        pre_grad = torch.cat((f_pre_grad, i_pre_grad, o_pre_grad, g_pre_grad), dim=1)
        if self.use_ln: 
            pre_grad = self.LN.backward(pre_grad)

        xh_grad = self.W.backward(pre_grad)
        in_grad, h_prev_grad = xh_grad.split((self.in_dim, self.h_dim), dim=1)
        return in_grad, h_prev_grad, c_prev_grad



class LSTMLayers(Module):
    """
    A stack of LSTM cells for a single time step.
    """
    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int, 
                dropout_rate: float, use_bias: bool, use_layer_norm: bool):
        """
        Args:
            in_dim (int): Input feature size.
            hidden_dim (int): Hidden/Cell feature size.
            num_layers (int): Number of stacked layers.
            dropout_rate (float): Dropout probability between layers.
            use_bias (bool): If True, adds bias.
            use_layer_norm (bool): If True, applies LayerNorm inside cells.
        """
        super().__init__()
        self.drop_rate = dropout_rate
        self.num_layers = num_layers

        self.cells = []
        for i in range(num_layers):
            cell = self.reg_module(f'Cell[{i}]', LSTMCell(
                in_dim=(in_dim if i == 0 else hidden_dim), 
                hidden_dim=hidden_dim,
                use_bias=use_bias,
                use_layer_norm=use_layer_norm
            ))
            self.cells.append(cell)

        if dropout_rate > 0.0:
            self.drop = self.reg_module('Dropout()', Dropout(dropout_rate))


    def forward(self, x: Tensor, h_prev: Tensor, c_prev: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Forward pass.
        
        Shapes:
            x:      (B, D)
            h_prev: (B, T, H)
            c_prev: (B, T, H)
            h_next: (B, T, H)
            c_next: (B, T, H)
        """
        h_next, c_next = [], []

        current_input = x
        for i in range(self.num_layers):
            # Extract current state/cell for the current layer
            current_h_prev = h_prev[:, i, :]
            current_c_prev = c_prev[:, i, :] 

            cell = self.cells[i]
            current_h_out, curent_c_out = cell(current_input, current_h_prev, current_c_prev)

            if self.drop_rate > 0.0 and i < self.num_layers - 1:
                current_h_out = self.drop(current_h_out)

            # Stack next states
            h_next.append(current_h_out)
            c_next.append(curent_c_out)

            # Output of this layer becomes input to the next
            current_input = current_h_out

        h_next = torch.stack(h_next, dim=1)
        c_next = torch.stack(c_next, dim=1)
        return h_next, c_next
    

    def backward(self, out_grad: Tensor, h_next_grad: Tensor, c_next_grad: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Backward pass.
        
        Shapes:
            out_grad:    (B, H)
            h_next_grad: (B, T, H)
            c_next_grad: (B, T, H)
            in_grad:     (B, D)
            h_prev_grad: (B, T, H)
            c_prev_grad: (B, T, H)
        """
        h_prev_grad, c_prev_grad = [], []
        
        current_out_grad = out_grad

        # Backpropagate through layers from top to bottom
        for i in reversed(range(self.num_layers)):

            current_h_next_grad = h_next_grad[:, i, :]
            current_c_next_grad = c_next_grad[:, i, :]

            # Combine gradients from above (vertical) and future (horizontal)
            total_h_grad = current_out_grad + current_h_next_grad

            if self.drop_rate > 0.0 and i < self.num_layers - 1:
                total_h_grad = self.drop.backward(total_h_grad)

            cell = self.cells[i]
            current_in_grad, current_h_prev_grad, current_c_prev_grad = cell.backward(total_h_grad, current_c_next_grad)

            h_prev_grad.append(current_h_prev_grad)
            c_prev_grad.append(current_c_prev_grad)

            # Input grad of this layer becomes output grad for the layer below
            current_out_grad = current_in_grad

        # Reverse list to match layer order (bottom-up)
        h_prev_grad = torch.stack(h_prev_grad[::-1], dim=1)
        c_prev_grad = torch.stack(c_prev_grad[::-1], dim=1)
        return current_in_grad, h_prev_grad, c_prev_grad
    


class LSTM(Module):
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
        self.layers = self.reg_module('LSTMLayers()', LSTMLayers(
            in_dim,
            hidden_dim,
            num_layers,
            dropout_rate,
            use_bias,
            use_layer_norm
        ))


    def forward(self, x: Tensor, h_prev: Tensor, c_prev: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """
        Forward pass.
        
        Shape pipeline:
            x:      (B, T, D)
            h_prev: (B, T, H)
            c_prev: (B, T, H)
            out:    (B, T, H)    (Top layer outputs for all steps)
            h_next: (B, T, H)
            c_next: (B, T, H)
        """
        B, T, D = x.shape

        out = []

        current_h_prev = h_prev
        current_c_prev = c_prev
        for t in range(T):
            current_x = x[:, t, :]
            
            # The output of the LSTM at this step is the top layer's state
            h_next, c_next = self.layers(current_x, current_h_prev, current_c_prev)
            out.append(h_next[:, -1, :])

            current_h_prev = h_next
            current_c_prev = c_next

        out = torch.stack(out, dim=1)
        return out, h_next, c_next
    

    def backward(self, out_grad: Tensor, h_next_grad: Tensor, c_next_grad: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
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
        current_c_next_grad = c_next_grad
        for t in reversed(range(T)):
            current_out_grad = out_grad[:, t, :]

            current_in_grad, h_prev_grad, c_prev_grad = self.layers.backward(
                current_out_grad, current_h_next_grad, current_c_next_grad
            )
            in_grad.append(current_in_grad)

            current_h_next_grad = h_prev_grad
            current_c_next_grad = c_prev_grad

        in_grad = torch.stack(in_grad[::-1], dim=1)
        return in_grad, h_prev_grad, c_prev_grad
    


# End of lstm.py