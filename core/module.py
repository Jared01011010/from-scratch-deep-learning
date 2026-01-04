"""
Module base class and registry utilities.

Design:
- Part of a from-scratch deep learning framework with explicit forward/backward passes.
- Uses torch.Tensor as a numerical backend, but does not rely on torch.autograd.
- Provides parameter/buffer registration, module composition, train/eval mode, and state_dict I/O.

Public API:
- Exported symbols are listed in __all__.
"""

from __future__ import annotations

# Third-party imports
from torch import Tensor
from abc import ABC, abstractmethod
from typing import Dict, Iterator

# Local imports
from core.parameter import Parameter
from core.buffer import Buffer

__all__ = ["Module"]



class Module(ABC):
    """
    Base class for all neural network modules.
    
    Manages the registration of parameters, buffers, and sum-modules, as well as
    the context stack for backward pass gradient computations.
    """
    def __init__(self):
        self._params: Dict[str, Parameter] = {}
        self._buffers: Dict[str, Buffer] = {}
        self._modules: Dict[str, "Module"] = {}
        self.training = True
        self.ctx = []


    def reg_param(self, name: str, tensor: Tensor) -> Parameter:
        """
        Registers a learnable parameter (e.g., weights, biases).
        """
        self._params[name] = Parameter(tensor, name)
        return self._params[name]


    def reg_buffer(self, name: str, tensor: Tensor) -> Buffer:
        """
        Registers a non-learnable state tensor (e.g., running mean).
        """
        self._buffers[name] = Buffer(tensor, name)
        return self._buffers[name]


    def reg_module(self, name: str, module: "Module") -> "Module":
        """
        Registers a child module.
        """
        self._modules[name] = module
        return self._modules[name]


    def parameters(self, recurse: bool = True) -> Iterator[Parameter]:
        """
        Returns an iterator over module parameters.
        """
        for param in self._params.values():
            yield param
        if recurse:
            for module in self._modules.values():
                yield from module.parameters(recurse=True)


    def buffers(self, recurse: bool = True) -> Iterator[Buffer]:
        """
        Returns an iterator over module buffers.
        """
        for buffer in self._buffers.values():
            yield buffer
        if recurse:
            for module in self._modules.values():
                yield from module.buffers(recurse=True)


    def train(self, mode: bool = True):
        """
        Sets the mode to training (True) or evaluation (False).

        Recursevely applies to all sub-modules.
        """
        self.training = mode
        for module in self._modules.values():
            module.train(mode)
        return self


    def eval(self):
        """
        Sets the mode to evaluation.
        """
        self.train(False)
        return self
    

    def to(self, device, recurse: bool =True):
        """
        Moves parameters, buffers and gradients to the specified device.
        """
        for param in self._params.values():
            param.to(device)
        for buffer in self._buffers.values():
            buffer.to(device)
        if recurse:
            for module in self._modules.values():
                module.to(device)

        return self
    

    def save_ctx(self, ctx: Dict):
        """
        Pushes a context dictionary to the stack for the backward pass.
        
        Only saves context if the module is in training mode.
        """
        if self.training:
            self.ctx.append(ctx)


    def get_ctx(self):
        """
        Pops the most recent context dictionary from the stack.
        """
        return self.ctx.pop()
    

    def state_dict(self):
        """
        Returns a dictionary of parameters using recursive dot-notation.
        """
        state = {}

        for name, param in self._params.items():
            state[name] = param.data.clone()

        for name, buffer in self._buffers.items():
            state[name] = buffer.data.clone()

        for name, module in self._modules.items():
            child_state = module.state_dict()
            for child_key, child_value in child_state.items():
                state[f"{name}.{child_key}"] = child_value

        return state
    

    def load_state_dict(self, state_dict: Dict):
        """
        Loads parameters from a dictionary.
        """
        for name, param in self._params.items():
            if name in state_dict:
                param.data = state_dict[name]

        for name, buffer in self._buffers.items():
            if name in state_dict:
                buffer.data = state_dict[name]

        for name, module in self._modules.items():
            prefix = f"{name}."

            child_dict = {}
            for key, value in state_dict.items():
                if key.startswith(prefix):
                    no_prefix_key = key[len(prefix):]
                    child_dict[no_prefix_key] = value

            module.load_state_dict(child_dict)


    @abstractmethod
    def forward(self, *args, **kwargs):
        """
        Defines the computation performed at every call.
        """
        ...


    def __call__(self, *args, **kwds):
        return self.forward(*args, **kwds)



# End of module.py