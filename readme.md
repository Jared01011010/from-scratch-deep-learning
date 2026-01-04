# From-Scratch Deep Learning Framework (Python)

## Overview

This repository contains a **from-scratch deep learning framework-like** implemented in Python, designed to closely mirror the conceptual structure of modern libraries such as PyTorch, while explicitly **avoiding automatic differentiation**.

All forward and backward passes are implemented manually, with explicit gradient flow, parameter and module registration, and optimizer logic. The primary goal of this project is **deep understanding, transparency, and research-level correctness**, rather than raw performance.

This framework is intended as:

- A **learning and research tool**
- A **portfolio project**
- A foundation for experimenting with neural network internals at a low level

---

## Core Design

### 1. Explicit Autograd

- Every module implements:
  - `forward(...)`
  - `backward(...)`
- Gradients are propagated manually.
- Context required for backpropagation is stored explicitly during the forward pass.
- There is **no automatic differentiation engine**.

This design enforces a full understanding of:

- Chain rule application
- Tensor shape transformations
- Reduction semantics
- Numerical stability concerns

---

### 2. PyTorch-Inspired, Internally Independent

While the framework uses `torch.Tensor` as a numerical backend for efficiency and stability, **it does not rely on PyTorch autograd**.

**Similarities:**

- `Module` base class
- Parameter and buffer registration
- Recursive module composition
- `train()` / `eval()` modes
- `state_dict()` / `load_state_dict()`

**Differences:**

- Manual gradient storage and propagation
- Explicit backward methods
- No computational graph abstraction

---

### 3. Unified Module System

All components—layers, activations, normalizations, and even optimizers—are designed around a consistent abstraction.

Each module:

- Registers its own parameters, buffers and child modules
- Manages its own backward context
- Is composable within larger architectures

This allows:

- Nested model definitions
- Recursive parameter traversal
- Clean optimizer integration

---

## 4. High-Level Architecture

```text
core/
├── buffer.py        # Non-learnable state containers (e.g., running statistics)
├── module.py        # Base Module abstraction and module registry
├── parameter.py     # Learnable parameter wrapper with gradient storage
├── sequential.py    # Sequential container for chaining modules

nn/
├── activation.py       # Activation functions (ReLU, Tanh, GELU, etc.)
├── attention.py        # Attention mechanisms (e.g., scaled dot-product)
├── convolution.py      # Convolutional layers (e.g., Conv2D via im2col)
├── embedding.py        # Embedding layers
├── linear.py           # Fully connected (dense) layers
├── lstm.py             # LSTM cells and layers
├── normalization.py    # Normalization layers (LayerNorm, RMSNorm, etc.)
├── pooling.py          # Pooling layers (max, average, etc.)
├── rnn.py              # Vanilla RNN cells and layers

optim/
├── criterion.py         # Loss functions (e.g., Cross-Entropy)
├── grad_clipping.py     # Gradient clipping utilities
├── initialization.py    # Weight initialization strategies
├── lr_scheduler.py      # Learning rate schedulers
├── optimization.py      # Optimizers (SGD, momentum-based methods)

```

## 5. Why This Project Exists

This project was built to:

- Understand deep learning systems at first principles
- Demystify automatic differentiation
- Gain knowledge over:
  - Gradient flow
  - Numerical stability
  - Tensor algebra
  - Optimization dynamics
- Serve as a research portfolio artifact

Unlike high-level usage of existing frameworks, this codebase represents intentional re-implementation of the machinery itself.

It is **not designed for production use**, but rather for clarity, correctness, and extensibility.

This project is released under the MIT License.
