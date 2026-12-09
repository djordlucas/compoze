# 1. What is MLX?

> **In this chapter:** What MLX is, the four ideas behind it, and why it's a good framework for learning machine learning.
MLX is a NumPy-like array framework developed by Apple Research, optimized for Apple Silicon (M1/M2/M3/M4). Its key ideas:

- **Lazy evaluation**: operations build a computation graph and only compute when you ask for a result.
- **Unified memory**: CPU and GPU share the same memory pool — no expensive copies between host and device.
- **Familiar API**: if you know NumPy, you already know most of MLX.
- **Automatic differentiation**: `mx.grad` computes gradients for you.

**Why MLX for learning ML?** Because it runs natively and fast on a Mac, with an API close enough to NumPy/PyTorch that concepts transfer directly, yet small enough that you can read and understand every piece.

---

[Next: Prerequisites and Setup →](02-prerequisites-and-setup.md)
