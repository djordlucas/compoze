# 1. What is MLX?

> **In this chapter:** What MLX is, the five ideas behind it, and why it's a good framework for learning machine learning.

MLX is a NumPy-like array framework developed by Apple Research ([Hannun et al., 2023](https://arxiv.org/abs/2402.12226)), optimized for Apple Silicon (M1–M5). Its key ideas:

- **Lazy evaluation**: operations build a computation graph and only compute when you ask for a result.
- **Dynamic graphs**: shapes can change between calls without recompilation — debugging stays simple and print-based.
- **Unified memory**: CPU and GPU share the same memory pool — no expensive copies between host and device.
- **Familiar API**: if you know NumPy, you already know most of MLX.
- **Composable transformations**: `mx.grad` (autograd), `mx.vmap` (vectorization), and `mx.compile` (graph optimization) compose freely.

**Why MLX for learning ML?** Because it runs natively and fast on a Mac, with an API close enough to NumPy/PyTorch that concepts transfer directly, yet small enough that you can read and understand every piece. [Chapter 3](03-core-concepts.md) shows the primitives in code, and [chapter 4](04-theory-the-math-behind-ml.md) covers the math you'll need.

**Key points:** MLX = NumPy-like arrays on Apple Silicon with lazy evaluation, dynamic graphs, unified memory, and autograd — ideal for learning ML because the API transfers to NumPy/PyTorch.

---

[Next: Prerequisites and Setup →](02-prerequisites-and-setup.md)
