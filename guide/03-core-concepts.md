# 3. Core Concepts

> **In this chapter:** The three MLX primitives every example in this guide is built on: arrays, lazy evaluation, and devices.
## 3.1 Arrays

Everything in MLX starts with `mx.array`:

```python
import mlx.core as mx

a = mx.array([[1.0, 2.0], [3.0, 4.0]])  # 2x2 matrix
b = mx.array([10.0, 20.0])               # vector
print(a.shape)   # (2, 2)
print(a.dtype)   # float32
print(a @ b)     # matrix-vector product: array([50., 110.])
```

Common dtypes: `float32` (default), `float16`, `bfloat16`, `int32`, `bool`.

### 3.1.1 Everyday array operations

The ops you'll use constantly — all NumPy-like:

```python
a = mx.array([[1.0, 2.0], [3.0, 4.0]])
b = mx.array([10.0, 20.0])

print(a + b)            # broadcasting: (2,2) + (2,) -> (2,2)
print(a * 2)            # elementwise scalar multiply
print(a.T)              # transpose: (2,2)
print(a[0])             # indexing: first row -> array([1., 2.])
print(a.reshape(4))     # flatten: (2,2) -> (4,)
print(mx.sum(a))        # reductions: array(10., dtype=float32)
print(mx.mean(a, axis=0))  # per-column mean: array([2., 3.], dtype=float32)
```

**Broadcasting** is the rule that makes shapes work: when two shapes differ, MLX aligns them from the right and stretches size-1 dimensions, like NumPy. `a + b` works because `(2,)` broadcasts against the last axis of `(2, 2)`. If shapes can't broadcast, MLX raises an error — a very common source of bugs, so check `.shape` when something looks wrong.

## 3.2 Lazy Evaluation

MLX doesn't compute immediately — it builds a graph and evaluates on demand:

```python
x = mx.array([1.0, 2.0, 3.0])
y = x * 2
z = y + 1
print(z)        # only NOW does the computation happen
mx.eval(z)      # force evaluation explicitly
```

Conceptually, those three lines build a small graph, evaluated only at the end:

```
x ──► (*2) ──► y ──► (+1) ──► z ──► print/eval
        ▲___________________________┘   (z depends on both ops)
```

This lets MLX fuse and optimize operations before running them — e.g. `x * 2 + 1` can run as a single fused kernel instead of two passes over memory.

## 3.3 Devices

```python
mx.default_device()            # usually mx.gpu on Apple Silicon
mx.set_default_device(mx.cpu)  # arrays are created on the default device
mx.set_default_device(mx.gpu)
```

On Apple Silicon, the GPU is the default and shares memory with the CPU — you rarely need to touch this, but the switch is there for debugging.

**Key points:** `mx.array` + NumPy-style ops, lazy evaluation (graph runs on demand), GPU as default device with unified memory.

---

[← Previous: Prerequisites and Setup](02-prerequisites-and-setup.md) | [Next: Theory: The Math Behind ML →](04-theory-the-math-behind-ml.md)
