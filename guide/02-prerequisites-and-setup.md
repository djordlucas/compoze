# 2. Prerequisites and Setup

> **In this chapter:** What you need before starting, and how to install and verify MLX in a virtual environment.
**You need:** a Mac with Apple Silicon, Python 3.9+, and basic Python + NumPy familiarity.

```bash
# Create a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate

pip install mlx
```

Check it works:

```python
import mlx.core as mx
print(mx.array([1, 2, 3]) + 1)  # array([2, 3, 4], dtype=int32)
```

All examples in this guide are complete, runnable Python scripts — save them as `.py` files and run with `python file.py`.

---

[← Previous: What is MLX?](01-what-is-mlx.md) | [Next: Core Concepts →](03-core-concepts.md)
