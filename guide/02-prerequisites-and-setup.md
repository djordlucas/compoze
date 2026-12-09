# 2. Prerequisites and Setup

> **In this chapter:** What you need before starting, and how to install and verify MLX in a virtual environment.
**You need:** a Mac with Apple Silicon, Python 3.9+, and basic Python + NumPy familiarity. Check your Python version first:

```bash
python3 --version   # needs 3.9 or newer
```

```bash
# Create a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate

pip install mlx
```

Check it works, and confirm which device MLX will use:

```python
import mlx.core as mx
print(mx.array([1, 2, 3]) + 1)  # array([2, 3, 4], dtype=int32)
print(mx.default_device())      # Device(gpu, 0) on Apple Silicon
```

If `default_device()` doesn't print `gpu`, you're not running on Apple Silicon (or MLX was installed for CPU) — the examples still run, just slower.

All examples in this guide are complete, runnable Python scripts — save them as `.py` files and run with `python file.py`.

**Key points:** Mac + Apple Silicon, Python 3.9+, `pip install mlx` in a venv; verify with `mx.default_device()`.

---

[← Previous: What is MLX?](01-what-is-mlx.md) | [Next: Core Concepts →](03-core-concepts.md)
