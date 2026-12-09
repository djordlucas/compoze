# 2. Prerequisites and Setup

> **In this chapter:** What you need before starting, and how to install and verify MLX in a virtual environment.

**You need:** Python 3.9+ and basic Python + NumPy familiarity. The best experience is a Mac with Apple Silicon (M1–M5) running macOS 14+, but MLX also runs elsewhere — see the install options below. Check your Python version first:

```bash
python3 --version   # needs 3.9 or newer
```

```bash
# Create a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate

# macOS (Apple Silicon, the recommended setup — Metal GPU backend):
pip install mlx

# Linux with an NVIDIA GPU (CUDA backend):
#   pip install "mlx[cuda]"
# Linux CPU-only:
#   pip install "mlx[cpu]"
```

Check it works, and confirm which device MLX will use:

```python
import mlx.core as mx
print(mx.array([1, 2, 3]) + 1)  # array([2, 3, 4], dtype=int32)
print(mx.default_device())      # Device(gpu, 0) on Apple Silicon
```

If `default_device()` doesn't print `gpu`, you're on the CPU backend (e.g. `mlx[cpu]` on Linux) — the examples still run, just slower. On Apple Silicon with `pip install mlx` you get the Metal GPU automatically.

All examples in this guide are complete, runnable Python scripts — save them as `.py` files and run with `python file.py`.

**Key points:** Python 3.9+; `pip install mlx` on macOS (Metal GPU), `mlx[cuda]`/`mlx[cpu]` on Linux; verify with `mx.default_device()`.

---

[← Previous: What is MLX?](01-what-is-mlx.md) | [Next: Core Concepts →](03-core-concepts.md)
