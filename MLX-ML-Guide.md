# Machine Learning on MLX: A Beginner's Guide

A hands-on guide to doing machine learning with [MLX](https://github.com/ml-explore/mlx), Apple's array framework designed for machine learning on Apple Silicon.

We focus on **small models** and **theory first** — you'll understand every piece before scaling up.

## Table of Contents

1. [What is MLX?](#1-what-is-mlx)
2. [Prerequisites and Setup](#2-prerequisites-and-setup)
3. [Core Concepts](#3-core-concepts)
4. [Theory: The Math Behind ML](#4-theory-the-math-behind-ml)
5. [Your First Model: Linear Regression](#5-your-first-model-in-mlx-linear-regression)
6. [Using `mlx.nn` Modules](#6-using-mlxnn-modules)
7. [The Training Loop](#7-the-training-loop)
8. [Logistic Regression for Classification](#8-logistic-regression-for-classification)
9. [Losses, Metrics, and Optimizers](#9-losses-metrics-and-optimizers)
10. [MLX Internals: Parameter Trees, Saving, Reproducibility](#10-mlx-internals-parameter-trees-saving-reproducibility)
11. [Common Pitfalls and Exercises](#11-common-pitfalls-and-exercises)
12. [Key Theory Takeaways](#12-key-theory-takeaways)
13. [Where to Go Next](#13-where-to-go-next)

---

## 1. What is MLX?

MLX is a NumPy-like array framework developed by Apple Research, optimized for Apple Silicon (M1/M2/M3/M4). Its key ideas:

- **Lazy evaluation**: operations build a computation graph and only compute when you ask for a result.
- **Unified memory**: CPU and GPU share the same memory pool — no expensive copies between host and device.
- **Familiar API**: if you know NumPy, you already know most of MLX.
- **Automatic differentiation**: `mx.grad` computes gradients for you.

**Why MLX for learning ML?** Because it runs natively and fast on a Mac, with an API close enough to NumPy/PyTorch that concepts transfer directly, yet small enough that you can read and understand every piece.

## 2. Prerequisites and Setup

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

## 3. Core Concepts

### 3.1 Arrays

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

### 3.2 Lazy Evaluation

MLX doesn't compute immediately — it builds a graph and evaluates on demand:

```python
x = mx.array([1.0, 2.0, 3.0])
y = x * 2
z = y + 1
print(z)        # only NOW does the computation happen
mx.eval(z)      # force evaluation explicitly
```

This lets MLX fuse and optimize operations before running them.

### 3.3 Devices

```python
mx.default_device()            # usually mx.gpu on Apple Silicon
x = mx.array([1.0], device=mx.cpu)  # place on CPU explicitly
```

On Apple Silicon, the GPU is the default and shares memory with the CPU.

## 4. Theory: The Math Behind ML

### 4.1 The Core Idea

Machine learning = **learning a function from data**. Formally:

- We have data `D = {(xᵢ, yᵢ)}` drawn from some unknown distribution.
- We pick a **model** `f(x; θ)` — a family of functions parameterized by θ (weights).
- We pick a **loss** `L(θ) = (1/n) Σ ℓ(f(xᵢ; θ), yᵢ)` measuring how wrong the model is on D.
- We **optimize**: find θ* that minimizes L. Usually there's no closed-form solution, so we use iterative gradient-based methods.

Everything else — neural nets, transformers, diffusion models — is a variation on this loop.

### 4.2 Linear Regression

Model: `ŷ = Xw + b` — predict a continuous value. With one feature this is just a line `ŷ = wx + b`, which makes it the perfect first model: you can plot it and *see* the learning happen.

Loss: **mean squared error** `L = (1/n) Σ (ŷᵢ - yᵢ)²`. MSE is convex in (w, b), so gradient descent is guaranteed to reach the global minimum.

### 4.3 Logistic Regression

Model: `ŷ = σ(Xw + b)` where σ(z) = 1/(1+e⁻ᶻ) is the sigmoid — predict a probability of class 1.

Loss: **binary cross-entropy** `L = -(1/n) Σ [yᵢ log ŷᵢ + (1-yᵢ) log(1-ŷᵢ)]`. Cross-entropy (rather than MSE) gives well-behaved gradients for probabilities.

### 4.4 Gradient Descent and Backpropagation

The workhorse of training. Update rule:

```
θ ← θ - η · ∇L(θ)
```

where η is the learning rate and ∇L is the gradient of the loss with respect to the parameters.

**How do we get ∇L?** By the **chain rule**, applied backwards through the computation graph — this is *backpropagation*. If `L` depends on `z`, which depends on `w`, then `∂L/∂w = (∂L/∂z)(∂z/∂w)`. Each operation in MLX knows its own local derivative, so autograd just multiplies these local derivatives backwards. You never write a gradient by hand; MLX's `mx.grad` does it.

### 4.5 Loss Landscapes, Underfitting and Overfitting

Picture L(θ) as a landscape over parameter space. Gradient descent rolls a ball downhill. For linear models the landscape is a simple bowl; for deep networks it's rugged with many local minima — but in high dimensions, most minima are nearly as good as the global one.

Two failure modes to recognize:

- **Underfitting** (high bias): the model is too simple to capture the pattern. Training loss stays high.
- **Overfitting** (high variance): the model memorizes noise. Training loss is low but **validation loss** is high.

The fix for overfitting: more data, simpler model, or regularization. Always evaluate on a held-out **validation set** the model never trained on.

## 5. Your First Model in MLX: Linear Regression

```python
import mlx.core as mx

# Synthetic data: y = 3x + 7 + noise
mx.random.seed(0)
n = 200
X = mx.random.normal((n, 1))
y = 3.0 * X + 7.0 + 0.1 * mx.random.normal((n, 1))

# Train/validation split (80/20) — always hold out data the model never sees
n_train = int(0.8 * n)
X_train, X_val = X[:n_train], X[n_train:]
y_train, y_val = y[:n_train], y[n_train:]

# Model parameters
w = mx.zeros((1, 1))
b = mx.zeros((1,))

def loss_fn(w, b, X, y):
    pred = X @ w + b
    return mx.mean((pred - y) ** 2)

lr = 0.1   # learning rate: how big a step we take downhill each iteration
for step in range(300):
    loss, (grad_w, grad_b) = mx.value_and_grad(loss_fn, argnums=(0, 1))(w, b, X_train, y_train)
    w = w - lr * grad_w
    b = b - lr * grad_b
    if step % 100 == 0:
        print(f"step {step}: train loss = {loss.item():.4f}")

# R² on the held-out validation set (1.0 = perfect predictions)
pred_val = X_val @ w + b
ss_res = mx.sum((y_val - pred_val) ** 2)
ss_tot = mx.sum((y_val - mx.mean(y_val)) ** 2)
r2 = 1 - ss_res / ss_tot
print(f"learned: y = {w.item():.3f}x + {b.item():.3f}  (true: 3x + 7)")
print(f"validation R² = {r2.item():.4f}")
```

**Reading the output:** the learned slope/intercept should be close to 3 and 7, and R² close to 1. If the loss diverges (prints `inf`/`nan`), your learning rate is too high — lower it. If it barely moves, raise it. This knob, η, is the single most important hyperparameter in training.

## 6. Using `mlx.nn` Modules

`mlx.nn` provides ready-made layers, like PyTorch's `nn`:

```python
import mlx.nn as nn

model = nn.Linear(in_dims=1, out_dims=1)  # y = xW + b, learnable W and b
print(model(mx.array([[2.0]])))            # forward pass
print(model.parameters())                  # {'weight': ..., 'bias': ...}
```

**How `nn.Module` works:** a `Module` is a container of arrays (parameters) and sub-modules. Calling `model(x)` runs `__call__`. `model.parameters()` returns all learnable arrays as a nested dict — this is what the optimizer updates and what autograd differentiates. `model.update(params)` swaps in new parameter values.

A small multi-layer perceptron (MLP):

```python
class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.layers = [
            nn.Linear(in_dim, hidden_dim),
            nn.Linear(hidden_dim, out_dim),
        ]

    def __call__(self, x):
        x = self.layers[0](x)
        x = nn.relu(x)          # activation function: introduces nonlinearity
        return self.layers[1](x)

model = MLP(1, 16, 1)
```

**Why an activation?** Stacked linear layers collapse into a single linear layer. Nonlinear activations like ReLU between layers are what give neural networks their expressive power.

### 6.1 A Complete MLP Example (nonlinear data)

```python
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

mx.random.seed(0)

# Nonlinear data: y = sin(2x) + noise  — a line can't fit this, an MLP can
n = 256
X = mx.random.uniform((n, 1)) * 6.0
y = mx.sin(2.0 * X) + 0.1 * mx.random.normal((n, 1))

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.Linear(1, 32)
        self.l2 = nn.Linear(32, 32)
        self.l3 = nn.Linear(32, 1)
    def __call__(self, x):
        x = nn.relu(self.l1(x))
        x = nn.relu(self.l2(x))
        return self.l3(x)

model = MLP()
optimizer = optim.Adam(learning_rate=0.01)

def loss_fn(model, X, y):
    return mx.mean((model(X) - y) ** 2)

loss_and_grad = nn.value_and_grad(model, loss_fn)

for step in range(1000):
    loss, grads = loss_and_grad(model, X, y)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), loss)
    if step % 200 == 0:
        print(f"step {step}: loss = {loss.item():.5f}")

print(f"final loss = {loss.item():.5f}  (started near ~1.0)")
```

### 6.2 Common Layers and Activations

| Layer / activation | Purpose |
|---|---|
| `nn.Linear` | Dense (fully connected) layer |
| `nn.Conv2d` | 2D convolution (images) |
| `nn.relu`, `nn.gelu`, `nn.sigmoid`, `nn.tanh` | Activations |
| `nn.LayerNorm`, `nn.Dropout` | Regularization / stabilization |
| `nn.Embedding` | Lookup table (for tokens) |
| `nn.Softmax` / `mx.softmax` | Probabilities |

## 7. The Training Loop

Every training run is the same skeleton: **forward → loss → gradients → update**. Here it is as a reusable function with mini-batching and a validation pass:

```python
import mlx.core as mx
import mlx.nn as nn

def train(model, X_train, y_train, X_val, y_val, loss_fn, optimizer,
          epochs=10, batch_size=32):
    loss_and_grad = nn.value_and_grad(model, loss_fn)
    n = X_train.shape[0]

    for epoch in range(epochs):
        # Shuffle and slice into mini-batches each epoch
        idx = mx.random.permutation(n)
        for i in range(0, n, batch_size):
            b = idx[i:i + batch_size]
            loss, grads = loss_and_grad(model, X_train[b], y_train[b])
            optimizer.update(model, grads)
            mx.eval(model.parameters(), loss)   # force the lazy graph to run

        # Validation pass (no gradients, no updates)
        val_loss = loss_fn(model, X_val, y_val)
        mx.eval(val_loss)
        print(f"epoch {epoch}: train batch loss {loss.item():.4f}, "
              f"val loss {val_loss.item():.4f}")
    return model
```

Usage:

```python
import mlx.optimizers as optim

optimizer = optim.SGD(learning_rate=0.1)
# or: optim.Adam(learning_rate=1e-3) — usually the better default
train(model, X_train, y_train, X_val, y_val, loss_fn, optimizer)
```

### 7.1 Why `mx.eval`?

MLX is lazy: nothing computes until you read a value (`.item()`, `print`) or call `mx.eval`. Inside the loop we call `mx.eval` so each iteration actually executes — otherwise the graph would grow unboundedly and nothing would train. A common bug is forgetting this and watching memory climb.

### 7.2 Speeding things up

- **`mx.compile(fn)`** traces and fuses a function into an optimized graph — often a big speedup for the training step:
  ```python
  step = mx.compile(lambda m, x, y: loss_and_grad(m, x, y))
  ```
- **Mixed precision**: use `bfloat16`/`float16` arrays for large models to halve memory and increase throughput.
- **Quantization**: `mlx.nn.quantize(model, bits=4)` shrinks a trained model ~8× for cheap local inference.

## 8. Logistic Regression for Classification

```python
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

mx.random.seed(42)

# Two Gaussian blobs in 2D
n = 200
X1 = mx.random.normal((n, 2)) + mx.array([2.0, 2.0])
X0 = mx.random.normal((n, 2)) + mx.array([-2.0, -2.0])
X = mx.concatenate([X1, X0])
y = mx.concatenate([mx.ones((n, 1)), mx.zeros((n, 1))])

# Train/val split
n_train = int(0.8 * len(X))
X_train, X_val = X[:n_train], X[n_train:]
y_train, y_val = y[:n_train], y[n_train:]

model = nn.Linear(2, 1)
optimizer = optim.Adam(learning_rate=0.05)

def loss_fn(model, X, y):
    logits = model(X)
    return mx.mean(nn.losses.binary_cross_entropy(logits, y))

loss_and_grad = nn.value_and_grad(model, loss_fn)

for step in range(500):
    loss, grads = loss_and_grad(model, X_train, y_train)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), loss)

# Evaluate on held-out data
probs = nn.sigmoid(model(X_val))
pred = (probs > 0.5).astype(mx.float32)
acc = mx.mean((pred == y_val).astype(mx.float32))
val_loss = loss_fn(model, X_val, y_val)
print(f"val loss {val_loss.item():.4f}, val accuracy {acc.item():.2%}")
```

**Interpretation:** a linear model draws a straight decision boundary (`w₁x₁ + w₂x₂ + b = 0`). For this blob data that's exactly right, so accuracy should be ~100%. When a straight line *can't* separate the data (e.g. XOR), you need a nonlinear model — which is the next chapter's MLP.

## 9. Losses, Metrics, and Optimizers

### 9.1 Losses (what we minimize)

| Loss | Formula (per example) | Use for |
|---|---|---|
| MSE | `(ŷ - y)²` | Regression |
| Binary cross-entropy | `-[y log ŷ + (1-y) log(1-ŷ)]` | Binary classification |
| Cross-entropy | `-log ŷ_{y}` (true class) | Multi-class classification |

In MLX: `nn.losses.mse_loss`, `nn.losses.binary_cross_entropy`, `nn.losses.cross_entropy` (takes logits). You can also write any loss yourself — it's just a function of predictions and targets that returns a scalar.

### 9.2 Metrics (what we actually care about)

The loss is a training signal; metrics measure real-world quality: **accuracy**, **precision/recall**, **R²**, **perplexity**... Always track a metric on the validation set, not just the loss.

### 9.3 Optimizers (how we descend)

All optimizers in `mlx.optimizers` implement `update(model, grads)`. The two you'll use most:

- **SGD**: `θ ← θ - η·∇L`. Simple, but noisy — the noise can actually help escape bad minima. Add **momentum** (`optim.SGD(learning_rate, momentum=0.9)`) to smooth the trajectory.
- **Adam**: keeps a running average of the gradient *and* its square, adapting the step size per-parameter. `optim.Adam(learning_rate=1e-3)` is the best default for most small models — it converges fast and is forgiving of the learning rate choice.

**Learning rate schedules:** decaying η over time (e.g. cosine decay) usually improves final loss. MLX has `optim.cosine_decay` and friends you can pass as the `learning_rate`.

**Weight decay** (L2 regularization): add `λ·||θ||²` to the loss, or use `optim.Adam(weight_decay=1e-4)`. Shrinks weights toward zero, fighting overfitting.

## 10. MLX Internals: Parameter Trees, Saving, Reproducibility

### 10.1 Parameters are a tree

`model.parameters()` returns a **nested dict** of arrays (a "pytree"). Utilities in `mlx.utils` manipulate it:

```python
from mlx.utils import tree_flatten, tree_unflatten

flat = tree_flatten(model.parameters())   # [(path, array), ...]
new_params = tree_unflatten([(path, arr * 2) for path, arr in flat])
model.update(new_params)
```

The optimizer and `nn.value_and_grad` work on this tree transparently — gradients come back with the same structure as the parameters.

### 10.2 Saving and loading weights

```python
# Save (safetensors format)
mx.save_safetensors("model.safetensors", model.parameters())

# Load into a fresh model of the same architecture
model = MLP()
model.load_weights("model.safetensors")
```

Always save after training — and save the *architecture config* (layer sizes) alongside, since weights alone don't tell you how to rebuild the model.

### 10.3 Reproducibility

Seed everything at the top of your script:

```python
mx.random.seed(42)
```

This makes `mx.random` draws deterministic, so your experiments are repeatable.

## 11. Common Pitfalls and Exercises

### 11.1 Pitfalls

| Symptom | Likely cause | Fix |
|---|---|---|
| Loss is `nan`/`inf` | Learning rate too high, or exploding gradients | Lower η; add gradient clipping (`mx.clip` / `optim.clip_grad`) |
| Loss doesn't decrease | Forgot `mx.eval`, wrong gradient, lr too small | Check the loop actually runs; verify grads are nonzero |
| Train loss low, val loss high | Overfitting | More data, smaller model, dropout, weight decay |
| Model trains on GPU but is slow | Large graph not fused | Wrap the step in `mx.compile` |
| Results differ between runs | Unseeded randomness | `mx.random.seed(...)` at the top |

### 11.2 Exercises

1. **Linear regression**: change the true function to `y = -2x + 1` and rerun chapter 5. Does it still converge? What if you set `lr = 10`?
2. **MLP capacity**: in chapter 6.1, shrink the hidden size from 32 to 2. Watch the loss — this is underfitting in action. Then try 128.
3. **XOR**: generate the 4 XOR points and train an MLP (2→8→1). Confirm a single `nn.Linear` fails but the MLP succeeds.
4. **Optimizers**: train the logistic regression with SGD vs Adam and compare steps-to-convergence.
5. **Save/load**: train the MLP, save weights, reload into a fresh model, and verify identical predictions.

## 12. Key Theory Takeaways

1. **Models are functions with learnable parameters.** Training = minimizing a loss over data: `θ* = argmin L(θ)`.
2. **Gradients tell us which way to move parameters.** Backpropagation applies the chain rule backwards through the graph; `mx.grad`/`nn.value_and_grad` automate it.
3. **Gradient descent** `θ ← θ - η·∇L(θ)` is the core update; Adam and momentum are refinements of it.
4. **Watch the validation set**, not just training loss — that's how you detect overfitting.
5. **Lazy evaluation + graph fusion + unified memory** is why MLX is fast on Apple Silicon without host/device copies.
6. **Small models first**: linear/logistic regression and tiny MLPs teach every core mechanic — data, loss, gradients, optimization, evaluation — before you scale to transformers.

## 13. Where to Go Next

A suggested roadmap, smallest to largest:

1. **MNIST with an MLP** — load the digits, train `784 → 128 → 10` with cross-entropy, target >97% accuracy.
2. **MNIST with a CNN** — swap in `nn.Conv2d` + pooling; feel why spatial structure matters.
3. **A tiny transformer** — implement one attention block in ~30 lines of MLX; this unlocks modern LLMs.
4. **Train a small language model** from scratch on a text corpus, or fine-tune with [mlx-lm](https://github.com/ml-explore/mlx-lm).
5. **Quantize and deploy** — shrink your model with `nn.quantize` and run it fully offline on a Mac.

Resources: [official MLX docs](https://ml-explore.github.io/mlx/build/html/index.html), [MLX examples repo](https://github.com/ml-explore/mlx-examples), and the [MLX paper](https://arxiv.org/abs/2402.12226).

## Appendix A: Glossary

| Term | Meaning |
|---|---|
| **Autograd** | Automatic differentiation — computing gradients via the chain rule |
| **Batch / mini-batch** | A subset of data used for one gradient update |
| **Epoch** | One full pass over the training data |
| **Forward pass** | Computing predictions from inputs |
| **Gradient** | Vector of partial derivatives of the loss w.r.t. each parameter |
| **Hyperparameter** | A setting you choose (lr, batch size, layers), not learned |
| **Learning rate (η)** | Step size of each gradient descent update |
| **Logits** | Raw, unnormalized model outputs (before sigmoid/softmax) |
| **Overfitting** | Memorizing training data; poor generalization to new data |
| **Parameter** | A learnable array (weight) of the model |
| **Validation set** | Held-out data used to measure generalization |

---

*More chapters coming soon: neural network theory deep-dive, CNNs, attention, and training tricks.*
