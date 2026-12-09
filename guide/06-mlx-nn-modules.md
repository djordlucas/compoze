# 6. Using `mlx.nn` Modules

> **In this chapter:** How `nn.Module` containers work, and how to build a small MLP that fits nonlinear data.
`mlx.nn` provides ready-made layers, like PyTorch's `nn`:

```python
import mlx.core as mx
import mlx.nn as nn

model = nn.Linear(input_dims=1, output_dims=1)  # y = xW + b, learnable W and b
print(model(mx.array([[2.0]])))                 # forward pass
print(model.parameters())                       # {'weight': ..., 'bias': ...}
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

**Why random initialization?** If every weight started at zero, all hidden units in a layer would compute the same thing and receive the same gradient — they'd stay identical forever (the *symmetry problem*), and the network would behave like a single unit. MLX layers therefore initialize weights randomly by default. You can re-initialize everything explicitly, e.g. small uniform noise:

```python
model.apply(lambda p: nn.init.uniform(low=-0.1, high=0.1)(p))
```

By default, `nn.Linear` initializes its weight from `U(-k, k)` with `k = 1/√input_dims` — small enough that signals don't explode or vanish as they pass through layers. For deep ReLU networks, [He initialization](https://arxiv.org/abs/1502.01852) (`nn.init.he_normal()` / `he_uniform()`, which scale by the *output* fan-in) is the standard refinement; the default is fine for the small models in this guide.

## 6.1 A Complete MLP Example (nonlinear data)

```python
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

mx.random.seed(0)

# Nonlinear data: y = sin(2x) + noise  — a line can't fit this, an MLP can
n = 256
X = mx.random.uniform(0.0, 6.0, (n, 1))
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

## 6.2 Common Layers and Activations

| Layer / activation | Purpose |
|---|---|
| `nn.Linear` | Dense (fully connected) layer |
| `nn.Conv2d` | 2D convolution (images) |
| `nn.relu`, `nn.gelu`, `nn.sigmoid`, `nn.tanh` | Activations |
| `nn.LayerNorm`, `nn.Dropout` | Regularization / stabilization |
| `nn.Embedding` | Lookup table (for tokens) |
| `nn.Softmax` / `mx.softmax` | Probabilities |

**Key points:** `nn.Module` holds parameters as a pytree; activations give networks nonlinearity; weights must be initialized randomly to break symmetry.

---

[← Previous: Linear Regression](05-first-model-linear-regression.md) | [Next: The Training Loop →](07-the-training-loop.md)
