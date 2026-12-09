# 5. Your First Model in MLX: Linear Regression

> **In this chapter:** A complete, runnable linear regression trained with `mx.value_and_grad`, from data to validation score.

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

**Sanity check against the closed-form solution:** linear regression with MSE has an exact solution — the normal equations `θ = (XᵀX)⁻¹Xᵀy`. You can compute it directly and compare with what gradient descent learned:

```python
# Augment X with a ones column so the bias is just another weight
Xa = mx.concatenate([X_train, mx.ones((n_train, 1))], axis=1)
theta_closed = mx.linalg.solve(Xa.T @ Xa, Xa.T @ y_train)
print(f"closed-form: w = {theta_closed[0].item():.3f}, b = {theta_closed[1].item():.3f}")
```

Both should agree to ~3 decimal places (gradient descent converges to the same minimum because the MSE bowl is convex). When a problem *has* a closed form, use it to validate your training loop — a powerful debugging trick.

**The same model, more compactly with `mlx.nn`:** everything above — parameters, gradient, update — is what `nn.Linear` + `nn.value_and_grad` + an optimizer package up (full treatment in [chapter 6](06-mlx-nn-modules.md)):

```python
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

mx.random.seed(0)
n = 200
X = mx.random.normal((n, 1))
y = 3.0 * X + 7.0 + 0.1 * mx.random.normal((n, 1))
n_train = int(0.8 * n)
X_train, X_val = X[:n_train], X[n_train:]
y_train, y_val = y[:n_train], y[n_train:]

model = nn.Linear(1, 1)                      # owns w and b
optimizer = optim.SGD(learning_rate=0.1)

def loss_fn(model, X, y):
    return mx.mean((model(X) - y) ** 2)

loss_and_grad = nn.value_and_grad(model, loss_fn)
for step in range(300):
    loss, grads = loss_and_grad(model, X_train, y_train)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), loss)

w = mx.reshape(model.weight, (-1,))   # Linear stores weight as (out, in)
b = mx.reshape(model.bias, (-1,))
print(f"learned: y = {float(w[0]):.3f}x + {float(b[0]):.3f}  (true: 3x + 7)")
```

Same result (≈ 2.995x + 7.010): hand-rolled and module-based training are the same computation. From here on we use the module form.

**Reading the output:** the learned slope/intercept should be close to 3 and 7, and R² close to 1. If the loss diverges (prints `inf`/`nan`), your learning rate is too high — lower it. If it barely moves, raise it. This knob, η, is the single most important hyperparameter in training (more on choosing it in [chapter 9](09-losses-metrics-optimizers.md)). The hand-rolled loop above becomes a reusable function in [chapter 7](07-the-training-loop.md), and the `mx.value_and_grad` call here is the same one `nn.value_and_grad` wraps in [chapter 6](06-mlx-nn-modules.md).

**Key points:** First working model: hand-rolled GD with `mx.value_and_grad`, validated by R² and cross-checked against the closed-form solution.

---

[← Previous: Theory](04-theory-the-math-behind-ml.md) | [Next: Using `mlx.nn` Modules →](06-mlx-nn-modules.md)
