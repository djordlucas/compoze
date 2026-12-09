# 8. Logistic Regression for Classification

> **In this chapter:** A complete classification example: logistic regression on two Gaussian blobs, measured by accuracy.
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

**Interpretation:** a linear model draws a straight decision boundary (`w₁x₁ + w₂x₂ + b = 0`). For this blob data that's exactly right, so accuracy should be ~100%. When a straight line *can't* separate the data (e.g. XOR), you need a nonlinear model — which is the MLP from [chapter 6](06-mlx-nn-modules.md).

---

[← Previous: The Training Loop](07-the-training-loop.md) | [Next: Losses, Metrics, Optimizers →](09-losses-metrics-optimizers.md)
