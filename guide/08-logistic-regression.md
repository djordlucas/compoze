# 8. Logistic Regression for Classification

> **In this chapter:** Complete classification examples — logistic regression on two Gaussian blobs with a confusion matrix, plus the multi-class softmax/cross-entropy version.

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

# Shuffle BEFORE splitting — otherwise the val tail is all one class
# (X is [class 1; class 0] concatenated) and accuracy is meaningless
perm = mx.random.permutation(2 * n)
X, y = X[perm], y[perm]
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
pred = (probs > 0.5).astype(mx.int32)
yv = y_val.astype(mx.int32)
acc = mx.mean((pred == yv).astype(mx.float32))
val_loss = loss_fn(model, X_val, y_val)
print(f"val loss {val_loss.item():.4f}, val accuracy {acc.item():.2%}")

# Confusion matrix — accuracy alone can hide class imbalance
tp = int(mx.sum((pred == 1) & (yv == 1)).item())
tn = int(mx.sum((pred == 0) & (yv == 0)).item())
fp = int(mx.sum((pred == 1) & (yv == 0)).item())
fn = int(mx.sum((pred == 0) & (yv == 1)).item())
print(f"confusion: TP={tp} FP={fp} TN={tn} FN={fn}")

# ASCII decision boundary: '#' where the model predicts class 1
w = mx.reshape(model.weight, (-1,))   # Linear stores weight as (out, in)
b = mx.reshape(model.bias, (-1,))
print(f"boundary: {float(w[0]):.3f}*x1 + {float(w[1]):.3f}*x2 + {float(b[0]):.3f} = 0")
for gy in range(10, -11, -2):
    print("".join("#" if float(w[0]) * gx + float(w[1]) * gy + float(b[0]) > 0 else "."
                  for gx in range(-10, 11, 2)))
```

**Interpretation:** a linear model draws a straight decision boundary (`w₁x₁ + w₂x₂ + b = 0`). For this blob data that's exactly right, so accuracy should be ~100%. When a straight line *can't* separate the data (e.g. XOR), you need a nonlinear model — which is the MLP from [chapter 6](06-mlx-nn-modules.md).

## 8.1 Multi-class: softmax + cross-entropy

The generalization of logistic regression to K classes: the model outputs K **logits**, `mx.softmax` turns them into a probability distribution, and **categorical cross-entropy** `-log p_{true class}` is the loss. In MLX, `nn.losses.cross_entropy` takes logits directly and accepts integer class labels (no one-hot needed):

```python
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

mx.random.seed(0)

# Three Gaussian blobs in 2D
n = 150
centers = mx.array([[2.0, 2.0], [-2.0, 2.0], [0.0, -2.5]])
X = mx.concatenate([mx.random.normal((n, 2)) + c for c in centers])
y = mx.concatenate([mx.full((n,), i, dtype=mx.int32) for i in range(3)])

# Shuffle before splitting (see above)
perm = mx.random.permutation(3 * n)
X, y = X[perm], y[perm]
n_train = int(0.8 * len(X))
X_train, X_val = X[:n_train], X[n_train:]
y_train, y_val = y[:n_train], y[n_train:]

model = nn.Linear(2, 3)   # one logit per class
optimizer = optim.Adam(learning_rate=0.05)

def loss_fn(model, X, y):
    return nn.losses.cross_entropy(model(X), y, reduction="mean")

loss_and_grad = nn.value_and_grad(model, loss_fn)
for step in range(300):
    loss, grads = loss_and_grad(model, X_train, y_train)
    optimizer.update(model, grads)
    mx.eval(model.parameters(), loss)

pred = mx.argmax(model(X_val), axis=1)   # predicted class = argmax of logits
acc = mx.mean((pred == y_val).astype(mx.float32))
val_loss = loss_fn(model, X_val, y_val)
print(f"val loss {val_loss.item():.4f}, val accuracy {acc.item():.2%}")
```

A linear model now draws K−1 straight boundaries (a Voronoi-like partition) — for separated blobs that's again enough for high accuracy. Note `mx.softmax` is only needed if you want the probabilities themselves; the loss works from logits for numerical stability.

**Key points:** Sigmoid + binary cross-entropy for classification; always shuffle before splitting; judge with a confusion matrix, not just accuracy.

---

[← Previous: The Training Loop](07-the-training-loop.md) | [Next: Losses, Metrics, Optimizers →](09-losses-metrics-optimizers.md)
