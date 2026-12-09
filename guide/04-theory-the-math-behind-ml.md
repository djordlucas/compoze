# 4. Theory: The Math Behind ML

> **In this chapter:** The mathematical core of ML — models, losses, gradient descent, and backpropagation — before any code.

## 4.1 The Core Idea

Machine learning = **learning a function from data**. Formally:

- We have data `D = {(xᵢ, yᵢ)}` drawn from some unknown distribution.
- We pick a **model** `f(x; θ)` — a family of functions parameterized by θ (weights).
- We pick a **loss** `L(θ) = (1/n) Σ ℓ(f(xᵢ; θ), yᵢ)` measuring how wrong the model is on D.
- We **optimize**: find θ* that minimizes L. Usually there's no closed-form solution, so we use iterative gradient-based methods.

Everything else — neural nets, transformers, diffusion models — is a variation on this loop.

## 4.2 Linear Regression

Model: `ŷ = Xw + b` — predict a continuous value. With one feature this is just a line `ŷ = wx + b`, which makes it the perfect first model: you can plot it and *see* the learning happen. You'll implement exactly this in [chapter 5](05-first-model-linear-regression.md).

Loss: **mean squared error** `L = (1/n) Σ (ŷᵢ - yᵢ)²`. MSE is convex in (w, b), so gradient descent is guaranteed to reach the global minimum.

## 4.3 Logistic Regression

Model: `ŷ = σ(Xw + b)` where σ(z) = 1/(1+e⁻ᶻ) is the sigmoid — predict a probability of class 1.

Loss: **binary cross-entropy** `L = -(1/n) Σ [yᵢ log ŷᵢ + (1-yᵢ) log(1-ŷᵢ)]`. Cross-entropy (rather than MSE) gives well-behaved gradients for probabilities. [Chapter 8](08-logistic-regression.md) trains this model on real data.

## 4.4 Gradient Descent and Backpropagation

The workhorse of training. Update rule:

```
θ ← θ - η · ∇L(θ)
```

where η is the learning rate and ∇L is the gradient of the loss with respect to the parameters.

**Choosing η:** too large and the updates overshoot — the loss oscillates or diverges to `inf`/`nan`; too small and training crawls. A good habit is to start with `1e-3`–`1e-1` (Adam tolerates larger values than plain SGD) and adjust based on the loss curve — you'll get a feel for this in [chapter 5](05-first-model-linear-regression.md).

**Mini-batch SGD:** in practice we rarely compute ∇L over the *whole* dataset each step. We split the data into **mini-batches** (e.g. 32 examples), compute the gradient on one batch, update, and repeat. One full pass over all batches is an **epoch**. Batch gradients are noisier but much cheaper, and the noise often helps generalization. [Chapter 7](07-the-training-loop.md) shows this loop in code.

**How do we get ∇L?** By the **chain rule**, applied backwards through the computation graph — this is *backpropagation*. If `L` depends on `z`, which depends on `w`, then `∂L/∂w = (∂L/∂z)(∂z/∂w)`. Each operation in MLX knows its own local derivative, so autograd just multiplies these local derivatives backwards. You never write a gradient by hand; MLX's `mx.grad` does it — [chapter 5](05-first-model-linear-regression.md) shows the first working example, and [chapter 7](07-the-training-loop.md) generalizes it into a reusable loop.

**Worked example:** for linear regression, `ŷ = Xw + b` and `L = (1/n)Σ(ŷᵢ - yᵢ)²`. Writing `e = ŷ - y`, the chain rule gives:

```
∂L/∂ŷ = (2/n)·e        ∂ŷ/∂w = X        ∂ŷ/∂b = 1
∴  ∂L/∂w = (2/n)·Xᵀe    ∂L/∂b = (2/n)·Σe
```

These are exactly the gradients `mx.value_and_grad` returns in [chapter 5](05-first-model-linear-regression.md) — autograd computed them by multiplying local derivatives, never by symbolic math.

## 4.5 Loss Landscapes, Underfitting and Overfitting

Picture L(θ) as a landscape over parameter space. Gradient descent rolls a ball downhill. For linear models the landscape is a simple bowl; for deep networks it's rugged with many local minima — but in high dimensions, most minima are nearly as good as the global one.

Two failure modes to recognize:

- **Underfitting** (high bias): the model is too simple to capture the pattern. Training loss stays high.
- **Overfitting** (high variance): the model memorizes noise. Training loss is low but **validation loss** is high.

The fix for overfitting: more data, simpler model, or regularization (see [chapter 9](09-losses-metrics-optimizers.md)). Always evaluate on a held-out **validation set** the model never trained on. In bigger projects you split data three ways: **train** (fit the weights), **validation** (tune hyperparameters like η and model size), and **test** (a final, untouched check reported once) — never tune on the test set, or you're fooling yourself.

**Key points:** Learning = minimizing a loss over data with gradient descent; backprop = chain rule backwards; watch the validation set to catch overfitting.

---

[← Previous: Core Concepts](03-core-concepts.md) | [Next: Your First Model →](05-first-model-linear-regression.md)
