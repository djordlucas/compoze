# Appendix A: Glossary

| Term | Meaning |
|---|---|
| **Activation function** | Nonlinearity applied after a layer (ReLU, sigmoid, GELU...) — without it, stacked layers collapse into one |
| **Autograd** | Automatic differentiation — computing gradients via the chain rule |
| **Backpropagation** | Applying the chain rule backwards through the computation graph to get parameter gradients |
| **Batch / mini-batch** | A subset of data used for one gradient update |
| **Bias (term)** | The intercept `b` in `y = Wx + b`, a learnable per-output offset |
| **Broadcasting** | NumPy-style shape stretching when combining arrays of different shapes |
| **Cross-entropy** | Loss for classification: `-log ŷ` of the true class |
| **Epoch** | One full pass over the training data |
| **Forward pass** | Computing predictions from inputs |
| **Gradient** | Vector of partial derivatives of the loss w.r.t. each parameter |
| **Gradient clipping** | Capping gradient magnitude to prevent exploding gradients |
| **Hyperparameter** | A setting you choose (lr, batch size, layers), not learned |
| **Lazy evaluation** | Building a graph first, computing only when a result is needed (MLX core idea) |
| **Learning rate (η)** | Step size of each gradient descent update |
| **Logits** | Raw, unnormalized model outputs (before sigmoid/softmax) |
| **Overfitting** | Memorizing training data; poor generalization to new data |
| **Parameter** | A learnable array (weight) of the model |
| **Pytree** | The nested-dict tree of parameters `model.parameters()` returns |
| **Quantization** | Storing weights in low precision (e.g. 4-bit) to shrink a model |
| **Regularization** | Techniques that prevent overfitting (weight decay, dropout, more data) |
| **Sigmoid / softmax** | Squash outputs to probabilities (binary / multi-class) |
| **Underfitting** | Model too simple to capture the pattern; high training loss |
| **Validation set** | Held-out data used to measure generalization |

---

[← Appendix A: Glossary](appendix-a-glossary.md) | [Back to the guide index](../README.md)

*More chapters coming soon: neural network theory deep-dive, CNNs, attention, and training tricks.*
