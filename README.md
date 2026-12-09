# Machine Learning on MLX: A Beginner's Guide

A hands-on guide to doing machine learning with [MLX](https://github.com/ml-explore/mlx), Apple's array framework designed for machine learning on Apple Silicon.

We focus on **small models** and **theory first** — you'll understand every piece before scaling up.

**How to read this guide:** chapters 1–4 build the mental model (what MLX is, the core primitives, the math). Chapters 5–10 are hands-on — every code block is a complete, runnable script. Chapters 11–13 wrap up with pitfalls, exercises, and a roadmap. Read in order the first time; afterwards, use the index below to jump.

**Prerequisites:** Python 3.9+ and basic Python/NumPy familiarity; best on a Mac with Apple Silicon (MLX also has Linux CPU/CUDA builds) — details in [chapter 2](guide/02-prerequisites-and-setup.md).

The guide is split into chapters, one file each:

1. [What is MLX?](guide/01-what-is-mlx.md)
2. [Prerequisites and Setup](guide/02-prerequisites-and-setup.md)
3. [Core Concepts](guide/03-core-concepts.md)
4. [Theory: The Math Behind ML](guide/04-theory-the-math-behind-ml.md)
5. [Your First Model: Linear Regression](guide/05-first-model-linear-regression.md)
6. [Using `mlx.nn` Modules](guide/06-mlx-nn-modules.md)
7. [The Training Loop](guide/07-the-training-loop.md)
8. [Logistic Regression for Classification](guide/08-logistic-regression.md)
9. [Losses, Metrics, and Optimizers](guide/09-losses-metrics-optimizers.md)
10. [MLX Internals: Parameter Trees, Saving, Reproducibility](guide/10-mlx-internals.md)
11. [Common Pitfalls and Exercises](guide/11-pitfalls-and-exercises.md)
12. [Key Theory Takeaways](guide/12-key-theory-takeaways.md)
13. [Where to Go Next](guide/13-where-to-go-next.md)
- [Appendix A: Glossary](guide/appendix-a-glossary.md)
- [Appendix B: References and FAQ](guide/appendix-b-references.md)

All code examples are complete, runnable Python scripts — save them as `.py` files and run with `python file.py`.
