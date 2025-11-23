# Experiment Card — MNIST Baseline

**Goal:** Verify training pipeline + W&B logging on MNIST.

**Data:** MNIST 60k train / 10k test, 28×28 grayscale

**Model:** MLP(784 → 128 → 10), ReLU

**Training:** Adam(lr=1e-3), batch=64, epochs=5

**Result (example):** val_acc ≈ 0.985 – 0.990

**Notes:** Repro OK; next: move to CIFAR-10 & GPU
