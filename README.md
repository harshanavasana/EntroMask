<div align="center">

<img src="assets/banner.svg" alt="EntroMask Banner" width="100%" />

<br />

# entromask

**A task-boundary-free continual learning engine and FastAPI inference microservice** — **100% drift detection recall (9/9 shifts, 0 false positives)** · **0.00% catastrophic forgetting** via gradient-masked sparse subnetworks · **Z-standardized low-entropy test-time routing** without task IDs · **automated capacity exhaustion guardrail** reclaiming **2.01M parameters** · **interactive web dashboard** with real-time `PNG/JPG` image inference.

<br />

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-38BDF8?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Benchmark](https://img.shields.io/badge/Split--CIFAR--100-10%20Tasks-818CF8?style=for-the-badge)](#experimental-benchmarks)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge)](LICENSE)

<p>
  <a href="#system-architecture">Architecture</a> •
  <a href="#experimental-benchmarks">Benchmarks</a> •
  <a href="#interactive-web-dashboard--api">Web UI & API</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="#repository-structure">Project Structure</a>
</p>

</div>

---

## Why EntroMask?

Standard continual learning pipelines rely on **oracle task boundaries** during training and **explicit task IDs** at test time—assumptions that break down in real-world streaming environments where data distributions shift silently.

**EntroMask** eliminates both requirements by unifying **epistemic uncertainty monitoring** with **dynamic sparse parameter isolation** inside a single `ResNet-18` backbone (`11,159,232` parameters):

- **Zero Manual Task Boundaries:** Continuously tracks normalized Shannon entropy $H_{\text{norm}}(p) = -\frac{1}{\log C}\sum_{i=1}^{C} p_i \log p_i$ over a sliding window and triggers new subnetwork allocation when standardized Z-scores ($Z > \tau$) persist across consecutive batches.
- **Zero Catastrophic Forgetting (`0.00%`):** Carves out disjoint binary masks $M_k$ from free parameter capacity ($\neg M_{\text{used}}$), freezes prior subnetworks via gradient masking ($\nabla_W \mathcal{L} \odot M_k$), and snapshots per-subnetwork BatchNorm statistics.
- **Task-ID-Free Inference Routing:** Standardizes logits per subnetwork to remove mask-scale bias and routes each incoming sample to the expert subnetwork with the lowest predictive entropy.
- **Self-Healing Capacity Guardrail:** Monitors remaining parameter headroom in production and automatically reclaims low-magnitude redundancy when free capacity drops below `15%`.

---

## System Architecture

```text
                       ┌──────────────────────────────────────────┐
                       │   Boundary-Free Streaming Input (x_t)    │
                       └────────────────────┬─────────────────────┘
                                            │
                       ┌────────────────────▼─────────────────────┐
                       │      Shared ResNet-18 Backbone (W)       │
                       └────────────────────┬─────────────────────┘
                                            │
              ┌─────────────────────────────┴─────────────────────────────┐
              ▼                                                           ▼
┌───────────────────────────┐                               ┌───────────────────────────┐
│   TRAINING / STREAMING    │                               │   TASK-ID-FREE INFERENCE  │
├───────────────────────────┤                               ├───────────────────────────┤
│ 1. Compute H_norm(p_t)    │                               │ 1. Forward pass across    │
│ 2. Sliding-window Z-score │                               │    active masks M_0..M_k  │
│ 3. If Z > τ (persistence):│                               │ 2. Z-standardize logits   │
│    • Seal old subnetwork  │                               │ 3. Argmin entropy routing │
│    • Carve new mask M_k+1 │                               │    s* = argmin_k H(p_k)   │
│ 4. Mask gradients:        │                               │ 4. Return global class    │
│    ∇_W L ← ∇_W L ⊙ M_k    │                               │    & confidence score     │
└───────────────────────────┘                               └───────────────────────────┘