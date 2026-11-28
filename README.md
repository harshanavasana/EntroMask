<div align="center">

<img src="assets/banner.png" alt="EntroMask Hero Banner" width="100%" />

<br />

# entromask

**A task-boundary-free continual learning engine and FastAPI inference microservice** — **100% drift detection recall (9/9 shifts, 0 false positives)** · **0.00% catastrophic forgetting** via gradient-masked sparse subnetworks · **Z-standardized low-entropy test-time routing** without task IDs · **automated capacity exhaustion guardrail** reclaiming **2.01M parameters** · **interactive web dashboard** with real-time `PNG/JPG` image inference.

<br />

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-38BDF8?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Benchmark](https://img.shields.io/badge/Split--CIFAR--100-10%20Tasks-818CF8?style=for-the-badge)](#experimental-benchmarks)

<p>
  <a href="#why-entromask">Why EntroMask</a> •
  <a href="#system-architecture">Architecture</a> •
  <a href="#experimental-benchmarks">Benchmarks</a> •
  <a href="#interactive-web-dashboard--api">Web UI & API</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="#repository-structure">Project Structure</a>
</p>

</div>

---

## Why EntroMask?

Standard continual-learning pipelines rely on **oracle task boundaries** during training and **explicit task IDs** at test time—assumptions that break down in streaming environments where data distributions can shift silently.

**EntroMask** combines **epistemic uncertainty monitoring** with **dynamic sparse parameter isolation** in a `ResNet-18` backbone (`11,159,232` parameters):

- **No manual task boundaries:** Tracks normalized Shannon entropy over a sliding window and signals a distribution shift when standardized Z-scores exceed a threshold for consecutive batches.
- **Reduced catastrophic forgetting:** Allocates disjoint binary masks from free parameter capacity, masks gradients to protect previously allocated subnetworks, and stores per-subnetwork BatchNorm statistics.
- **Task-ID-free inference routing:** Standardizes logits per subnetwork and selects the expert with the lowest predictive entropy.
- **Capacity guardrail:** Monitors remaining parameter headroom and reclaims low-magnitude redundancy when free capacity drops below the configured threshold.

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
```

---

## Experimental Benchmarks

The project reports results from a **10-task Split-CIFAR-100** stream: 100 classes, 10 classes per sequential distribution shift, and a batch size of 128.

| Metric | Reported result |
|---|---:|
| Distribution shifts detected | 9/9 (100% recall) |
| False-positive drift detections | 0 |
| Catastrophic forgetting | 0.00% |
| Naive baseline forgetting | 52.33% |
| Inference latency (P50) | 4.40 ms |
| Throughput | 227.2 images/second |
| Drift detection overhead | 1.08% |
| Capacity after guardrail simulation | 90.0% → 72.0% utilization |
| Parameters reclaimed by guardrail | 2.01M |

These are project-reported benchmark figures. Hardware and full benchmark reproduction instructions are not included in this repository.

---

## Interactive Web Dashboard & API

The FastAPI application serves a dark-mode dashboard from `static/index.html`. The dashboard supports image upload (`PNG`, `JPG`, and `WEBP`), resizes images for inference, displays the routed subnetwork and confidence, and exposes a capacity-guardrail simulation.

| Route | Method | Purpose |
|---|---|---|
| `/` | `GET` | Web dashboard |
| `/health` | `GET` | Runtime and backend status |
| `/metrics` | `GET` | Capacity and latency metrics |
| `/predict` | `POST` | Batch inference from flattened 3072-value image vectors |
| `/capacity/guardrail-check` | `POST` | Run the capacity guardrail check |

The `/predict` request body has the form `{"batch_pixels": [[...]]}`. Each image vector contains `3 × 32 × 32 = 3072` values in channel-first order. The response includes predictions, routed subnetworks, normalized entropies, confidence scores, and latency.

---

## Quickstart

Python 3.10 or newer is recommended.

### Windows PowerShell

```powershell
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) for the dashboard. The API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

To try inference without entering a 3072-value JSON array manually:

```python
import json
from urllib.request import Request, urlopen

payload = {"batch_pixels": [[0.0] * (3 * 32 * 32)]}
request = Request(
    "http://127.0.0.1:8000/predict",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)

with urlopen(request) as response:
    print(response.read().decode("utf-8"))
```

On Windows systems where application control blocks `torch.dll`, the application catches the import `OSError` and uses its DLL-safe fallback runtime. Install the dependencies in `requirements.txt` before starting the API.

---

## Repository Structure

```text
.
├── app.py
├── requirements.txt
├── assets/
│   ├── banner.png
│   └── gemini-svg.svg
├── artifacts/
│   └── phase4_production_bundle.pt
└── static/
    └── index.html
```

## Author

Built by **V. Harsha Vardhan**, Department of Artificial Intelligence & Data Science, Siddhartha Academy of Higher Education.
