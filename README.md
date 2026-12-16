<h1 align="center">Active Memory Feedback Loop for Fast–Slow Dynamics in Liquid Neural Networks</h1>

<p align="center">
  Bishal Swain · Joonhyeon Bae · Jaepil Ko<br>
  <strong>NeurIPS 2026</strong>
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=zGqWYYr0Vc">Paper</a> ·
  <a href="https://neurips.cc/virtual/2026/loc/sydney/poster/148250">Poster</a>
</p>

## AMFL architecture

AMFL refines an input sequence over several Liquid Time-Constant (LTC) passes. The last hidden state of each pass queries sequence-local Iconic Memory (IM), which adapts through a novelty-gated Oja update. The retrieval residual updates one feedback vector per sequence, shared across all timesteps of the next pass. The final state queries the trainable Short-Term Memory (STM) once for prediction.

```mermaid
flowchart LR
    input["Input sequence"] --> ltc["Full LTC pass"]
    ltc --> state["Final hidden state"]
    stm["Trainable STM"] -->|"Detached copy at sequence start"| im["Iconic Memory"]
    state --> im
    im --> update["Novelty-gated residual"]
    state --> update
    update --> feedback["One feedback vector per sequence"]
    feedback -->|"Next pass"| ltc
    state -->|"After final pass"| readout["STM readout and prediction"]
    stm --> readout
```

## Reported results

Mean values from Table 1. The paper reports the strongest result on six of seven benchmarks. [Paper](https://openreview.net/forum?id=zGqWYYr0Vc) · [NeurIPS abstract](https://neurips.cc/virtual/2026/loc/sydney/poster/148250)

| Dataset | Metric | LTC | AMFL |
| --- | --- | ---: | ---: |
| Gesture | Accuracy ↑ | 68.45% | **78.01%** |
| Occupancy | Accuracy ↑ | 93.66% | **97.29%** |
| Activity | Accuracy ↑ | 94.51% | **97.53%** |
| SMNIST | Accuracy ↑ | 95.36% | **98.12%** |
| Ozone | Accuracy ↑ | 95.61% | **98.51%** |
| Power | Squared error ↓ | 0.592 | **0.414** |
| UCI-HAR | Accuracy ↑ | 84.22% | **93.26%** |

### Robustness to missing input segments

Paper Figure 2 shows UCI-HAR accuracy and retention relative to clean-input accuracy as randomly selected input segments are removed.

<p align="center">
  <a href="docs/images/uci-har-input-sparsity.png"><img src="docs/images/uci-har-input-sparsity.png" alt="UCI-HAR accuracy curves and a retention heatmap from zero to 20 percent input sparsity." width="840"></a>
</p>

### Refinement dynamics

Paper Figure 4 tracks two Iconic Memory slots in PCA space. Marker 1 is the initialization from Short-Term Memory. Markers 2–4 show their locations after successive refinement updates against the Hopfield retrieval potential.

<p align="center">
  <a href="docs/images/iconic-memory-slot-updates.jpg"><img src="docs/images/iconic-memory-slot-updates.jpg" alt="Hopfield retrieval potential for slots 5 and 11, with four numbered markers tracing each slot's updates." width="740"></a>
</p>

Paper Figure 5 projects the hidden-state trajectory of the same input sequence for one through four refinement passes.

<p align="center">
  <a href="docs/images/refinement-trajectories.png"><img src="docs/images/refinement-trajectories.png" alt="Four PCA trajectory panels showing how the hidden-state path changes with the number of refinement passes." width="840"></a>
</p>

## Setup

From the repository checkout, create a Python 3.10+ environment and install the package.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Input data and configuration

Both model classes accept time-major tensors `(timesteps, batch, features)` from your data loader. Classification targets are class indices of shape `(batch,)`. Forecasting targets have shape `(batch, horizon, targets)`.

[`AMFLConfig`](src/amfl/model.py) controls the refinement passes, memory size, and feedback. It defaults to four passes, 16 slots, and inverse temperatures of `8.0` for IM and `0.25` for STM. The [model module](src/amfl/model.py) implements the sequence-level equations from Section 2.

## Training

```python
import torch
from amfl import AMFLClassifier

model = AMFLClassifier(input_size=9, num_classes=6)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.0)
inputs = torch.randn(12, 4, 9)
labels = torch.tensor([0, 1, 2, 3])

optimizer.zero_grad(set_to_none=True)
loss = torch.nn.functional.cross_entropy(model(inputs), labels)
loss.backward()
optimizer.step()
model.clamp_()
```

`model(inputs, return_auxiliary=True)` also returns the classifier novelty probe logits, which can be supervised with the same labels. Use a regression loss on the forecast tensor for forecasting.

## Inference and testing

```python
import torch
from amfl import AMFLClassifier, AMFLForecaster

inputs = torch.randn(12, 4, 9)
classifier = AMFLClassifier(input_size=9, num_classes=6).eval()
forecaster = AMFLForecaster(input_size=9, horizon=3, target_size=9).eval()

with torch.inference_mode():
    logits = classifier(inputs)      # (4, 6)
    forecasts = forecaster(inputs)   # (4, 3, 9)
```

```bash
python -m unittest discover -s tests -v
```

## Citation and attribution

See [`CITATION.cff`](CITATION.cff) for the paper metadata and [`NOTICE.md`](NOTICE.md) for upstream attribution and licensing.
