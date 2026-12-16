# Active Memory Feedback Loop for Fast–Slow Dynamics in Liquid Neural Networks

Bishal Swain, Joonhyeon Bae, and Jaepil Ko · NeurIPS 2026. [Paper](https://openreview.net/forum?id=zGqWYYr0Vc) · [Poster](https://neurips.cc/virtual/2026/loc/sydney/poster/148250)

AMFL refines a sequence over multiple Liquid Time-Constant (LTC) passes. After each pass, the final hidden state queries sequence-local **Iconic Memory (IM)**. A novelty-gated residual updates one feedback vector per sequence, shared across all timesteps on the next pass. The trainable **Short-Term Memory (STM)** is queried once, after the final pass.

The Python API implements Section 2 of the paper. [Equation-to-code guide](docs/paper-alignment.md)

## Install and verify

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Run AMFL

Inputs have time-major shape `(timesteps, batch, features)`. The classifier returns `(batch, classes)` logits. The forecaster returns `(batch, horizon, targets)`.

```python
import torch
from amfl import AMFLClassifier, AMFLConfig, AMFLForecaster

config = AMFLConfig(refinement_steps=4, memory_slots=16)
x = torch.randn(32, 4, 9)

classifier = AMFLClassifier(input_size=9, num_classes=6, config=config)
forecaster = AMFLForecaster(input_size=9, horizon=12, target_size=9, config=config)

with torch.inference_mode():
    logits = classifier(x)
    prediction = forecaster(x)
```

For classifier training, `classifier(x, return_auxiliary=True)` returns the prediction logits and auxiliary novelty-probe logits. You can supervise the probe with the same labels. IM updates use the current sequence representation and require no labels. Section 3 reports Adam with a learning rate of `0.001`, betas of `(0.9, 0.999)`, zero weight decay, and a batch size of 32. Call `model.clamp_()` after each optimizer step to enforce the LTC parameter bounds.

## Citation and attribution

Citation metadata lives in [`CITATION.cff`](CITATION.cff). [`NOTICE.md`](NOTICE.md) records the LTC upstream and other dependencies.
