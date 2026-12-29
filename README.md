# TriMCS research code

This repository contains selected source code for the TriMCS cotton multi-simulator surrogate described in the associated *Smart Agricultural Technology* manuscript. It includes the shared/private fusion model, data loading and alignment, training and baseline models, the 2016–2025 evaluation protocol, controlled ablation entry point, and physical-feasibility diagnostics.

The model predicts **simulator outputs** from 14 days of DSSAT, WOFOST, and AquaCrop history and seven days of supplied future weather and management drivers. It is not a direct forecast of field observations.

## Scope and access

The public repository contains code only. Field weather and soil data, aligned simulation data, checkpoints, and DSSAT/WOFOST/AquaCrop cultivar, soil, and other simulator calibration parameters are not distributed here. They may be requested from the corresponding author, subject to applicable institutional restrictions. The original simulators must be obtained and used under their own terms.

Paths and input files are supplied by the user. The public protocol preparation script accepts `--external-data-root` for 2023–2025 data. No cluster-specific paths or research datasets are included.

## Installation

Python 3.10 or later is required. From the repository root:

```bash
python -m pip install -e .
```

The package exposes `cropfusion-prepare`, `cropfusion-train`, `cropfusion-evaluate`, `cropfusion-predict`, `cropfusion-rolling`, `cropfusion-train-baseline`, and `cropfusion-compare`. The study-specific scripts are in `experiments/`. Exact numerical reproduction requires the non-public inputs, model configuration, and calibration files available through the authors.
