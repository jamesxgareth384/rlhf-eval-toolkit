# rlhf-eval-toolkit

Python library for RLHF data quality assessment and annotation evaluation.

## Features
- Automated preference ranking validation
- Inter-rater agreement: Cohen's Kappa, Krippendorff's Alpha
- Annotation consistency scoring across 500K+ training examples
- Label noise detection and reduction pipelines

## Installation
```bash
pip install rlhf-eval-toolkit
```

## Quick start
```python
from rlhf_eval import IRAAgreement, PreferenceValidator

ira = IRAAgreement(method="krippendorff")
score = ira.compute(annotations_df)
print(f"Agreement score: {score:.3f}")
```

## Tech stack
Python · pandas · NumPy · scikit-learn · JSON Schema
