# Attempt-Aware Programming Knowledge Tracing Evaluation Protocol

Anonymous code repository accompanying the manuscript.

## Pipeline
1. `scripts/preprocess/`: dataset preprocessing and leakage audits (BePKT, CodeWorkout, ACcoding).
2. `src/pykt_source_models.py`: neutral midpoint (`0.5`) adapters for pyKT models (DKT, SAKT, AKT, SimpleKT).
3. `experiments/run_intervention_aware_retraining.py`: Control, Same-neutralized, and Matched-different-neutralized retraining.
4. `experiments/analyze_overall_mixture.py`: fixed-prediction mixture sweep and validation-based model selection.
5. `experiments/summarize_source_model_specificity.py` & `experiments/compute_eait_supplements.py`: student-level paired bootstraps and matching balance.
