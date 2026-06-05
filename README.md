# application_of_cmab_causal_inference

Contextual multi-armed bandits, uplift modeling, and off-policy evaluation for
next-best-action decisioning — implemented from scratch (numpy / scikit-learn) and
validated on a synthetic environment with known ground truth plus two real datasets.

## What's inside

- `decisionlab/env.py` — synthetic marketing environment with closed-form ground truth.
- `decisionlab/ope.py` — off-policy evaluation: Direct Method, IPS, SNIPS, Doubly-Robust.
- `decisionlab/uplift.py` — S/T/X-learner uplift models, Qini curve / AUUC.
- `decisionlab/policies.py` — softmax logging policy, LinUCB, linear Thompson sampling.
- `decisionlab/simulate.py`, `evaluate.py` — logging, grading vs ground truth, regret tracking.
- `decisionlab/realdata.py` — loaders for the Open Bandit Dataset (`obp`) and Hillstrom (`scikit-uplift`).
- `scripts/01`–`06` — runnable entry points that print result tables and save figures.
- `requirements.txt` — dependencies (`obp` / `scikit-uplift` only needed for scripts 05–06).
