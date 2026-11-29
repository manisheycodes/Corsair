# Day 3 — 2026-11-28

Completed: the execution layer. Three data acquisition paths (uploaded, referenced, synthetic), an isolated experiment runner with compute budgets and failure logs, ML and a supported deep-learning modality, model artifacts, and a path that turns a Day 2 plan into a trained experiment.

Acceptance: experiments are reproducible and record their data version, seed, resource budget, and failure logs. Re-running the same dataset and seed reproduces the same leaderboard; a run that exceeds its wall-clock budget or raises is recorded as failed with its captured logs rather than crashing the server.

Data paths. Every dataset carries provenance (source, license, accessibility) and a content hash as its data version, so an experiment always names the exact bytes it trained on. Uploaded files are registered and versioned in place. Referenced datasets retain their source URL, license, and accessibility, and are offline-safe: a bare reference is recorded without downloading and is reported as such. Synthetic generation is seeded and records its assumptions — the same seed reproduces identical data — which makes a situation with no real data reproducibly trainable. Synthetic performance does not establish real-world accuracy, and the generated data says so.

Isolated runner. Each run trains one candidate in its own subprocess with a wall-clock budget. The runner records data version, seed, budget, status, metrics, artifact path, and the subprocess logs. A timeout is enforced as a compute bound; a non-zero exit or exception is captured in the logs and the run is marked failed. The ML path reuses the existing trainer across classification, regression, and clustering. The supported deep-learning modality is a multilayer perceptron trained through the same feature pipeline and validation; it is capability-gated and, where unavailable, the run is skipped with a recorded reason. Large, convolutional, and transformer models, and torch/keras backends, are out of scope in this environment, and that boundary is stated in the model card.

Plan to experiment. An investigation from Day 2 can be carried straight through: its plan's top compatible task is selected, a seeded synthetic dataset is generated for it, and an isolated run is trained — closing the loop from a situation with no dataset to a reproducible, inspectable result tied back to the investigation.

Verification: the Day 3 suite passes, including real ML training (classification, regression, clustering) and real deep-learning (MLP) training through the isolated subprocess, reproducibility of the leaderboard under a fixed data version and seed, the capability gate when the modality is unavailable, failure and compute-budget enforcement, referenced-without-data skipping, the full investigation-to-experiment path, and the HTTP endpoints under the existing API key.

HTTP surface: `POST /experiments/datasets/synthetic`, `POST /experiments/datasets/referenced`, `GET /experiments/datasets[/{id}]`, `POST /experiments/run`, `POST /experiments/from-investigation/{id}`, and `GET /experiments[/{id}]`.

Day 3 trains and compares candidates in isolation and keeps their artifacts. Stream replay with missingness, noise, delay and drift, task-specific evaluation, and bounded refinement are Day 4; the unified frontend and cited reports are Day 5. See MASTER_PLAN.md.
