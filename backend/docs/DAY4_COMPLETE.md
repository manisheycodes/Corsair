# Day 4 — 2026-11-29

Completed: imperfect stream replay, task-specific evaluation on reserved data, and bounded refinement. A trained model can be replayed over a stream under realistic degradations, and a dataset can be refined across a small set of declared strategies with every attempt recorded.

Acceptance: every refinement attempt is logged — successes and failures alike; comparisons use task-appropriate metrics; and the loop stops by the first of attempt cap, time budget, or no improvement. Stream events are scored only once their label has arrived, with the metric appropriate to the task.

Stream replay. A frame is replayed one event at a time through a trained model, with four degradations available and composable: missingness (feature cells dropped and imputed with the training mean, counted), noise (Gaussian noise scaled to each feature), drift (feature means shifted progressively across the stream), and label delay (a label becomes available only a set number of steps after its event). This is stream inference, not online learning: the model is never updated mid-stream, and the report says so. An event is scored only when its label has arrived; events whose label is still delayed at the end of the stream are counted as pending, not scored. Classification uses running accuracy, regression uses running error, and windowed snapshots show how the metric moves as conditions change. A prediction failure on one event is logged and the stream continues.

Reserved evaluation. Refinement splits the dataset and withholds an evaluation portion that training never sees. Each candidate is trained in isolation (reusing the Day 3 runner) on the training split and scored on the reserved split with the declared metric. Clean held-out streaming runs the best model over that same reserved split.

Bounded refinement. A small, declared set of strategies is tried in order — an ML baseline, the supported deep-learning modality where the task allows it, and a second ML pass. Each attempt records its strategy, modality, status, metric, whether it was kept, and the underlying experiment id; failed attempts are recorded with their reason rather than dropped. The best candidate is kept by the declared metric. The loop halts on the first stop condition: the attempt cap, the time budget, or `patience` consecutive attempts without improvement.

Verification: the Day 4 suite passes, including real ML and DL training inside refinement, the reserved-split scoring, stream replay under clean, delayed, noisy, and harsh scenarios, label-delay deferring scoring, missingness tolerated without failures, the no-improvement stop with its full attempt log, failed-attempt logging, and the HTTP endpoints under the existing API key. No regressions in the Day 2 or Day 3 suites.

HTTP surface: `POST /streams/refine`, `GET /streams/refine[/{id}]`, `POST /streams/run` (by refinement or by experiment), and `GET /streams[/{id}]`.

Day 4 evaluates and refines; it does not yet present any of this in a browser. The unified frontend — situation to cited research, data selection, training, stream simulation, refinement history, and downloadable reports — is Day 5. See MASTER_PLAN.md.
