# Protocol for in-progress CIFAR-100 analyses

This analysis is **exploratory**. The original paper, earlier CIFAR artifacts and four-task one-epoch pilot have already been inspected; these are not blinded confirmatory experiments. The plan below was written while the remaining full-sequence and three-epoch runs were in progress. It prevents later silent selection of favourable seed subsets or comparisons, but does not erase prior inspection. All experiments use the third-party PNG export whose train set has not been authenticated against the official archive; see `../CIFAR100_DATA_RU.md`.

## Common rules

- Treat a run as the independent observation; record all seeds, failed runs and reasons. Do not replace failed or unfavorable seeds with new ones silently. Use CPU strict-determinism with seed 0–4, fixed 80/20 train/validation split seed 2026 and exact-pixel group split across classes. Test is not evaluated. ACC is the final mean of task validation accuracies with unmasked global argmax.
- Report each method/configuration's n, individual results, mean, sample SD and descriptive 95% percentile bootstrap CI. Paired analyses use the identical seed set. Identical numeric seed does not guarantee identical random streams or identical training exposures.
- For the comparisons in each declared family, report the paired mean difference, individual paired differences, two-sided exact sign-flip p and Holm-adjusted p across that family. The test assumes label exchangeability; percentile intervals are not adjusted for multiplicity. Five pairs allow no two-sided exact p below 0.0625. Insufficient or missing seeds are not replaced by single-run claims.
- Compare resources as actually measured, not by assuming identical sample capacity gives equal byte or compute budgets. FLOPs are approximate. Joint receives access to all training data and must be presented as a reference, not a guaranteed ceiling. Not reject H0 is not a claim of equivalence or non-inferiority.

## Full sequence

Use all 20 CIFAR-100 tasks, output dimension 100, one epoch per task, hidden 32, batch 128, buffer 200, sleep 10, lr 0.01, wake replay, sleep KL 0.5, and seed 0–4. Methods: joint, ER, DER++ combined objective, uniform sleep and adaptive. The family `../results/review_cifar_full_family.json` specifies adaptive vs uniform, DER++ combined vs ER, and adaptive vs DER++ combined. Raw and latent methods differ in capacity in bytes, encoder plasticity, update rules and compute, so comparisons do not establish matched-resource superiority.

## Training-duration pilot

Use the first four tasks with identical one-epoch settings except that each selected task is trained for three epochs. Compare joint, DER++ combined and adaptive against their already-completed one-epoch runs per seed, as specified by `../results/review_cifar_epochs_family.json`. This is a budget/trajectory comparison, not an isolated intervention on final accuracy: three epochs entail more compute and repeated exposures. The reservoir sees each exposure, not one occurrence per unique image, so the buffer distribution may also change. For sleep methods the consolidation phase remains ten steps per task. Plot fresh-batch online CE and accuracy for every wake epoch; show validation ACC only at task boundaries after sleep, with task boundaries marked. Treat the four-task results as exploratory and do not generalize to all 20 tasks.

## Completion checks

After all jobs exit successfully, run strict `audit_runs.py` on each results directory and `compare_family.py` on the corresponding family. Check that each expected method has exactly seeds 0–4, each cell has consistent recorded source hashes/data manifest and all comparisons have explicit configuration differences. Use `verify_cifar_run_provenance.py` across the relevant run directories to compare recorded task definitions, split hashes and environment/source hashes; independently compare the recorded manifest SHA-256 to the current manifest file. This metadata check does not rehash the images or authenticate the train export. Keep progress snapshots distinct from final reports. Generate plots from the run JSON; document any unperformed configurations and never invent or interpolate results.
