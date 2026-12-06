# Research verdict

**Keep order consensus as a falsifiable candidate and a strong baseline. The current evidence does not justify making either B5 or the proposed unified model the central contribution of a top-tier paper.** The project already supports a credible EAV reproduction study and unit-level mathematical claims. The missing evidence is a trained gain attributable to the specific interaction rule under a fair, subject-independent comparison.

## Evidence driving this decision

- **The baseline is real and auditable.** I recomputed the results from the 20 archived B0 folds covering 42 participants and 4,200 trials per video condition. At 5 fps, subject macro-F1 is **45.80% pre-refit and 75.87% post-refit**. At original rate it is 47.09% and 77.06%. The target subject's unlabeled data materially change the task. The published Table 4 gives 75.47 ± 8.66% F1 and 75.88 ± 8.31% balanced accuracy. Its exact aggregation and feature correspondence remain uncertain. Table 9 separately reports seed-level statistics. [Recomputed baseline](DATASET_AND_ENVIRONMENT_AUDIT.md) · [Zhou et al.](https://proceedings.mlr.press/v306/zhou26w.html)
- **B5 makes a real restriction with a real cost.** Its output can leave the segment between its two single-peer reads, and disagreement can veto a state update. But its pre-normalization 64-dimensional spatial read lies in an affine subspace of dimension at most 28. Constant, uninformative peers can copy query information. B6 and B7 directly challenge the two easiest explanations for a benefit. B5 has 95,627 trainable parameters versus B0's 186,702. In one batch-one CPU run its fusion median was 0.253 ms versus 1.321 ms for B0. The whole-model medians were 6.322 and 6.830 ms. [Mathematics](MATHEMATICAL_ANALYSIS.md) · [Measured costs](TEST_REPORT.md)
- **The hybrid proposal has a testable term, but little initial leverage.** Its Euclidean order difference reduces exactly to ordinary peer contrast. The additional hyperbolic difference can change direction, and a concrete joint read falls outside every scalar interpolation of the corresponding flat-only and curved-only reads. On frozen B0 first-layer validation embeddings with identity keys, however, the median incremental change to the value read was just **0.0286%** of the message norm. This concerns a fixed representation and keys. Using it to predict trained P3 accuracy would be unwarranted. [Proposed attention](PROPOSED_ATTENTION.md) · [Validation diagnostic and caveat](TEST_REPORT.md)
- **The closest literature materially narrows the claim.** Ordered EEG propagation, sign-consistent residual selection, mixed-geometry emotion recognition and feature-dependent attention already exist. The viable claim is specifically about when a measured curvature excess, at fixed parameter budget, helps choose a feature direction to suppress. [Primary-source novelty audit](NOVELTY_AUDIT.md)

## Ranked recommendation

1. **Test the existing B5 against matched-mass, query-skip and one-step on source validation.** This gives the fastest scientific answer with the fewest new moving parts. Require active trained routing, adequate value diversity and a macro-F1 improvement over the strongest matched control. If the same transfer magnitude, a query skip or the smaller host explains the result, center the finding on that simpler explanation.
2. **Make P1 and an ordinary peer read with P4's residual the first new controls.** They test whether discounting a flat peer contrast or limiting movement away from the query is sufficient. Their success would be informative even if curvature adds nothing. Match the P width, bridge, masks and active parameter count.
3. **Advance P3/P4 only if the curvature excess survives direct challenges.** Compare P3 with P1, P2, the equal-strength flat read and a second flat nonlinear chart. Compare P4 with P1 plus the **same** residual. A credible central result requires consistent paired evidence across subjects and seeds, including absolute stressed scores and inductive performance. If adding curvature affects only runtime or post-refit calibration, narrow the paper's claim accordingly.

## Immediate reproducibility experiment

**One separate CPU replay failed its strict loss check.** Source-side fold-0 BA and macro-F1 matched the archive, while CE differed by $1.11\times10^{-5}$ after restoring the exact state tensors. The 19 repository tests, eight additional unit tests and the 20 historical artifact checks passed. The separate check retains its original tolerance.

After explicit GPU approval, run the following from the workspace root to compare the original backend on the same 740 fitting-side validation trials. This is a frozen B0 checkpoint check with no optimizer steps. The next *learning* experiment is recommendation 1. The current historical runners always score outer subjects, so a source-only validation runner belongs in the separately approved implementation phase.

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 \
  ../EEG-MoCE/.venv-eegmoce-training/bin/python -B \
  research_audit/checks/validation_geometry.py ../EEG-MoCE \
  --device cuda:0 --archived-batch
```

## Deliverables

[Repository and computational trace](REPOSITORY_ANALYSIS.md) · [Mathematical analysis](MATHEMATICAL_ANALYSIS.md) · [Architecture comparison](ARCHITECTURE_COMPARISON.md) · [Novelty audit](NOVELTY_AUDIT.md) · [Proposed mechanism](PROPOSED_ATTENTION.md) · [Dataset and runtime](DATASET_AND_ENVIRONMENT_AUDIT.md) · [Experimental protocol](EXPERIMENTAL_PROTOCOL.md) · [Test report](TEST_REPORT.md) · [Implementation plan](IMPLEMENTATION_PLAN.md) · [Experiment commands](EXPERIMENT_COMMANDS.md) · [Machine-readable arm definitions](experiment_matrix.json)
