# CPU verification and failed replay check

## Outcomes

| Executed check | Passed | Failed | Skipped | Evidence |
|---|---:|---:|---:|---|
| Existing unittest suite with pinned release and training venv | 19 | 0 | 0 | `test_geometry_attention` 7, `test_geometry_reload` 1, `test_order_consensus` 10, `test_upstream_smoke` 1. |
| Additional synthetic and equation-level unittests | 8 | 0 | 0 | `checks/test_cpu_audit.py`, five host/encoder-based checks and three small mathematical fixtures. |
| Historical fold receipt checks | 20 | 0 | 0 | `checks/verify_archive.py` reads the two ten-fold B0 archives. These are artifact checks, not new trained folds. |
| Fold-0 fitting-side validation replay to a CE tolerance of $10^{-8}$ | 0 | 1 | 0 | B0 classifications agree at the measured aggregate level. The scalar loss fails the strict absolute tolerance. |

**27 unit tests passed, 0 failed, 0 skipped. One separate numerical replay check failed.** The earlier run in the extracted folder alone skipped three integration tests. Setting `EEG_MOCE_UPSTREAM` to the real sibling checkout and using its existing venv enabled all three. No original tests or source files were edited. There was no GPU training, model selection search or new cross-validation run. [Commands](EXPERIMENT_COMMANDS.md)

## What the passing tests establish

| Property | Actual verification | Limit |
|---|---|---|
| Forward/backward | Existing integration tests use the release encoders, `[4,30,2000]` EEG, `[4,128,1024]` audio and `[4,603,35]` face, five logits, CE backward, optimizer assignments and a synthetic optimizer step. B5 tests both installed layers. | A finite gradient somewhere in a layer does not imply every state or peer contributes to decisions. Three BN `std` tensors are known inactive. |
| Conservation / geometry | B5 path tests exercise broadcasting, peer exchange, finite-difference gradients, feasible gain/loss, neutral reference, saturation and disagreement veto. Existing geometry tests cover unequal radii, equal points and float32 gradients. Host checks verify time positivity and the Lorentz constraint. | Finite fixtures do not establish fp16 safety or stability at arbitrary radii. |
| Identity and conflict | Additional B5 identical-token test produces equal query-row distributions. The uniform-reset calculation reproduces $(40/49)u+(9/49)p$. `test_disagreement_removes_correction` exhibits a nonzero average change that B5 vetoes. | B5 does not implement a guaranteed identity skip. Agreement can be wrong. |
| Missing and corrupt observations | On all three sensors individually, `flatten_middle` or a zero-filled dense tensor yields finite logits at full EAV dimensions. Passing `None` for audio is rejected. | Numerical survival of a placeholder is not native missingness or accuracy under sensor loss. No trained variant robustness claim follows. |
| Batch dependence | Fixed B5 in BUFFER/eval mode agrees for a singleton versus its row in a batch of four, and for reversed batch order, to $10^{-10}$ absolute. | REFIT intentionally depends on the set of calibration trials. The reproducible unit check uses synthetic data and one domain. |
| Restore and adaptation | The release and adaptive models support a synthetic optimizer step and unlabeled refit. `test_geometry_reload` restores into a **fresh** model and compares state tensors and logits. B5's test reloads into a modified deep copy, compares logits exactly and verifies a separate refit changes running buffers while the reference remains fixed. | Fresh-process B5 restoration under the full receipted runner and P-family adaptation remain future integration cases. |
| Proposed equation checks | Float64 fixtures test peer exchange, radial degeneracy, flat limit, three-way difference, Woodbury solve, untouched orthogonal component and a scalar-mixture counterexample. A hook obtains real encoder outputs `[4,3,129]` from EAV-shaped synthetic inputs. The identity-key arithmetic for one query gives finite gradients, normalized peer weights, positive-sheet output and displacement bounded by $r$. A zero residual step returns the anchor. | This arithmetic oracle has no trainable P model, classifier training path or production masking. P end-to-end reload, refit, all mask patterns and stressed classification remain unverified. |

With a single B5 random initialization (seed 74), mean TV between consensus and one-step weights over 48 trial/head/query tuples was **0.00009190** in layer one and **0.01588898** in layer two. The maxima were 0.00023927 and 0.02831578. This is a signal to examine trained routing by layer. It has no accuracy interpretation.

For the explicit three-dimensional fixture, the norm of the curved excess is 0.33782098 at radius 1 and $3.91368\times10^{-7}$ at radius 1000. Its anchored three-input finite-difference norm is 0.11239623. The joint read lies 0.10157710 outside the fixed-value scalar-read line and 0.00818109 outside the affine line through the flat-only and hyperbolic-only readings. These establish counterexamples to restricted reductions. [Equation checks](checks/test_cpu_audit.py) · [Derivation and limitations](PROPOSED_ATTENTION.md)

## A validation experiment on real encoder outputs

The diagnostic loaded the **archived 5 fps B0 fold-0 checkpoint**, verified its file hash and state tensors, and reconstructed 740 inner-validation trials from its 37 fitting subjects. It never loaded the outer subjects' sensor data or labels. It measured the proposed terms at the input to the first fusion layer using the identity key map and four 32-dimensional blocks. It did not change B0's logits, train a new attention layer or use these labels to choose a design.

| Pooled percentile over 8,880 trial/query/head tuples | $\|c\|/\|e\|$ | $\|c_\perp\|/\|e\|$ | $\|(A_3-A_1)b\|/\|b\|$ |
|---|---:|---:|---:|
| 50th | 0.058711 | 0.015290 | 0.000286 |
| 90th | 0.089699 | 0.033854 | 0.001035 |
| 99th | 0.120441 | 0.048374 | 0.002672 |

The median curvature excess is about 5.87% of the flat contrast, but its incremental effect on the read is **0.0286% of the message norm**. Even the 99th percentile is about 0.267%. The second column enters the penalty quadratically, so an observable path difference can therefore have little influence on values. These are provisional geometric diagnostics of the B0 representation at fixed keys. They are neither participant-level confidence intervals nor P3 performance metrics.

**Replay discrepancy.** The CPU check reproduced archived best-epoch validation BA **0.772972972973** and macro-F1 **0.767719087417**. CPU cross-entropy was **0.655700137506**, versus **0.655711204150** in the archive, an absolute difference of **0.000011066644**. The check intentionally exits nonzero. Per-subject batches, disabling the PyTorch attention fast path, and rebuilding the original 740-trial batch in its original order with release-computed EEG moments all gave the same discrepancy. CPU model tensors matched the saved state. The archive lacks validation logits for a per-trial loss comparison. Backend, historical forward state and reconstruction are still possible explanations. The retained check guards against incorrectly claiming an exact validation replay. The independent receipt audit of saved *outer* logits and summary metrics passed on all 20 folds. [Replay diagnostic](checks/validation_geometry.py) · [Independent receipt audit](checks/verify_archive.py)

## Measured CPU cost of the existing models

One synthetic trial, two CPU threads, float64, `eval()`, ten warmups and 50 measured forwards per scope on this host. Fusion-only timing begins at the three encoded modality points and includes transfer, both attention layers, normalization, pooling and output projection. Whole-model timing includes the classifier. The standard forward omits optional contribution diagnostics and additional manifold verification. These measurements cover one process run. The p95 illustrates scheduling variability.

| Arm | Whole-model median / p95 ms | Fusion median / p95 ms | Registered whole / fusion MFLOPs |
|---|---:|---:|---:|
| B0 | 6.830 / 7.720 | 1.321 / 1.847 | 89.707 / 0.918 |
| B1 | 7.058 / 9.558 | 1.103 / 1.127 | 89.700 / 0.910 |
| B2 | 7.820 / 10.214 | 1.051 / 1.520 | 89.700 / 0.910 |
| B3 | 7.880 / 9.977 | 1.104 / 1.253 | 89.700 / 0.910 |
| B4 | 6.825 / 11.907 | 1.102 / 1.160 | 89.700 / 0.910 |
| B5 | 6.322 / 9.246 | 0.253 / 0.263 | 89.173 / 0.383 |
| B6 | 6.728 / 7.765 | 0.286 / 0.294 | 89.173 / 0.383 |
| B7 | 6.414 / 11.857 | 0.210 / 0.215 | 89.160 / 0.371 |

PyTorch `FlopCounterMode` registered `aten.addmm`, `aten.bmm`, `aten.convolution` and `aten.mm` on this route. Counts omit elementwise, transcendental, normalization and opaque fused work. Equal displayed counts across geometry arms do not establish equal total FLOPs. The faster B5 fusion median translates into a much smaller difference in whole-model median. No P-family, GPU throughput or clinical deployment latency is implied. [Reproducible CPU profile](checks/profile_cpu.py)
