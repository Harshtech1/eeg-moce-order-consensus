# Order-consensus attention for EEG, audio and face

**Research question.** For an EEG query, does an audio–face interaction help most when its effect survives reversing the order in which the two peer updates are applied? The query can equally be audio or face. The composition orders are alternative ways to compute a feature within one trial. They have no prescribed temporal or physiological interpretation.

**Validation status.** The operator is implemented for the pinned EEG-MoCE release. CPU tests use synthetic EAV-shaped inputs. Held-out EAV accuracy, macro-F1, latency and corruption robustness await measurement.

## What is attended to

Each head has a learned bank of eight value vectors. The current modality produces an initial distribution p over their indices. Each of its two peers, on the same trial, produces an 8×8 row-stochastic matrix, A or B, whose rows specify where attention can move. The attention weights are the final state probabilities; the resulting feature is a weighted read of the value bank. Latent states have no assigned correspondence to emotions, brain states or sensors.

The input linear maps operate on the spatial coordinates of the aligned upstream features. Each peer kernel is a row-wise softmax of bias-free feature logits plus a fixed diagonal prior. The kernel R for an all-zero spatial token stays fixed during training. With S states its diagonal is 1/2 and its off-diagonal entries are 1/[2(S−1)]. This reference makes an algebraically neutral peer explicit. A real sensor failure need not encode to R.

## The attention rule

Let b=(pA+pB)/2 be the one-step read. Define

```text
x = p(A−R)(B−R)
y = p(B−R)(A−R)
```

For instance, x expands to pAB − pAR − pRB + pRR. The three subtractions/additions compare the two-peer computation to the same order with one or both peers replaced by their neutral kernel. This isolates the mixed change at the layer. For each state i compute the quantities below.

```text
gain_i = min(max(x_i,0), max(y_i,0))
loss_i = min(max(−x_i,0), max(−y_i,0), b_i)
m      = min(sum(gain), sum(loss))
w      = b + m (gain/sum(gain) − loss/sum(loss))
```

A zero-sum gain or loss vector contributes zero. The gain and loss supports are disjoint. Total deposits equal total withdrawals, and each withdrawal is bounded by b_i. Hence w stays on the probability simplex up to numerical roundoff. Swapping the peers leaves w invariant. When either peer equals R, both mixed changes vanish and w=b. A disagreement about one destination vetoes its extra change; it does not discard the other destinations or either peer's one-step contribution.

The selected experiment replaces both cross-modal attention layers. It keeps the original single-sensor encoders and the host curvature-transfer, pooling, normalization and classifier interfaces. Head outputs are combined into spatial features and lifted back to the host hyperboloid. No query–key dot product, manifold distance or blend between geometries enters the new cross-modal scoring rule. Within-sensor temporal encoders retain their original implementation.

## A hand-checkable case

All entries are rational. Take p=(2,1,1)/4, R with diagonal 1/2 and off-diagonal 1/4, and these two kernels.

```text
A = [[2,4,2], [2,5,1], [2,3,3]] / 8
B = [[1,2,1], [1,1,2], [1,1,2]] / 4
```

| Object | Values multiplied by 64 |
| --- | --- |
| pA | (16, 32, 16) |
| pB | (16, 24, 24) |
| b | (16, 28, 20) |
| Mixed change in A then B order | (2, −5, 3) |
| Mixed change in B then A order | (2, −1, −1) |
| Final state attention | (17, 27, 20) |

Both peers separately assign state 1 exactly 16/64. Every scalar mixture of those same two reads assigns it 16/64 too. The new operator moves 1/64 from state 2 to state 1 and leaves state 3 unchanged because the orders disagree there. This distinguishes the specific rule from scalar mixing of its two one-step distributions. A sufficiently expressive general attention network could learn the same function.

## What prior work establishes

A targeted literature check on 2 December 2026 covered composite multimodal diffusion, order-sensitive graph propagation for EEG emotion recognition, peer-residual agreement, signed limiting and mass-conserving corrections. This is a bounded comparison, not an exhaustive literature or patent search.

| Published precedent | Relevant overlap | Specific distinction to test here |
| --- | --- | --- |
| Shnitzer et al., *Recovering Hidden Components in Multimodal Data with Composite Diffusion Operators* (2019) | Compositions of multimodal diffusion operators recover common and differential structure. | The matrices here act within a single trial on learned attention states, with explicit neutral substitutions and a bounded transfer across value-bank indices. |
| Sun et al., *CSTO-Net* (2026) | Both orders of EEG-view propagation and their discrepancy are used in emotion recognition. | The proposed rule vetoes a particular state change when the orders disagree about its sign. |
| Chen et al., *Learning from Unverified Peers via Shared Residual Distillation* (2026 preprint) | Compares control-relative changes in prediction distributions and retains conservative, directionally shared adjustments. | Here the two adjustments are mixed effects of the same two sensors composed in opposite orders, used inside the predictor at inference. |
| LeVeque, *Finite Volume Methods for Hyperbolic Problems* (2002), and Zalesak (1979) | The signed minimum of agreeing changes and bounded conservative transfers have classical precedents. | The proposal uses these as selection constraints over the latent-state probabilities, without claiming invention of the limiter. |

Sources: [Shnitzer et al.](https://doi.org/10.1137/18M1218157) · [CSTO-Net](https://pubmed.ncbi.nlm.nih.gov/42887547/) · [Shared Residual Distillation](https://arxiv.org/abs/2610.22080) · [LeVeque's limiter notes](https://staff.washington.edu/rjl/classes/am586s2015/_static/am586s15-3.pdf) · [Zalesak](https://doi.org/10.1016/0021-9991(79)90051-2) · [EEG-MoCE](https://proceedings.mlr.press/v306/zhou26w.html)

These precedents rule out a claim that operator composition or same-sign residual selection is new. Our candidate contribution is the inferential rule coupling both orders of a neutral-centered sensor interaction to a feasible redistribution of state attention. Scientific value depends on whether this constraint improves a matched comparison.

## Running the comparison

The repository uses the external authors' checkout at commit `abf2a7ebc82ca0b86cced7914706865262e0ac42`. Use `docs/REPRODUCE.md` for its setup and the authorized EAV preprocessing. In an already prepared reproduction, put the new scripts under the same project root, keeping the existing data and audit folders in place. From that root, run:

```bash
OMP_NUM_THREADS=2 python -m unittest discover -s tests -v
python scripts/run_interaction_eav.py --vision 5fps --mode order_consensus --fold 0
python scripts/run_interaction_eav.py --vision 5fps --mode matched_mass --fold 0
```

The full EAV experiment uses the existing CUDA driver, one seed (42), and ten subject-disjoint outer folds. Fold 0 is a full-budget pilot. Pass `--fold all` for ten folds per arm. The CPU smoke tests accept `EEG_MOCE_UPSTREAM=/path/to/EEG-MoCE` for an alternate source checkout. The updated training script writes experiments under `experiments/eav_interaction/5fps/<mode>/seed42`.

| Mode | What the comparison tests |
| --- | --- |
| `upstream` | Released EEG-MoCE architecture and protocol |
| `one_step` | Average single-peer updates |
| `two_step` | Average of the two ordinary composition orders |
| `mean_interaction` | Average signed mixed change followed by a feasible transfer |
| `matched_mass` | Same feasible amount as the consensus read on identical p,A,B, distributed in the mean-interaction directions |
| `query_skip` | Learned per-head mixture of one-step attention and the original query distribution |
| `order_consensus` | Signed agreement across orders plus bounded redistribution |

The four-head CPU configuration has 95,627 trainable parameters in the one-step, two-step, mean-interaction, matched-mass and order-consensus arms. The query-skip arm has 95,635. The original host has 186,702. Attribution to the rule comes from comparisons within the new architecture. For `matched_mass`, the budget equality holds for fixed kernels and query. Independently trained arms can learn different kernels and different realized transfer sizes.

```bash
python scripts/compare_geometry_runs.py \
  --baseline experiments/eav_interaction/5fps/matched_mass/seed42 \
  --variant experiments/eav_interaction/5fps/order_consensus/seed42 \
  --output comparisons/consensus_vs_matched_mass

python scripts/evaluate_geometry_stress.py \
  --run experiments/eav_interaction/5fps/order_consensus/seed42 \
  --modality vision --fold all --output comparisons/consensus_vision_stress
```

For a matched partial-fold comparison add `--allow-partial`. Score each trained arm under the same clean and degraded conditions. The stress script also supports EEG and audio. It changes the middle half of valid samples per channel and refits post-adaptation normalization using clean held-out-subject data. See `docs/GEOMETRY.md` for the shared data protocol and evaluation utilities.

## Decision criterion and failure cases

Choose the design using fitting data and keep the same validation, test subjects and BN protocol across all arms. Use subject-mean post-adaptation macro-F1 as the primary EAV endpoint. Report the paired difference and its descriptive subject bootstrap interval against the release, matched-mass and query-skip arms. Also report pre-adaptation macro-F1, balanced accuracy, and the clean-to-degraded change, separately by sensor. Robustness needs both the stressed absolute score and the drop from clean. Gate further development on an advantage over both the matched-mass and query-skip comparisons.

To diagnose the mechanism, use `layer.details(points)` to inspect state weights, query weights, one-step weights and total variation mass moved. Inside `return_contributions=True` the legacy modality fields carry relative sensitivities to replacing a peer kernel by R. The actual attention weights index the learned state bank. Neither output is a causal sensor attribution.

Two wrong peer updates can agree. Also, if both kernels are the same uniform reset, a centered interaction can partly copy the original query. For eight states the correction yields (40/49) times the uniform distribution plus (9/49) times the original query, even though the peers carry no trial-specific information. This is why beating a one-step fusion baseline alone is insufficient. To claim a representation-quality benefit independent of the trained classifier, add a frozen-feature test with the same linear probe and subject splits.
