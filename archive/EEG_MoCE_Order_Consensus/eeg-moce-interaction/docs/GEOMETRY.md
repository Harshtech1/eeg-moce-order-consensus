# Adaptive Euclidean and Lorentz attention for EAV

This extension changes the first cross-modal attention layer in the pinned EAV model. It compares two ways of using the other two sensors to reconstruct the value of the current sensor. A learned rule mixes the two representations separately for each trial, head and query modality. Training uses the archived cross-entropy objective. No additional labels are required.

## Where the layer lives

The reproduction imports the authors' model from a separate checkout. In `EEG-MoCE/nets/HMultimodalNet.py`, `HyperbolicFusionModule.forward` projects the three modality-specific experts onto one hyperboloid. `scripts/geometry_attention.py` replaces `fusion_module.cross_attention_layers[0]` at that point. The three encoders, subsequent cross-attention layer, head pooling, normalization and Lorentz classifier use the release implementation.

The pinned first layer computes the affinity `(2 k + 2 <Q,K>_L) / tau + prior` and normalizes an ambient sum of Lorentz values. Here `k > 0` is the **squared radius** and sectional curvature is `-1/k`. Equation 7 of the paper instead describes a squared geodesic distance. Both distances rank keys identically before applying priors, at fixed curvature and temperature, but their softmax probabilities can differ. With nonuniform priors even the final rankings can change.

## Two reads of the same peers

Each head reuses the original learned Q/K/V projections. The flat branch takes the origin logarithm of Q, K and V, applies a dot-product affinity to Q and K, and takes the weighted arithmetic mean of the two other modalities' tangent values. The curved branch scores the same peers with `-d_geo(Q,K)^2 / (2 tau)` and the same source prior. Each branch uses the query-modality curvature-scaled temperature from the release, with a positive floor. The source curvature prior and scale use the release's detach convention.

For a pair of values A, B with weights (1-w,w), the curved output lies at fraction w of the geodesic segment from A to B. This point minimizes the weighted sum of squared intrinsic distances to those two values. To see why, let D be the distance between the two peers and let a and b be the distances from any candidate to the peers. The triangle inequality gives a+b ≥ D, and (1−w)a² + wb² ≥ w(1−w)(a+b)². At distance wD along the joining geodesic, both bounds hold with equality. The two-source property follows from EAV's three sensors and the exclusion of self-attention. The implementation evaluates the coincident-point limit smoothly and uses a stable ratio of hyperbolic sines.

Write e for the flat read, h for the origin logarithm of the curved read, and a for the origin logarithm of the query's own projected V. Per head the gate computes

```text
D_E = ||a - e||²
D_H = ||a - h||²
g   = sigmoid(b + softplus(s) * (D_E - D_H) / (D_E + D_H + eps))
z   = Exp_origin((1 - g) e + g h)
```

The bias b and slope parameter s are learned once per head. Initialization uses zero bias and unit positive slope. Under equal errors the initial mix is 50/50. Better reconstruction by the curved peer read increases its weight, conditional on the bias. This is a specific inductive assumption. A corrupted query can reward the wrong branch, and complementary cues can be valuable even when they disagree. Paired sensor degradation experiments directly test those two failure modes. Geometry weights quantify the model's preference and require separate validation before any reliability interpretation.

The adaptive variant adds eight trainable scalars across four heads. The projected values feeding both reads come from the modality experts. All first-layer variants feed the original hyperbolic second layer and classifier.

## Run the code

If your working reproduction already has a checked-out `EEG-MoCE/`, converted trials and the fold manifests, copy the new scripts and tests into that project root, or put those inputs under the corresponding paths in this copy. For a fresh project follow the [original setup and conversion guide](REPRODUCE.md). The required upstream revision is `abf2a7ebc82ca0b86cced7914706865262e0ac42`.

Run the standalone tests and the real-model synthetic integration test with the checkout at `./EEG-MoCE/`. For an existing checkout elsewhere, set `EEG_MOCE_UPSTREAM` to its path for the tests.

```bash
OMP_NUM_THREADS=2 python -m unittest discover -s tests -v
```

Use the EAV training environment and the converted 5 fps inputs for the following commands. Each command runs fold 0 at the archived full training budget, up to 100 epochs with early stopping. Each arm receives distinct output and checkpoint directories.

```bash
python scripts/run_geometry_eav.py --vision 5fps --mode upstream --fold 0
python scripts/run_geometry_eav.py --vision 5fps --mode adaptive --fold 0
```

With a verified historical 5 fps run in hand, its saved trials can serve as the matched reference. The tables in the uploaded archive alone contain only aggregate scores. To run a complete ten-fold arm, replace `--fold 0` with `--fold all`. For an independent replication of the experiment at original camera rate, use `--vision original` for every arm.

| First-layer mode | Comparison |
| --- | --- |
| `upstream` | Authors' released scoring, aggregation and parameterization |
| `euclidean` | Flat dot-product attention and arithmetic value mean only |
| `hyperbolic` | Intrinsic Lorentz-distance attention and two-point geodesic value mean only |
| `fixed` | Each branch gets weight 0.5 |
| `static` | One learned, trial-independent mixture per head |
| `adaptive` | Agreement-based flat/curved mixture per query, head and trial |
| `flat_control` | The same adaptive gate, Q/K/V and parameter count, with flat squared-distance scoring and arithmetic pooling for the second branch |

The single-branch variants set their mixing weights to 0 or 1. The implementation evaluates both candidate reads for these ablations so that identical branch diagnostics are available. Use the released model and the adaptive model for an end-to-end deployment cost comparison on the target device. Added parameter count alone cannot establish inference speed.

To compare a completed ten-fold pair, run the following command. Add `--allow-partial` to inspect a matched pilot fold. Use a new output directory for each pair.

```bash
python scripts/compare_geometry_runs.py \
  --baseline experiments/eav_geometry/5fps/upstream/seed42 \
  --variant experiments/eav_geometry/5fps/adaptive/seed42 \
  --output comparisons/5fps_adaptive_vs_release
```

The comparison writes per-subject changes, mean metric differences in percentage points, and descriptive percentile intervals from paired subject resampling. These intervals condition on the fitted folds. They do not quantify retraining variability. The runner follows the existing subject-disjoint outer folds, a trial-level inner validation split and seed 42. Each held-out subject's inputs refit normalization statistics on a separate model copy for the post-adaptation score. Pre-adaptation results are available from the same checkpoint.

## Replay sensor degradation from a checkpoint

Score the trained model after replacing the middle half of one sensor's measured time span with that trial's temporal mean for each channel, frequency bin or facial action unit. This deterministic test removes temporal variation while retaining the other two streams. It preserves the leading video padding and trailing audio padding. The vision condition supports the controlled 5 fps data, whose 100 measured frames are known.

```bash
python scripts/evaluate_geometry_stress.py \
  --run experiments/eav_geometry/5fps/adaptive/seed42 \
  --modality vision --fold 0 --output comparisons/adaptive_5fps_vision_fold0
```

Repeat for the upstream arm and for `eeg` and `audio`, using a distinct output per arm and condition. Choose `--fold all` for the complete cohort. The evaluator verifies the clean replay and scores clean and degraded trials under the same normalization state. For post-adaptation evaluation it refits on the subject's clean unlabeled trials. This tests a sensor degradation *after a clean adaptation period*. The evaluator writes prediction directories accepted by the paired comparison command. Use `--allow-condition-change` for explicit within-arm clean-to-degraded comparisons, and `--allow-partial` for a one-fold pilot.

## Local verification

The synthetic CPU checks used the pinned model, PyTorch 2.6.0+cpu, float64 and the EAV input shapes. The four-head configuration has 186,702 trainable parameters for the release and 186,710 for adaptive fusion. Checks cover finite logits and gradients, optimizer coverage, restoring a checkpoint and refitting domain normalization on an independent copy. The analytic geometry tests include coincident points and non-unit radii. The included tests can be rerun with the command above. Clean and degraded held-out EAV metrics require the converted trials and trained fold checkpoints.

## Evidence to collect

Use post-adaptation subject-mean macro-F1 at 5 fps as the primary outcome for comparison with the archived 75.87%. Track balanced accuracy and both pre-adaptation metrics. Select the design and experimental settings using fitting data. Use the complete held-out cohort once for the agreed evaluation.

- Compare adaptive against the release and each single branch. A benefit over the release alone may come entirely from intrinsic distance or pooling.
- Compare adaptive against the learned static blend to test whether trial conditioning helps.
- Compare adaptive against the parameter-matched flat control to test whether curvature contributes beyond a second distance-based read.
- For each degraded modality report absolute performance and the drop from clean for the same subjects. Show the worst condition as well as the mean. Inspect whether the gate's response matches the direction of the observed performance change.

For diagnostics call `first_layer.details(common_tokens, modality_k)` on the actual first-layer inputs. It returns `gate[B,H,3,1]` and per-branch source weights `[B,H,3,3]`. Larger gate values favor the curved read in `adaptive`. In `flat_control` that slot is the second flat branch. The returned effective attention matrix is a routing summary. Intrinsic interpolation and the learned gate make it unsuitable as an additive attribution of class logits.

## Published and archived references

- Zhou et al., EEG-MoCE, ICML 2026. Sections 3.1–3.2, Tables 4 and 7, and Appendix A.3.2. [Paper](https://proceedings.mlr.press/v306/zhou26w.html) · [Pinned source](https://github.com/zhourunhe/EEG-MoCE/blob/abf2a7ebc82ca0b86cced7914706865262e0ac42/nets/HMultimodalNet.py)
- Gülçehre et al., Hyperbolic Attention Networks, ICLR 2019. Distance-based attention and hyperbolic aggregation predate this extension. [Paper](https://arxiv.org/abs/1805.09786)
- Law et al., Lorentzian Distance Learning for Hyperbolic Representations, ICML 2019. The paper establishes the closed-form centroid for squared Lorentzian chordal dissimilarity. [Paper](https://proceedings.mlr.press/v97/law19a.html)
- FEMMER uses utterance-conditioned routing across geometries in multimodal emotion recognition. The specific hypothesis here concerns within-trial agreement with sensors withheld from the peer aggregation. [Paper](https://doi.org/10.1016/j.eswa.2026.134872)
- The archived original-rate and 5 fps subject-mean results are available in the [paired summary](../results/eav_vision_paired_summary.json). The historical report and figures describe EEG-MoCE prior to this extension.
