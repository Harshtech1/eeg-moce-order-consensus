# Implementation plan and approval boundary

The implemented B family can be investigated immediately on CPU. The P-family modules, target-label separation in the trainer, multi-seed orchestration and GPU experiments are future work requiring approval. The current audit adds checks under `research_audit/checks/` only. The specifications below describe a new opt-in path around the pinned host.

## 1. Isolate selection and reproduce B0

- Start from `run_geometry_eav.configure_fold_model` and `run_interaction_eav.interaction_model_factory`. The authoritative B0 constructor returns the original `HMultimodalNet`. Keep the upstream tracked tree at its recorded commit and verify a clean tracked diff before construction.
- Implement fitting, validation and outer scoring as distinct operations. Only the scorer may join outer labels. Store trial and subject membership hashes, normalization moments, RNG policies and selected epoch. The existing `DebugTrainer.run` loads all splits and scores outer subjects unconditionally. A new validation-only entry point should never invoke that path verbatim.
- Separate `split_seed` from `init_seed`. Seed Python, NumPy, torch, CUDA and the sampler deterministically as declared. Instantiate common weights identically in every arm. Reuse the runner's RNG fork for plug-in parameters. The original `run_geometry_eav` output folder and provenance hardcode `seed42`.
- Reproduce one B0 development fold under each intended split policy. For the historical comparison, use the release's fit-wide EEG statistics. For grouped inner selection, use inner-training-only moments and make B0 follow that rule too. The existing archived seed-42 loss replay has a $1.11\times10^{-5}$ discrepancy. Preserve the strict check and compare the native device/backend and intermediate tensors before certifying a golden logit replay. That investigation is independent of the verified historical prediction-file audit.

## 2. Implement one transparent attention block after approval

Create a new opt-in module in a separate experiment workspace. Give its layer the existing `forward(modalities, curvatures, return_attn=False, verify_manifold=False)` compatibility surface plus an explicit presence mask at the host boundary. Keep one implementation of the common masked peer read and select P1/P2/P3 columns by configuration. P4 wraps the identical P3 candidate. Use the supplied manifold's current `k` on every call, including checkpoint replay.

- Input `[B,3,D+1]`. Recover origin tangent coordinates with the tested small-norm log. Split identity values to `[B,3,H,d]` and learn one dense bias-free key map. Smoothly cap key radii and use the same scale for all ablations.
- For two observed peers compute $e$ by subtraction. Compute both curved nested midpoints with normalized future-timelike sums. At positive radius these sums cannot be lightlike in exact arithmetic. Evaluate Lorentz norms and the small solves in float64 for the archive. Reuse `geometry_attention._log_origin` and `_geodesic_pair` where appropriate. Guard near-coincident pairs, exp overflow, dtype and positive-sheet membership. Measure the difference from an independent high-precision geodesic oracle. [Geometry code](../eeg-moce-interaction/scripts/geometry_attention.py) · [Numerical considerations](https://proceedings.mlr.press/v202/mishne23a.html)
- Solve `[B,H,3,2,2]` systems for P3/P4 or use the closed-form one-column update for P1/P2. Avoid dense $d\times d$ matrices. At small curvature excess a subtraction of nearly equal vectors can lose precision. Check the radial and large-radius limits, and accumulations across both layers. Conditioning of the Gram solve does not bound errors in the geometry maps.
- Compute the P4 residual at the **native input width** before the dimension bridge. Check the displacement bound and both identity cases. If $r$ grows, the maximum absolute displacement grows. Record ratios in radius units. Independently check the bridge and `HypLayerNorm` because both can discard information.
- Keep tensor-valued diagnostics out of the default timing path. Expose peer simplex weights, directional penalty strengths, angle, Gram spectrum, incremental read change and geodesic displacement. The existing host's `_compute_modality_contributions` expects `[B,H,3,3]` sensor weights. Return ordinary normalized peer weights there for compatibility, with a documented all-zero no-peer row. Those weights omit the feature operator and the residual. Keep operator diagnostics separate.

## 3. Make missingness real

The current host encodes all modalities then centers each domain in `SPDBatchNormImpl`. A fusion-only zero fill would let fabricated inputs influence a domain's refit.

1. Add a masked input adapter with acquisition-time flags, an explicit record of measured video/audio frames for corruption, and separate masks for “known missing” and “unknown degraded.”
2. Group rows by observed sensor before that sensor's encoder and domain BN. Skip empty groups. Route only observed keys and queries, and exclude absent rows from final `mid_point`. For one surviving modality retain its own transformed token. Declare all-missing examples abstentions and track coverage.
3. With all masks true, verify numerical parity with the corresponding unmasked model, BN state, optimizer and checkpoint. With an absent sensor, change all placeholder bytes arbitrarily and require identical logits, observed BN buffers and gradients. Compare all arms using the same explicit external mask policy, alongside each model’s historical dense-input behavior.
4. Test mixed presence within a batch and within a subject. During persistent-failure adaptation, no absent sensor may contribute a sample to refit. During clean-refit evaluation, restore once per subject and apply identical clean stats for the clean and corrupted pair.

## 4. Verification before scientific comparison

| Required evidence | Acceptance test |
|---|---|
| Construction and state | Both layers selected by family, shapes at 128→64→64, exact expected parameter counts, optimizer covers every trainable tensor once. Report which tensors have nonzero gradients from valid samples. |
| Geometry and attention | Positive time and Lorentz norm across radii, probabilities sum to one on valid peer sets, finite logits/gradients for identical, opposing, neutral and very small/large features. Validate Woodbury against dense solve and gradcheck in fp64. |
| Information preservation | Native-width P4 identity with no peers, identical-token identity and $d(X,Z)\le r\bar\rho$ with conflict. Verify influence on coordinates orthogonal to the disagreement span. Quantify compression at the subsequent bridge. |
| Batch and sensor robustness | Batches 1 and >1, reordered batches, all seven nonempty presence patterns plus abstention, NaN/missing placeholders bypassed before arithmetic, measured-span corruptions, deterministic eval in BUFFER mode. |
| Lifecycle | Train a synthetic mini-batch, serialize, rebuild a fresh CPU model and compare **all** buffers and logits. Repeat after subject refit on independent copies, check source model immutability and actual target-label exclusion. Use `load_geometry_checkpoint`'s buffer-alias handling and explicit constructor metadata. |
| Scientific controls | P1, P2, P3, P4 and the same-budget flat, scalar, strength and residual controls use identical parameter initialization, split and evaluation. Verify family-specific labels in every summary. The shared runner currently writes “EAV geometry experiment” even for peer-update arms. |

All additions must use a new immutable run namespace, with completed-fold hashes and atomic publication. Hash actual input files and split policies, not only the runner source. Assemble results under a new directory for each code revision, seed, fold, vision protocol and mask/perturbation policy. A different loader or runtime must get its own provenance.

## 5. Promotion sequence

First test B5, B6, B7 and one-step on fitting-side validation, checkpoint selection by validation CE. For the new family implement P1 and the cheap feature-strength control first. Add P2/P3 only after the equation oracle, source-side diagnostics and same-budget control are reproducible. Add P4 last, paired with the identical residual around P1. Freeze an architecture and its named alternative before outer evaluation. If the extra direction does little on validation or is explained by the scalar/flat controls, keep the simpler model. [Commands and prerequisites](EXPERIMENT_COMMANDS.md)
