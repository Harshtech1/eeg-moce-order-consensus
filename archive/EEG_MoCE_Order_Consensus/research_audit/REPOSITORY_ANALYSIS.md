# Repository and executable EAV pipeline

The extracted project contains the experiment code and public-facing report. The adjacent reproduction workspace contains the actual release, raw inputs, environments, fold manifests, checkpoints and predictions. Both were available on 3 December 2026. This distinction changes the verification possible on this host.

| Name used here | Location from the workspace root |
|---|---|
| Project | `eeg-moce-interaction/` |
| Reproduction | `../EEG-MoCE/` |
| Release | `../EEG-MoCE/EEG-MoCE/`, Git `abf2a7ebc82ca0b86cced7914706865262e0ac42` |
| Paper | `../EEG-MoCE/zhou26w.pdf`, 21 pages. SHA-256 `b6ec317a85b589d231d899e6720d504b7cfc4197dd33c03ef6003348bb08e1ca` |
| Deliverables | `research_audit/` beside the extracted project |

## One trial through the model

Here `B` is the batch size, `k>0` is a squared Lorentz radius and sectional curvature is `−1/k`.

| Stage | Executable symbol | Input → output and operation |
|---|---|---|
| Join | `nets/functionals.py::load_multimodal_dataset` | Subject 1–42, common even sequence ID 2–200 across three streams. EEG supplies the class. The released loader can skip malformed files. The independent manifest and coverage checks therefore matter. Sessions are set to 1. |
| Normalize | `normalize_physio_signals`, `compute_channel_stats` | Compute per-electrode mean and population SD over time and all **outer fitting trials**, including inner validation. Apply to EEG only. `euler_align` exists but is absent from this EAV path. |
| EEG | `EEGEncoder` | `[B,30,2000] → [B,1,64,16]`. Temporal convolution, grouped cross-electrode convolution, pooling, depthwise temporal and pointwise convolutions, adaptive pooling. |
| Audio | `AudioEncoder`, `TemporalTransformer` | `[B,128,1024] → [B,1,64,16]`. Pointwise frequency mixing, three stride-2 temporal convolutions, adaptive length 64, two transformer layers with two heads. |
| Face | `VisionEncoder`, `TemporalTransformer` | `[B,603,35] → [B,1,64,16]`. Transpose AU channels, pointwise and stride-2 convolutions, adaptive pooling, temporal transformer and dropout. The 503 leading pad rows in the 5 fps input enter the encoder. |
| Individual experts | `HMultimodalNet._encode_modality` | L2-normalize each 16-vector, pad a time coordinate and project to its modality hyperboloid. `[B,1,64,17]` through domain BN and Lorentz ELU. Centroid pooling over windows of 8 gives `[B,1,8,17]`. `CustomLorentz.lorentz_flatten` concatenates the spatial parts and reconstructs time, giving `[B,129]`. |
| Common manifold | `HyperbolicFusionModule.project_to_unified_curvature` | Identity on equal radii, otherwise origin log, multiply by `sqrt(k_f/k_m)`, origin exp. `k_f=3/(Σ_m 1/k_m)` is copied into a buffer without gradient each forward. Stack to `[B,3,129]`. |
| Release fusion | `CurvatureAwareCrossAttention` twice | Four full-width heads per layer. Project each of Q/K/V to 64 spatial coordinates plus time. Mask self, normalize over two peers, Lorentz-normalize their weighted ambient sum, then normalize the head mean. `[B,3,129] → [B,3,65] → [B,3,65]`. Each layer applies `HypLayerNorm` to spatial coordinates and rebuilds time. No additive skip surrounds these fusion layers. |
| Readout | `HyperbolicFusionModule.forward`, `HypLinear`, `LorentzMLR` | Lorentz centroid across three queries, full-point linear spatial projection and relift `[B,65]`, signed distance to five learned hyperplanes `[B,5]`. Predictions use argmax. Pooling makes individual trial tokens unavailable to the classifier as separate outputs. |
| Target refit | `HMultimodalNet.domainadapt_finetune` | For each held-out subject, copy restored checkpoint, switch three domain BNs to `REFIT`, run all its unlabeled features, return to `BUFFER` and score. Only post-refit evaluation uses the target cohort’s moments. |

The fused sequence contains **three trial summaries**. Ordered updates are alternatives for processing the same trial. A claim about EEG leading speech or facial movement in physical time would require a different input alignment and experiment. [Pinned network](https://github.com/zhourunhe/EEG-MoCE/blob/abf2a7ebc82ca0b86cced7914706865262e0ac42/nets/HMultimodalNet.py)

## Source inventory and dependencies

The extracted tree contains 55 files including its ignore file. The following index covers its source, configuration, report and test families. Paths in this table are relative to the extracted project.

| Files | Role and entry points |
|---|---|
| `README.md`, `docs/{REPRODUCE,GEOMETRY,ORDER_CONSENSUS}.md`, `docs/UPSTREAM_CBCR_LICENSE.txt`, `.gitignore` | Protocol claims, equations, commands, upstream attribution and archive boundaries. The numerical artifacts live outside this export. |
| `configs/eav_released_code_baseline_v1.json`, `results/{released_code_baseline_v1,controlled_5fps_full_v1}_settings.json` | Template versus recorded run settings. Full drivers update template fields. Historical authorization flags have no bearing on a new run. |
| `scripts/monitor_eav_download.py`, `monitor_eav_extraction.py`, `inventory_eav_sources.py` | Progress monitors and `wav_info`/`video_info` source inventory. The inventory reconciles MATLAB trials, WAV and MP4 names and labels. |
| `scripts/pilot_eav_conversion.py`, `run_openface_pilot.py`, `validate_openface_pilot.py` | EEG filter, `audio` log-mel transform, OpenFace extraction and release-compatible pilot exports. |
| `scripts/convert_eav_full.py`, `verify_eav_conversion.py`, `report_eav_conversion.py` | Original-rate conversion, `quality` timestamp crop, source/output hashes, numeric checks, loader verification and subject/fold coverage. |
| `scripts/audit_eav_loader_inputs.py`, `check_eav_training_readiness.py`, `smoke_test_eav_model.py` | Input contract, actual runtime dependencies, quality review, device and one-batch checks. Several historical entrypoints write reports on execution. |
| `scripts/run_eav_short_debug.py`, `run_full_eav.py` | `run` extracts the released `MultimodalTrainer` class from its CLI module via AST and instruments the training step, early-stop restore, subject refit, timing and logits. Full driver writes a new attempt plus completion receipt per fold. |
| `analyses/eav_vision_5fps/{pilot,convert_full,paired_forward,run_debug,run_full}.py` | Pre-extraction resampling, QA, historical selection of five labeled held-out examples for a diagnostic, alternative data path and full training. `run_debug.run` differs from the original-rate function in data namespace and run label. |
| `reports/audit/{released_code_baseline_v1_monitor,controlled_5fps_full_v1_monitor}/audit.py` | Check every receipt, checkpoint tensor digest, restored predictions, target keys, class metrics and unlabeled refit metadata. `paired_audit` cross-checks original-rate keys/labels. |
| `analyses/eav_checkpoint_reset/evaluate.py` | `fold_predictions`, `compare_saved` compare independent and carried test-time copies from original-rate checkpoints. |
| `analyses/eav_released_code_v1/{analyze,complete_report}.py` | Subject, fold and pooled aggregates and completed historical report summaries. |
| `results/eav_original_rate_aggregate.csv`, `results/eav_vision_paired_summary.json` | Table inputs. Independent receipt replay and further metrics appear in the environment audit. |
| `analyses/eav_paper_protocol/{plot_eav_report.py,FINAL_EAV_REPORT.tex,FINAL_EAV_REPORT.pdf}` and `figures/*.png` | Report and seven figures covering workflow, validation fold 0, training by fold, adaptation metrics, subject deltas, fold scores and confusion. Source values take precedence over plot interpretation. |
| `scripts/geometry_attention.py` | `GeometryAttention`, `_distance2`, `_geodesic_pair`, origin exp/log, `install_geometry_attention`. Replaces only the first layer. |
| `scripts/order_consensus_attention.py` | `path_attention`, `_transfer`, `OrderConsensusAttention`, `install_interaction_attention`. Replaces both layers. |
| `scripts/run_geometry_eav.py`, `run_interaction_eav.py` | `configure_fold_model` installs the variant before optimizer creation. `run_fold` checks parameter assignments and atomically publishes completed folds. `load_geometry_checkpoint` separates aliased BN buffers before CPU reload. `interaction_model_factory` selects B5–B7 construction on train and restore. |
| `scripts/compare_geometry_runs.py`, `evaluate_geometry_stress.py` | `compare` requires matched subject/trial keys, seed and vision condition. `flatten_middle` and `replay_subject` replay identical checkpoint states under time-local degradation. |
| `tests/test_geometry_attention.py`, `test_geometry_reload.py`, `test_upstream_smoke.py`, `test_order_consensus.py` | Analytic geometry, fresh checkpoint load, EAV host integration, signed state routing, gradients and refit. All four modules ran with the adjacent release. |

In the release, `main-Multimodal.py` owns the CLI, fold loop, `MultimodalTrainer` and `sfuda_offline`. `nets/utils/data/__init__.py` owns `MultimodalDomainDataset`, `StratifiedMultimodalDataLoader` and its samplers. `nets/trainer.py` and `nets/callbacks.py` govern the minimum epochs and early stop. The active `AdaMomDomainSPDBatchNorm` selects `SPDBatchNormImpl` by domain ID, invoking `Geometry/hyperbolic/hyperboloid.py` and its Fréchet mean/gyrovector routines. The release also ships `GyroBNH.py` and vendored geoopt operations. The EAV network instantiates the domain BN from `nets/batchnorm.py`. `lib/lorentz/manifold.py` and `layers/{LModules,LMLR}.py` supply centroid, flatten, ELU, pooling and classifier operations.

## Evidence boundaries

All 55 extracted files matched their original ZIP entries byte-for-byte after the audit. The external release includes 77 tracked Python sources (15,919 lines including its vendored libraries), all parsed locally. The upstream working tree matches the pinned commit for tracked files. The archive includes untracked Python caches. Historical training source files shared by the export and sibling matched byte-for-byte. The adjacent archive includes the individual paired subject scores and both original audit monitors. [Subject-wise paired metrics](../../EEG-MoCE/reports/audit/controlled_5fps_full_v1_monitor/paired_subject_metrics.csv) Auditing a checkpoint and predictions establishes what the archived run produced. The authors’ Table 4 trial list, per-trial features, optimizer groups and exact aggregation remain unconfirmed. The proposed P family has an equation oracle and an implementation specification. It has no trainable EAV model or checkpoint in this workspace. [Environment audit](DATASET_AND_ENVIRONMENT_AUDIT.md) · [Test report](TEST_REPORT.md)
