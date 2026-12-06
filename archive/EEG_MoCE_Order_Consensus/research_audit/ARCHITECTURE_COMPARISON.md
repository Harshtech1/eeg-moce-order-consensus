# Experiment configuration matrix

Use 5 fps EAV, four heads, the same modality encoders, domain BN, two fusion stages, class head and folds. The historical reference is a full B0 run. B1–B7 are executable variants with CPU coverage. P1–P4 are specifications with an equation-level oracle. The five-seed and validation-only protocols require runner work detailed in the implementation plan.

| ID | Fusion constructor or specification | Replaced layers | Parameters | Comparison target |
|---|---|---|---:|---|
| B0 | `run_geometry_eav.py --mode upstream`, untouched `CurvatureAwareCrossAttention` | Neither | 186,702 | Released EAV anchor. Original-rate B0 is an independent preprocessing condition. |
| B1 | `run_geometry_eav.py --mode euclidean` | First | 186,702 | Dot-product and arithmetic value read in origin tangent coordinates with the shared prior. |
| B2 | `run_geometry_eav.py --mode hyperbolic` | First | 186,702 | Intrinsic squared distance and two-point geodesic value read. |
| B3 | `run_geometry_eav.py --mode static` | First | 186,706 | Learned trial-independent weight per head. `fixed` uses exactly 0.5 and 186,702 parameters. |
| B4 | `run_geometry_eav.py --mode adaptive` | First | 186,710 | Relative agreement with withheld query value determines the weight in each head. |
| B5 | `run_interaction_eav.py --mode order_consensus` | Both | 95,627 | Signed neutral-centered consensus with 8 latent states per head. |
| B6 | `run_interaction_eav.py --mode matched_mass` | Both | 95,627 | Same feasible transfer mass on identical input kernels, mean-effect directions. |
| B7 | `run_interaction_eav.py --mode query_skip` | Both | 95,635 | Learned per-head mixture of query distribution and one-step read. This arm replaces the consensus correction. |
| P1 | Flat peer-contrast column `ψ(e)` | Both | 64,843 design budget | Test a simple feature-wise read. The Euclidean path difference simplifies exactly. |
| P2 | Hyperbolic ordered-midpoint column `ψ(h)` | Both | 64,843 design budget | Test whether a single intrinsic path discrepancy is sufficient. |
| P3 | Columns `ψ(e), ψ(h−e)` | Both | 64,843 design budget | Test an independent direction for the curved excess. |
| P4 | P3 plus bounded geodesic update from the original token | Both | 64,843 design budget | Isolate the contribution of query preservation. |

Counts for B0–B7 were obtained by constructing float64 models with 42 domain IDs on CPU and counting deduplicated trainable parameters. The common host outside the replaced pair has 36,171. B0's archived fold-0 optimizer groups also total 186,702. P counts assume two bias-free key maps of widths 128 and 64, one bias-free 128→64 bridge, identity values and zero extra learned residual scalars. Check active gradient coverage after implementation. The budget is not a measurement of an instantiated P model. [Release runner](../eeg-moce-interaction/scripts/run_geometry_eav.py) · [B5–B7 runner](../eeg-moce-interaction/scripts/run_interaction_eav.py)

## Controls that can falsify the mechanism

| Control | Exact change | Confound it addresses |
|---|---|---|
| Existing `one_step`, `two_step`, `mean_interaction` | Same state-bank architecture as B5, 95,627 parameters in each. Use the one-step average, ordinary average of composed orders, or feasible transfer of the mean signed change. | Extra capacity, multiple propagation steps and general mixed effects. |
| Existing `flat_control` | Retain the learned B4 gate, common projections and 186,710 parameters. Replace its second branch with flat squared distance and arithmetic pooling. | Two candidate reads and dynamic gating without curvature. |
| Projected dot-product at P width | Use the **same** learned keys for logits $s_i^\top s_j/\sqrt d$, identity values, bridge, head blocks and identical depth. Every learned tensor participates. | Same-budget conventional attention. A dummy unused parameter pad would fail this control. |
| Reliability-only | Apply the common normalized $\rho$ read with $U$ empty. Compare learned keys versus fixed mask-only weights. | Gains from geometric proximity or missingness alone. |
| Strength-matched P1 | Replace the second column by $\|\psi(c)\|$ times the normalized first. If the first is zero, use the second as the only direction. Matches $\mathrm{tr}(UU^\top)$ at fixed inputs. | More total shrinkage versus identifying a new direction. |
| Scalar output-length control | For the same $b,U$ return $\|A b\|\,b/\|b\|$, with a zero branch when $b=0$. | Same output length and parameters, original direction. |
| Two flat columns | Keep $e$. Compute a second excess using the Euclidean ordered endpoints $z_{12},z_{21}$ and the fixed radial chart $f(z)=z[1+\|z\|^2/(r^2+\|z\|^2)]$. Set $c_\text{flat}=4(f(z_{12})-f(z_{21}))-e$. | Nonlinear coordinate distortion versus hyperbolic midpoints. This is parameter-matched. Profile the unequal cost. |
| P1 plus residual and ordinary read plus residual | Use the identical P4 anchor, $\bar\rho$, displacement bound and width bridge around P1 and the reliability-only read. | A benefit from bounding query displacement alone. |
| Depth and width checks | Run the winning rule and its same-family null at **identical** layer positions. For a cross-family attribution also compare first layer only with B1–B4, or implement both-layer versions of the strongest B control. | Baseline attention modules differ by more than 90,000 weights. B1–B4 modify a different depth from B5 and P. |
| Frozen-kernel or frozen-key replay | Change only the read rule for a trained checkpoint on fitting-side validation inputs. Separately train each full arm. | Same-input equality of a mass/trace budget does not guarantee equal realized budgets after retraining. |

A lower-cost first stage can eliminate the P family if the second column is inactive. Run the full five-seed schedule only on the shortlisted hypothesis, its strongest same-budget null and B0. Pre-register which secondary ablations are diagnostic. Keep deployment performance and the causal contrast between rules as separate estimands. [Evaluation and selection](EXPERIMENTAL_PROTOCOL.md) · [Equations](PROPOSED_ATTENTION.md)
