# What each attention operator computes

Let $x=(x_0,x_s)$, $\langle x,y\rangle_L=-x_0y_0+x_s^\top y_s$, $r=\sqrt{k}$. Valid positive-sheet points satisfy $\langle x,x\rangle_L=-k$ and $x_0>0$. The intrinsic distance is $d(x,y)=r\,\mathrm{acosh}(-\langle x,y\rangle_L/k)$. Each query in this project has two peers. Attention over sensors and attention over learned value-bank indices have different sample spaces.

## The release and its geometric comparators

**B0.** In `CurvatureAwareCrossAttention.forward` each head uses `HypLinear` Q/K/V maps. The score for query $i$, peer $j$ is, omitting epsilons,

$$
s_{ij}=\{2k_f+2\langle Q_i,K_j\rangle_L\}/\tau_i+
  \lambda\,\log(1/k_j),\qquad \tau_i=\tau_0/\sqrt{1/k_i}.
$$

Only the first layer adds the prior. Both layers temperature-scale by query modality. `base_temperature` is trainable and unconstrained in B0. The three modality radii are global learned scalars. The code detaches them in the prior and temperature, while encoder/manifold computations still depend on them. They do not measure a sensor's reliability on the current trial.

Since $\langle Q,K\rangle_L=-k_f\cosh(d/r_f)$, the score numerator is $-2k_f(\cosh(d/r_f)-1)$. Its local expansion is $-d^2-d^4/(12k_f)+\cdots$. It preserves distance ordering within a row at positive temperature but changes softmax odds. After softmax, `CustomLorentz.mid_point` normalizes the ambient weighted sum $z$ to $r_f z/\sqrt{-\langle z,z\rangle_L}$. This is the centroid associated with squared Lorentzian chordal dissimilarity. The paper’s Eq. 7 uses squared geodesic distance and Eq. 3 defines an intrinsic Fréchet objective. A weighted intrinsic two-point mean lies at fractional arc length. The normalized weighted sum generally gives a different fraction for unequal weights. Equal two-point weights agree. `HypLayerNorm` does ordinary spatial LayerNorm and reconstructs time. Positive-sheet membership alone cannot establish coordinate-free processing. [EEG-MoCE, ``2–3 and Appendix A.3.2](https://proceedings.mlr.press/v306/zhou26w.html) · [Law et al.](https://proceedings.mlr.press/v97/law19a.html)

**Conventional Euclidean attention.** For fixed projected values, one head returns $\sum_j \mathrm{softmax}_j(q^\top k_j/\sqrt d)\,v_j$. With two peers it lies on their line segment. Keys compete through the denominator, so even a pairwise score produces coupled weights. Stacking layers or learning context-dependent values can produce higher-order dependencies. B1 in this repository reads shared `HypLinear` projections in the origin log chart, with the release's modality prior and temperature convention. The rest of its host is hyperbolic. A textbook, fully Euclidean network is a separate comparator. [Vaswani et al.](https://arxiv.org/abs/1706.03762)

**Intrinsic hyperbolic attention.** A representative rule uses softmax of negative squared distance and an intrinsic barycenter. For two peers at distance $r\theta$, the exact weighted mean with weight $t$ on the second point is $\sinh((1-t)\theta)x/\sinh\theta+\sinh(t\theta)y/\sinh\theta$. `GeometryAttention` B2 implements this read using `_distance2` and `_geodesic_pair`, with score $-d^2/(2\tau_i)$ plus the prior. It then uses the host centroid for head pooling. Prior hyperbolic attention also includes Einstein-midpoint formulations. [Gülçehre et al.](https://arxiv.org/abs/1805.09786)

**Existing adaptive geometry.** B4 shares projections, computes a flat dot-product chart read $e$ and an intrinsic read mapped back to the chart $h$. With the query's own projected value $a$, its gate is
$$g=\sigma\!\left(b_h+\mathrm{softplus}(s_h)
\frac{\|a-e\|^2-\|a-h\|^2}{\|a-e\|^2+\|a-h\|^2+\epsilon}\right).$$
The output before the origin exp is $e+g(h-e)$. This is a scalar interpolation per trial, query and head. B3 learns a trial-independent gate. The code evaluates both candidates even in its single-branch modes. Query agreement may reward redundancy, suppress complementary cues or trust a corrupted anchor. The two candidates can coincide in a small-radius-of-data regime. Distances and temperatures need matched scaling controls before attributing gains to curvature. [Geometry implementation](../eeg-moce-interaction/scripts/geometry_attention.py)

## Order consensus on the simplex

In each head, `OrderConsensusAttention._prepare` maps the **spatial coordinates** of a query to a simplex vector $p$ and each peer to a row-stochastic matrix $A$ or $B$. Rows are indexed by starting state, columns by destination. $R$ is a fixed neutral transition, given by a rowwise softmax of $\log(S-1)I$. For $S=8$, its diagonal is $1/2$ and other entries are $1/14$.

$$b=(pA+pB)/2,\qquad x=p(A-R)(B-R),\qquad y=p(B-R)(A-R).$$

The row sums of each centered matrix are zero, so both changes have zero total. They are inclusion–exclusion mixed differences at fixed query, relative to replacing either peer by $R$. Define $g_i=\min([x_i]_+,[y_i]_+)$, $\ell_i=\min([-x_i]_+,[-y_i]_+,b_i)$, and $m=\min(\|g\|_1,\|\ell\|_1)$. Then
$$w=b+m(g/\|g\|_1-\ell/\|\ell\|_1),$$
with zero-total normalized vectors defined to be zero. A withdrawal from $i$ is bounded by $\ell_i\le b_i$. Gains and withdrawals are disjoint, equal in total and invariant to exchanging the two peers. Thus $w$ is nonnegative, sums to one, and $\|w-b\|_1/2=m$ in exact arithmetic. The code clamps roundoff on withdrawal. Matching $m$ across B5 and B6 is exact **for the same** $p,A,B$.

**A separation with a limit.** The rational example in the method file has $pA=(16,32,16)/64$, $pB=(16,24,24)/64$, and $w=(17,27,20)/64$. No scalar mix of those particular peer reads changes coordinate 1. This is a genuinely different routing map within this restricted family. The final read is still exactly $\sum_s w_s V_s$. With arbitrary context-dependent state logits, ordinary bank attention could set logits to $\log w$ with masked zeros. Two centered matrix products, a signed limiter and feasible mass redistribution are the claimable structural bias. A universal expressiveness claim would be false. [Executable operator](../eeg-moce-interaction/scripts/order_consensus_attention.py) · [Rational fixture](../eeg-moce-interaction/docs/ORDER_CONSENSUS.md)

## Failure analysis

| Issue | Consequence or counterexample | Measurement that distinguishes it |
|---|---|---|
| Fixed value-bank bottleneck | A head's read lies in an affine space of dimension at most $S-1$. Before LayerNorm/time lift, the mean of four heads belongs to a fixed affine set of dimension at most $4(8-1)=28$ in 64 spatial dimensions. A nonlinear downstream map can change affine rank but cannot reconstruct discarded independent coordinates. | Singular spectrum and local Jacobian of the pre-LN read, value diversity, within/between-subject covariance, frozen-probe macro-F1. |
| No guaranteed self residual | Both peers equal $R$ gives $pR$ and a bank read. Even identical modalities need not reproduce the input embedding. If both kernels are the uniform reset $U$, $R=U+(3/7)(I-U)$ yields $w=(40/49)u+(9/49)p$ for uniform row $u$. Apparent interaction can copy query content when neither peer has information. | Compare B7 and an ordinary residual control. Measure routed mass with both peer tokens replaced. |
| Conservative veto | Opposite signed mixed changes give zero correction on that coordinate. Two wrong correlated sensors can agree. A flatlining sensor can still perturb the one-step base and downstream pooling. A raw zero stream generally does not encode to $R$. | Explicit presence masks versus dense-fill tests, asymmetric corruption, paired contradictory evidence, and absolute stressed score. |
| Near-neutral kernels | If both $A-R$ and $B-R$ are small, their product is second order. ReLU/min ties create kinks and zero-gradient regions. Normalizing tiny masses can give problematic intermediate ratios despite bounded output. | Per-layer TV, zero-transfer fraction, gradient norms, finite differences away from ties, fp32 degeneracy and dtype sensitivity. |
| Trial and subject dependence | Weights change with trial embeddings. Subject ID acts upstream through BN. Subject identity can survive fusion, and independent subject generalization cannot be inferred from an inner split that shares subjects. | Group-held validation, both adaptation regimes, and subject-predictability/label probes with fitting-only preprocessing. |
| Manifold interpretation | B5 uses neither intrinsic distance nor parallel transport in its routing. It learns chart-specific linear maps and lifts the final spatial bank read by $\sqrt{k+\|s\|^2}$. This satisfies the host constraint but does not yield an intrinsic fusion computation. | Compare at fixed radii, rotate/transform charts under a stated equivariance hypothesis, test curvature-specific controls. |
| Redundancy and conflict | $x-y=p[(A-R),(B-R)]$ is a centered commutator. Commuting peers can still have a nonzero common mixed effect. The size of the commutator is neither sensor quality nor unique information. | Within-trial replacement of one peer, duplicated-peer control, interaction conditional on the unperturbed query. |

For $M=3$, $H$ heads, input/output spatial widths $D,O$ and $S$ states, B0's projection cost scales as $O(BMHDO)$, and peer scoring/pooling as $O(BHM^2O)$. B5's dominant costs are $O(BMH D(S+S^2))$ for projections, $O(BMH S^2)$ for a constant number of row-vector products and $O(BMH SO)$ for bank reads. The code never needs a dense $S^3$ matrix product. Its transition activations use $O(BMH S^2)$ memory. B4 pays for two branch reads and origin maps while sharing Q/K/V parameters. All three share expensive unimodal encoders and BN. Parameter counts alone do not predict end-to-end latency. [Operator comparisons](ARCHITECTURE_COMPARISON.md)
