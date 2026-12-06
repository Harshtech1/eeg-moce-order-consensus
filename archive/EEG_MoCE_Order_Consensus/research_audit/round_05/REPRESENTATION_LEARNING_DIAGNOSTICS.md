# Trained first- and second-layer spatial reads

CPU replay used the selected seed-42 pilot checkpoints in eval/BUFFER, with training-only EEG moments and the seven inner-validation participants (700 trials). It loaded only the 37 fitting-side participants. Each read below is immediately before the host’s layer normalization. Rank thresholds singular values at 1e−8 of the maximum. Effective rank is exp(entropy of normalized covariance eigenvalues) across 2,100 trial/modality rows. Peer cosine averages the off-diagonal modality pairs within each trial.

| Model | Rank L1 / L2 | Effective rank L1 / L2 | Peer cosine L1 / L2 | Between / within class scatter L1 / L2 |
|---|---|---|---|---|
| B0 | 64 / 64 | 5.29 / 4.34 | .611 / .782 | .215 / .405 |
| Matched Mass | 28 / 28 | 2.23 / 2.59 | .967 / .988 | .683 / .649 |
| Order Consensus | 28 / 28 | 1.23 / 1.18 | .956 / .959 | .529 / .994 |

Four fixed eight-entry banks contribute at most 4 × (8−1) independent affine directions. Both trained bank models reached that bound. Consensus variance nevertheless concentrated in very few directions. Its first-layer input peer cosine was −0.167 and its output peer cosine rose to .956. This is evidence of strong modality homogenization. The nonzero variance, rank and between-class scatter preclude interpreting it as constant output. The scatter ratio includes all five classes and can be dominated by a single discriminant; it does not guarantee five-class separation. B0 uses more directions and preserves more modality variation at comparable points. The experiment cannot isolate the contribution of the 28-dimensional limit to accuracy. The same limit held for the better matched control. The saved checkpoints represent different optimization ages. Gradient and readout diagnostics describe those snapshots.

The CPU probe also records median per-feature variance, input peer similarity, logit differences and the correction-only derivative. It does not test causal loss of a particular sensor. The next low-cost intervention is sensor-specific masking/corruption on the same fitting-side cases with a common stem, and testing one changed layer at a time. [Exact probes and outputs](probe.json) · [Reproducible code](probe.py)
