# Correction to the EAV experimental reference · 3 December 2026

Runhe Zhou confirmed by email that the paper’s 5 AU fps figure was a typo. The primary reference uses native-frame OpenFace output and the published loader’s 603-frame rule. For historical reporting retain the following labels and results.

| Condition | Pre BA | Pre macro-F1 | Post BA | Post macro-F1 |
|---|---:|---:|---:|---:|
| Published conference reference | — | — | 75.88%* | 75.47%* |
| Historical local native-rate, 20-second export | 53.02% | 47.09% | 77.57% | 77.06% |
| Historical local 5 fps ablation | 52.98% | 45.80% | 76.67% | 75.87% |
| Local B0 with author EEG, audio and full-clip native AU | pending | pending | pending | pending |

*Published reference values as quoted in the supplied material. The two local rows were recomputed as means of participant metrics from archived predictions. Published aggregation comparability is unresolved. In the historical native-rate run unlabeled subject adaptation increased BA by 24.55 percentage points. This is a stronger measured effect than the difference between the two archived visual conditions. Both historical runs used the earlier EEG and audio pipeline. Changes in preprocessing, class semantics and trial windows preclude attributing a difference from the publication to attention. Preserve both historical archives and label any new author-input result separately. [Conference paper](https://proceedings.mlr.press/v306/zhou26w.html) · [Archived prediction audit](archive_check.log)
