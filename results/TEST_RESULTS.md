# Pooled re-split: test-set results

Scored 2026-12-04. Each setup was predicted on the test split once.

## Setup

- **Code:** `q1-face-detector` at `7928a6a`. The models are the committed run dirs in `results/runs/`: `main-haar`, `main-team-r1`, `main-agents-r1` and `main-agents-only-r1`. Nothing was retrained.
- **Test data:**
  - Source: MIT CBCL Face DB #1, `faces.tar.gz`. cbcl.mit.edu returned 502, so it came from the archive.org copy (sha256 `9122c458…2153`).
  - Rebuilt with `make_split.py` (seed 20261123). The rebuilt `split_manifest.tsv` is identical to the committed one. The rebuilt `train/` and `validate/` folders are byte-identical to the repo's.
- **Sanity check:** re-scoring `validate` reproduced every number in `results/RESULTS.md` exactly.
- **Commands:**

  ```
  predict.py --run-dir results/runs/R --images <pooled>/test --scores S --key K --cascade
  eval/eval S K --fp-rates 0.01,0.05,0.1
  ```

- **Per-source rows:** filtered from the same saved scores by file prefix (`cmu_*` vs the rest). The model was not rerun for them.

## Test: 472 faces, 23,573 non-faces (cascade, same as the validation table)

| setup | det @1% FP | det @5% FP | det @10% FP | AUC | rules per patch |
|---|---|---|---|---|---|
| Haar only | 0.862 (407) | 0.956 (451) | 0.977 (461) | **0.986** | 11.6 |
| team | **0.903 (426)** | **0.962 (454)** | 0.970 (458) | 0.982 | 11.7 |
| agents | 0.881 (416) | 0.947 (447) | 0.966 (456) | 0.981 | 12.5 |
| agents-only | 0.894 (422) | 0.960 (453) | **0.981 (463)** | 0.985 | 13.9 |

The numbers in parentheses are faces detected. One test face = 0.0021 detection.

## Same models, side by side (det @1% FP / AUC)

| setup | validate (optimistic) | audit | test |
|---|---|---|---|
| Haar only | 0.893 / 0.989 | 0.857 / 0.987 | 0.862 / 0.986 |
| team | 0.953 / 0.993 | 0.886 / 0.988 | 0.903 / 0.982 |
| agents | 0.929 / 0.990 | 0.886 / 0.989 | 0.881 / 0.981 |
| agents-only | 0.909 / 0.991 | 0.910 / 0.990 | 0.894 / 0.985 |

## By source: det @1% FP / AUC

| setup | cbcl (395 faces, 3,812 non) | cmu (77 faces, 19,761 non) |
|---|---|---|
| Haar only | 0.899 / 0.993 | 0.597 / 0.937 |
| team | 0.899 / 0.992 | 0.688 / 0.919 |
| agents | 0.853 / 0.991 | 0.584 / 0.916 |
| agents-only | 0.904 / 0.994 | 0.636 / 0.928 |

## Plain read

- **At 1% FP, all three agent setups beat Haar only on test:** +9 to +19 faces. Team is best (+19 faces, +0.041).
- **At 10% FP and on AUC, Haar only is level with the agent setups or ahead of them.** The agent gains are concentrated at the strict 1% operating point.
- **The test numbers sit close to the audit numbers.** Validate overstated the agent setups the most, team by 0.05 at 1% FP.
- **Within cbcl images, the setups are nearly identical.** The differences come from the cmu images, which are 77 faces and very noisy (1 face = 0.013).
- **Each setup is one run, and there are no bootstrap intervals yet.** Treat gaps of a few faces as noise.
