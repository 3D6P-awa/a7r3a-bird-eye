# Peregrine P3 | A7R3A offline evaluation

| Field | Value |
|---|---|
| Series name | Peregrine P3 |
| Main evaluated candidate | `deep17_c1_budget` |
| Conservative candidate | `deep17_c1_guard` |
| Status | Independent offline evaluation complete. Neither candidate has been tested on an A7R3A. This is not a camera upgrade package. |

Peregrine P3 is the full-frame search generation of Peregrine AF. The candidate names above identify the exact evaluated training rounds. C1 and C2 below refer to the P1 (`C1 full ep12`) and P2 (`C2_offset`) comparison weights.

## Independent offline test

The sealed report evaluates 7,781 bird images (6,144 NABirds and 1,637 Birdsnap) and 6,644 background images. It evaluates 80 windows per image, takes the highest-scoring window, and counts a bird hit when that window's eye position is within three grid cells and its score reaches the stated threshold. These are image-level offline results, not camera AF success rates.

At the common fixed threshold of 0.4928:

| Candidate | Bird hits | Wrong-location detections | Misses | Background triggers |
|---|---:|---:|---:|---:|
| P3 `deep17_c1_budget` | 5,974/7,781 (76.78%) | 668 | 1,139 | 327/6,644 (4.92%) |
| P3 `deep17_c1_guard` | 5,891/7,781 (75.71%) | 596 | 1,294 | 248/6,644 (3.73%) |
| P2 `C2_offset` | 3,671/7,781 (47.18%) | 4,076 | 34 | 6,596/6,644 (99.28%) |
| P1 `C1 full ep12` | 2,908/7,781 (37.37%) | 4,828 | 45 | 6,576/6,644 (98.98%) |

The fixed-score comparison uses the same numeric threshold, but score distributions differ between models. It should not be interpreted as a calibrated operating-point comparison.

The report also describes a test-background-matched comparison. At a threshold selected from these test backgrounds to permit at most about 7 triggers per 136 backgrounds, P3 records 5,989/7,781 hits (76.97%), P2 1,190 (15.29%), and P1 732 (9.41%). This threshold uses test-set background scores, so the comparison is descriptive and must not be reused as a deployment threshold.

On the reported original-ratio view, P3 reaches 79.41% hits with 374/6,644 (5.63%) background triggers at 0.4928. On the far-distance view, it reaches 67.88% with 306/6,644 (4.61%) background triggers. The conservative candidate trades some hits for fewer triggers. Choose an operating point with a separate calibration set before any camera trial.

## Validation limits

- These results cover the model on supplied offline windows. They do not validate camera ROI generation, AF-engine weight consumption, focus acquisition, tracking, burst behavior, or exposure.
- P3 has not undergone an A7R3A hardware test. Do not describe it as a verified camera update or flashable firmware.
- The test-background-matched values are test-set descriptions, not an unbiased deployment calibration.
- The report did not use the other developer's original evaluation set, so it does not establish performance relative to R9.
- The model and report are subject to the repository's non-commercial research license.

## Local artifact record

The offline audit bundle was produced on 2027-01-03 and verified in the training workspace. Its complete SHA-256 is:

`846d525470f5c4b8246556ce19a47f0d9e1f34cf5c489357fff5282d559111fc`

Within that bundle, the main candidate artifacts have these hashes:

| File | SHA-256 |
|---|---|
| `models/deep17_c1_budget.pt` | `f9bd88d1a9c26ec3b7edec75f16ce4621484d1528fb46976d481204e6c28b045` |
| `models/deep17_c1_budget_offline.bin` | `86a862cb8360f465ff9a55d87a2c0fb1df5a8dded4cbf3c228d4dd075dc3ccd3` |
| `models/deep17_c1_guard_offline.bin` | `800b38432ca701e9019f5dc64b3d81bae30da176b893e699335a1b664d8f2478` |
| `审查报告.md` | `6a7c40182cc6e6a8e04e4eeb4f2d2cc27d813e0203438e8d3b4d9f58dba1ebd1` |

The audit ZIP is not stored in this source repository, and no P3 binary is currently attached to a GitHub release. The hashes above identify the locally verified artifacts but do not provide a download. A separately reviewed release asset is needed before public model distribution.
