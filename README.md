# Predicting exam scores

[Kaggle data](https://www.kaggle.com/competitions/playground-series-s6e1/data)

## Approach

Compare study and attendance interactions against the original student features. Bound final predictions to 0–100.

## Validation

80/20 split, seed 42. Scores below use raw validation predictions.

## Local results

| Candidate | rmse |
|---|---:|
| constant | 18.859002 |
| tree | 10.785302 |
| boost | 8.788898 |
| extended | 8.799181 |
| shallow | 8.809933 |

Git author and committer dates were reconstructed retrospectively to reflect a 2026 study schedule.
