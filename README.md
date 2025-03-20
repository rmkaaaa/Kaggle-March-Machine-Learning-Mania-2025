# March Machine Learning Mania 2025

[Competition](https://www.kaggle.com/competitions/march-machine-learning-mania-2025) · Estimate the probability that the lower-numbered team wins each men's or women's Stage 2 matchup.

## Season boundaries

Each fit starts in 2000 and uses tournament labels strictly before the evaluation year. The current regular season supplies wins, mean scoring margin, opponents' mean margins and form from day 100 onward. Tournament seeds include play-in suffixes, which share the same numeric seed.

A single logistic model pools the two leagues. Features are signed differences. Scaling without centering and omitting the intercept make opposite pair orders complementary. Unseeded teams receive 17 and missing season records receive neutral statistics. Probabilities for unseeded teams extrapolate beyond typical tournament matchups.

## Brier score

Lower is better. The first three years select the method by mean annual Brier score. The final column is reserved for checking that choice.

| Predictor | 2021 | 2022 | 2023 | 2024 |
|---|---:|---:|---:|---:|
| Equal odds | .2500 | .2500 | .2500 | .2500 |
| Seed alone | .1933 | .2007 | .1911 | .1644 |
| Adjusted margin | .2009 | .1830 | .1921 | .1656 |
| Full fit | .1977 | .1858 | .1879 | .1623 |
| Half seed, half full | .1927 | .1911 | .1868 | .1607 |

The blend scored .1987 on the men's games and .1227 on the women's games in 2024. [All models and league splits](scores.csv) include play-in games. These checks use historical outcomes only.

**Итог.** На 134 играх 2024 года смесь улучшила результат относительно одного посева. После обучения по 2024 год включительно рассчитаны вероятности для 131 406 пар из Stage 2. Результаты турнира 2025 года не использовались.

## Reproduce

Place M and W versions of RegularSeasonCompactResults.csv, NCAATourneyCompactResults.csv, NCAATourneySeeds.csv and SecondaryTourneyCompactResults.csv (unused), plus SampleSubmissionStage2.csv under `data/`. From the repository root, use Python 3.12 in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
shasum -a 256 -c inputs.sha256
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python train.py
python -m unittest
```

The local submission.csv stays outside Git. No leaderboard submission is included.

Git author and committer dates were reconstructed retrospectively to reflect a 2025 study schedule.
