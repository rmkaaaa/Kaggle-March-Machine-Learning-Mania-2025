# March Machine Learning Mania 2025

[Competition](https://www.kaggle.com/competitions/march-machine-learning-mania-2025) · Estimate the probability that the lower-numbered team wins each men's or women's Stage 2 matchup.

## Season boundaries

Each fit starts in 2000 and uses tournament labels strictly before the evaluation year. The current regular season supplies wins, mean scoring margin, opponents' mean margins and form from day 100 onward. Tournament seeds include play-in suffixes, which share the same numeric seed.

A single logistic model pools the two leagues. Features are signed differences. Scaling without centering and omitting the intercept make opposite pair orders complementary. Unseeded teams receive 17 and missing season records receive neutral statistics. Probabilities for unseeded teams extrapolate beyond typical tournament matchups.

Git author and committer dates were reconstructed retrospectively to reflect a 2025 study schedule.
