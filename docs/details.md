# Details: experiments, results, caveats and method

This page has everything the [README](../README.md) leaves out: what each model is, every experiment and its result, what did not work, the limits of the models and how they were tested. All numbers come from the results files in [`results/`](results/), written by the scripts in [`experiments/`](../experiments/).

Contents:
[What the app does](#what-the-app-does) ·
[Pre-game model](#pre-game-model) ·
[Personal analysis](#personal-analysis-one-players-chesscom-games) ·
[First live game model](#first-live-game-model-kaggle-lichess-games-now-the-baseline) ·
[Does it hold up on new data?](#does-it-hold-up-on-new-data) ·
[Neural network experiment](#neural-network-experiment) ·
[Calibration and error analysis](#calibration-and-error-analysis) ·
[Clock features](#clock-features) ·
[Engine evaluation](#engine-evaluation) ·
[What I tested and what I found](#what-i-tested-and-what-i-found) ·
[What did not work](#what-did-not-work) ·
[Limitations](#limitations) ·
[Method notes](#method-notes) ·
[Model card](#model-card) ·
[Privacy](#privacy) ·
[SQL layer](#sql-layer) ·
[Tests and CI](#tests-and-ci) ·
[Reproduce the experiments](#reproduce-the-experiments) ·
[File map](#file-map)

## What the app does

- **Before the game.** Enter two ratings and see the probabilities of a white win, a draw and a black win from a logistic regression on the rating gap, trained on 99,887 rated Lichess games from May and June 2021.
- **Your games.** Upload a PGN export from Lichess or Chess.com. The app predicts each game's expected score from the rating gap and shows where you score clearly above or below that, by opening, time control and year. A "Data quality" expander lists checks on the uploaded file (missing ratings, duplicates, gaps in the dates and similar), each marked ok, note or warning. Below the report, **Your odds against an opponent** gives three answers side by side: the general model, a personal curve fitted on your own games with a likely range, and your actual record in past games with a similar rating gap.
- **Move by move.** Paste a move list or a PGN (or load the Opera Game as an example). The app shows a stacked chart of the three probabilities for every ply, the board at any ply, the three biggest swings in the estimate, and the three groups of features (material, mobility, king safety and so on) the model leaned on most at the chosen ply. The models behind it were trained on about 100,000 rated Lichess games from May and June 2021, mostly bullet and blitz. If every move of the pasted game has a clock time (`[%clk]` comments) and the TimeControl header is readable, the tab uses the clock model, which also sees the time left on each clock; otherwise it falls back to the clock-free model and says why in one sentence. With an engine evaluation (see [Engine evaluation](#engine-evaluation)), the tab uses the engine models instead, and for a game that also has clock times and both ratings, the model with the engine and the clock together. An "Example with clock times" button loads a made-up game with made-up clock times.
- **How accurate is it?** A short summary, then the results tables below, read from the files in `results/`.

## Pre-game model

### Retrained on 2021 Lichess games (in the app)

The first pre-game model was trained in a notebook that is not in this repository, on the Kaggle dataset. It is now retrained by [`experiments/train_pregame_model.py`](../experiments/train_pregame_model.py) on the same 2021 Lichess games the live models use: 99,887 rated games from May and June 2021, one row per game, one feature (White's rating minus Black's), default settings, so there is nothing to tune. It was scored on 19,978 games from October 2021. Per game; log loss and Brier score: lower is better.

| Model | Test set | Accuracy | Log loss | Brier |
| --- | --- | --- | --- | --- |
| Class shares, no ratings | October 2021 | 0.4993 | 0.8359 | 0.5380 |
| First pre-game model (Kaggle) | October 2021 | 0.5423 | 0.8144 | 0.5183 |
| **Retrained on 2021 games (in the app)** | October 2021 | 0.5417 | 0.8136 | 0.5181 |
| First pre-game model (Kaggle) | Kaggle test split | 0.6195 | 0.7722 | 0.4760 |
| Retrained on 2021 games | Kaggle test split | 0.6160 | 0.7729 | 0.4759 |

Retraining on five times as much, more recent data changes almost nothing: new minus old log loss on October 2021 is -0.0008 (95% range -0.0014 to -0.0003), real but tiny, and on the Kaggle test split (the old model's home ground) the two are about level. The rating gap carries the same information in both datasets. The model in the app is now the retrained one because it can be rebuilt from this repository.

Accuracy is much lower on October 2021 (54%) than on the Kaggle test split (62%) because the 2021 games are mostly between players with very similar ratings: 63% of them have a gap under 50 points, where the result is close to a coin toss.

![Accuracy by rating gap, October 2021](results/pregame_accuracy_by_gap.png)

The October 2021 month was used before, as the final test of the live models and once more for the calibration analysis, so it is not untouched; but nothing about this model was chosen on it.

### Earlier comparison on the Kaggle games

Test set: 2,867 Kaggle games. These rows are the first pre-game model and the alternatives tried against it ([`experiments/general_experiments.py`](../experiments/general_experiments.py)).

| Model | Features | Test accuracy | Test log loss |
| --- | --- | --- | --- |
| Always "white wins" | none | 0.4995 | 0.8477 |
| First pre-game model: logistic regression | rating gap only | 0.6195 | 0.7722 |
| Gradient boosting + isotonic calibration | all pre-game features and opening | 0.6163 | 0.7688 |
| Logistic regression | all pre-game features and opening | 0.609 | 0.7693 |
| Soft voting (LR + RF + GB) | all pre-game features and opening | 0.6107 | 0.7705 |
| Random forest | all pre-game features and opening | 0.6135 | 0.7790 |

The best alternative is about 0.003 better in log loss than the simple model, which is within noise (see below), so the app keeps one feature.

Note: the figures in these tables are per game. The live-game tables further down are per position (one row every 5 plies), so long games count many times. The two are not comparable: scored per position on the Kaggle test positions, the first pre-game model has log loss 0.8245, not 0.7722. In the per-position tables below, "pre-game, rating gap only" is the first (Kaggle) pre-game model.

## Personal analysis (one player's Chess.com games)

Measured on one player's games; the file is private and not in this repository. 3,604 clean games, all as White. The first 2,522 games were used to fit and the newest 1,082 to test. Brier score on the expected score, lower is better.

| Predictor | Test Brier score |
| --- | --- |
| Constant (average score) | 0.2443 |
| General Lichess model (the first, Kaggle pre-game model) | 0.2283 |
| Elo formula | 0.2220 |
| Personal logistic curve on the rating gap | 0.2076 |

![Personal curve learning curve](results/learning_curve.png)

The learning curve above is measured on one player's games; the file is private and not in this repository. It shows the personal curve's mean Brier score on the newest 1,082 games when it is fitted on random subsets of the older games, with the 10th to 90th percentile band over 30 repeats.

## First live game model (Kaggle Lichess games, now the baseline)

These are the first live models, trained on the Kaggle dataset. They stay in the repository as the baseline; the app now uses the larger models described in the next section.

Test set: 33,222 positions from 2,823 games. Accuracy by ply range (a ply is a half-move):

| Model | 5 to 20 | 25 to 40 | 45 to 60 | 65 to 90 | 95 to 120 |
| --- | --- | --- | --- | --- | --- |
| Gradient boosting with ratings | 0.621 | 0.670 | 0.722 | 0.721 | 0.756 |
| Gradient boosting, position only | 0.535 | 0.640 | 0.700 | 0.724 | 0.763 |
| Ratings only (logistic regression) | 0.615 | 0.602 | 0.585 | 0.554 | 0.493 |
| "More material wins" rule | 0.520 | 0.602 | 0.677 | 0.709 | 0.734 |

Overall test log loss: 0.7075 with ratings against 0.8148 for ratings only. The model with ratings uses the board, the move number, the rating gap and both ratings; it does not use the time control.

![Live game probabilities by ply](results/live_model_curve.png)

## Does it hold up on new data?

The Kaggle test set above was reused across several experiments, so I tested again on Lichess months that no model had seen, from the Hugging Face copy of the Lichess database. All rows are per position, plies 5 to 120, and each test month was scored once. Calibration error is the mean gap between predicted and observed P(White wins) over 5 equal-count bins.

### (a) The first live models on September 2021

19,980 new games, 251,007 positions.

| Model | Log loss | Brier | Accuracy | Calibration error |
| --- | --- | --- | --- | --- |
| Pre-game, rating gap only | 0.8638 | 0.5389 | 0.5255 | 0.0149 |
| First live model, with ratings | 0.8125 | 0.4986 | 0.5965 | 0.0433 |
| First live model, position only | 0.8249 | 0.5093 | 0.5808 | 0.0471 |

The first live model still beats the rating gap alone on new games (log loss difference -0.0389, 95% range -0.0432 to -0.0342), but it is clearly worse than on the Kaggle test set (0.8125 against 0.7075) and its calibration error grew from 0.012 to 0.043.

![First live models on September 2021](results/fresh_test_curve.png)

### (b) Larger models on a final October 2021 month

The larger models were trained on 99,887 games from May and June 2021 (settings chosen on June with models trained on May), then scored once on 19,978 games from October 2021 (250,384 positions).

| Model | Log loss | Brier | Accuracy | Calibration error |
| --- | --- | --- | --- | --- |
| Pre-game, rating gap only | 0.8668 | 0.5401 | 0.5231 | 0.0160 |
| First live model, with ratings | 0.8177 | 0.5009 | 0.5945 | 0.0447 |
| First live model, position only | 0.8291 | 0.5112 | 0.5788 | 0.0502 |
| Large, with ratings (in the app) | 0.7924 | 0.4895 | 0.6023 | 0.0045 |
| Large, position only (in the app) | 0.8073 | 0.5013 | 0.5835 | 0.0044 |
| Large, with time control (not in the app) | 0.7879 | 0.4872 | 0.6028 | 0.0057 |

The large model with ratings beats the first one (log loss -0.0236, 95% range -0.0261 to -0.0212) and is much better calibrated. Adding the time control helps a little more (log loss -0.0041, range -0.0049 to -0.0033), but that variant is not in the app, because the app does not read the time control.

![Large models on October 2021](results/large_model_curve.png)

### (c) One player's Chess.com games

4,049 games of one player, all as White, 45,767 positions; the file is private and not in this repository. Aggregates only.

| Model | Log loss | Brier | Calibration error | Mean expected White score | Real White score |
| --- | --- | --- | --- | --- | --- |
| Pre-game, rating gap only | 0.7853 | 0.4894 | 0.1459 | 0.5503 | 0.6095 |
| First live model, with ratings | 0.7663 | 0.4767 | 0.0685 | 0.5524 | 0.6095 |
| First live model, position only | 0.7895 | 0.4956 | 0.0709 | 0.5628 | 0.6095 |
| Large, with ratings | 0.7357 | 0.4555 | 0.0775 | 0.5641 | 0.6095 |
| Large, position only | 0.7696 | 0.4874 | 0.0703 | 0.5481 | 0.6095 |

The large models also beat the first ones here (with ratings: log loss -0.0252, 95% range -0.0308 to -0.0195), but no model is well calibrated on this platform: every one expects White to score between 4.5 and 6.1 points less than White really did.

### Caveats for these tests

- **One test month per platform.** October 2021 for Lichess and one player's games for Chess.com. The bootstrap ranges show game-to-game noise, not how much results move from month to month.
- **More data alone is not proven.** Between the first and the large models, the data source (Kaggle against the 2021 Lichess database), the amount of data and the settings all changed at once.
- **The Chess.com bias is unexplained.** Every model expects White to score about 5 points less than real on these games. I cannot tell whether that comes from the player's rating lagging behind their play, the scale difference between the two sites, or simply one unusual player.
- **Games are not fully independent.** The bootstrap treats games as independent, but players repeat, especially in one player's own games, so the real uncertainty is wider than the ranges shown.
- **Games that end on the clock** cannot be predicted from the board. On October 2021 they are the worst slice for the large model with ratings (log loss 0.8236 against 0.7744, calibration error 0.0694).
- **Classical games are too few to read** (134 games in October 2021).
- **The calibration error is the 5-bin version on P(White wins)** only; it says nothing direct about draws.

## Neural network experiment

I also tried a small convolutional network that reads the board directly (17 planes of 8 by 8: one per piece type and colour, castling rights and side to move). It was trained on a seeded half of the training games (560,270 positions) because a full epoch took too long on a laptop CPU, with one seed and no tuning, and scored once on October 2021.

| Model | Log loss | Brier | Accuracy | Calibration error |
| --- | --- | --- | --- | --- |
| Network A: board only | 0.8210 | 0.5113 | 0.5699 | 0.0066 |
| Network B: board and ratings | 0.8138 | 0.5042 | 0.5825 | 0.0366 |
| Network C: board, ratings and hand-made features | 0.7991 | 0.4924 | 0.6006 | 0.0105 |
| Large boosting, position only | 0.8073 | 0.5013 | 0.5835 | 0.0044 |
| Large boosting, with ratings (in the app) | 0.7924 | 0.4895 | 0.6023 | 0.0045 |
| Average of network C and large boosting with ratings | 0.7928 | 0.4893 | 0.6036 | 0.0097 |

No network beat the hand-made features with gradient boosting. Network C minus boosting with ratings is +0.0070 in log loss (95% range +0.0057 to +0.0081), network A minus boosting position only +0.0130 (+0.0117 to +0.0143), and averaging network C with boosting did not help (+0.0011, range +0.0005 to +0.0017). Caveats: one seed, half the training games, a small network, no tuning, and one test month, so this says only that this network did not beat boosting, not that a network cannot.

![Neural network validation loss per epoch](results/nn_curve.png)

## Calibration and error analysis

**Post-hoc calibration.** Three calibrators (temperature scaling, per-class isotonic regression and a single logit shift between White and Black) were fitted on a separate month, August 2021, and compared by 5-fold cross-validation grouped by game within August. None beat leaving the model alone (cross-validated log loss 0.7899 for both no calibration and temperature scaling). On October 2021, used here a second time for analysis only, temperature scaling changed log loss by -0.0006 (95% range -0.0007 to -0.0005): real but negligible. The large model is already well calibrated on Lichess.

**Platform shift.** The August calibrator does not fix the Chess.com bias: on one player's games the mean expected White score moves from 0.5641 to 0.5651 against a real 0.6095. A one-parameter shift fitted on the player's earlier games and scored on the later ones overshoots (expected 0.61 against a real 0.591), and its effect on log loss depends on how games are weighted (0.7293 against 0.7318 per position, but +0.0053 worse per game, 95% range +0.0001 to +0.0108). So a personal correction is not a reliable fix either.

**Where the large model goes wrong** (October 2021, the large model with ratings, analysis only):

- **Games that end on time:** 36.61% of positions but 38.05% of the total log loss (log loss 0.8236 against 0.7744).
- **Strong players:** average rating over 2100 has log loss 0.8414, the worst rating band.
- **Close rating gaps:** gaps of 0 to 50 points are 62.98% of positions and 64.3% of the loss; gaps over 200 are the easiest (0.6073).
- **Draws:** the predicted draw rate tracks the real one by ply band (for example 0.1029 against 0.1014 at plies 65 to 90), but draw is the most likely class in only 0.39% of positions. Calling a draw when P(draw) is at least 0.25 catches 9.01% of draws with 35.53% precision.

![Reliability of the large model with ratings](results/reliability.png)

## Clock features

The same training games were sampled again with their clock comments, and ten clock features were added to the live features: the seconds left on each clock, the log ratio of the two clocks, their sum, each clock as a fraction of the base time, and the seconds each side spent on its last two moves. Every feature uses only the clocks up to that ply. Settings were chosen on June 2021 (trained on May) and the models were scored once on October 2021. Clock comments are on 99.84% of the training games and 99.85% of the October games.

| Model (October 2021) | Log loss | Brier | Accuracy | Calibration error |
| --- | --- | --- | --- | --- |
| Large, with ratings (no clock) | 0.7924 | 0.4895 | 0.6023 | 0.0045 |
| Large, position only (no clock) | 0.8073 | 0.5013 | 0.5835 | 0.0044 |
| With ratings plus clock (in the app for games with clocks) | 0.7385 | 0.4512 | 0.6410 | 0.0034 |
| Position only plus clock (in the app for games with clocks) | 0.7509 | 0.4609 | 0.6271 | 0.0034 |
| With ratings plus clock plus time group | 0.7387 | 0.4513 | 0.6415 | 0.0036 |

With ratings plus clock minus the large model with ratings is -0.0489 in log loss (95% range -0.0517 to -0.0463), and position only plus clock minus the large position-only model is -0.0517 (-0.0545 to -0.0490). Adding the time group on top of the clock changes nothing (+0.0001, range -0.0003 to +0.0004).

**Where the gain comes from** (log loss, large with ratings against with ratings plus clock):

- **Games that end on time:** 0.8236 against 0.6724, and the calibration error falls from 0.0694 to 0.0122.
- **Games that do not end on time:** 0.7744 against 0.7767, so the clock does not help there.
- **By time group:** bullet 0.7875 against 0.7007, blitz 0.7973 against 0.7577, rapid 0.7920 against 0.7728, and classical 0.7103 against 0.6833 (only 134 games).

**Which clock features matter.** On June 2021, shuffling all clock features together raises the log loss of the model with ratings by 0.1277; alone, the log ratio of the two clocks matters most (0.0567), then each clock (0.0113), and every other clock feature adds 0.0018 or less.

**Caveats.**

- The gain comes from seeing who is short of time, not from judging positions better.
- It was tested on one Lichess month (October 2021).
- One player's Chess.com file has no clock comments at all (0 of 4,072 games), so the clock model is untested on Chess.com games.
- Negative time-spent values (Lichess lets a player add time to the opponent's clock) were not cleaned.

![Log loss by ply with and without clock features](results/clock_curve.png)

## Engine evaluation

The live models only see material and simple position features, so they are too materialistic: a sacrifice that wins looks like lost material until the attack lands. This experiment adds Stockfish's evaluation of each position as an input ([`experiments/engine_eval_experiments.py`](../experiments/engine_eval_experiments.py), features in [`chess_app/engine_tools.py`](../chess_app/engine_tools.py)). Two features: the evaluation in pawns from White's point of view, clipped to ±10 (a forced mate counts as ±10), and whether either side has a forced mate (+1, −1 or 0). The evaluation is of the position after that move, so it is known at that ply.

**Data.** About 7 to 9% of 2021 Lichess games were analysed on Lichess, so their move text carries an `[%eval]` comment after each move. 20,000 such games were sampled from May 2021 and 20,000 from June 2021 for training (488,000 positions), and 10,000 from October 2021 for the one final test (122,000 positions). Building the three months read about 940 MB. Every sampled position has an evaluation. Analysed games are not a random sample (someone asked for the analysis), so all the models below, including those without an engine, are scored on the same analysed October games. A control model, with the same features as the app's model with ratings but retrained on the analysed games, separates the gain from the evaluation from the change of training games. Settings were chosen on June 2021 (trained on May), then the models were refit on both months.

**Final test, October 2021 (analysed games, per position):**

| Model | Log loss | Brier | Accuracy | Calibration error |
| --- | --- | --- | --- | --- |
| Large, with ratings (no engine; in the app before) | 0.7875 | 0.4951 | 0.6004 | 0.0195 |
| Large, position only (no engine; in the app before) | 0.7644 | 0.4781 | 0.6068 | 0.0227 |
| Control: with ratings, retrained on analysed games (no engine) | 0.7470 | 0.4677 | 0.6192 | 0.0089 |
| **With ratings plus engine (in the app without clock times)** | **0.7175** | **0.4446** | **0.6491** | **0.0060** |
| **Position only plus engine (in the app)** | **0.7305** | **0.4533** | **0.6385** | **0.0063** |
| Engine, ratings and ply only | 0.7215 | 0.4463 | 0.6487 | 0.0063 |
| **With ratings, engine and clock (in the app with clock times)** | **0.6836** | **0.4206** | **0.6708** | **0.0057** |

Paired bootstrap by game (10,000 games), log loss, negative means the first is better:

- With ratings plus engine minus the large model with ratings: **−0.0768** (95% range −0.0827 to −0.0709).
- With ratings plus engine minus the control: **−0.0334** (−0.0356 to −0.0311). This is the gain from the evaluation itself.
- The control minus the large model with ratings: −0.0434 (−0.0489 to −0.0380). Retraining on analysed games also helps on analysed games, so part of the total gain comes from matching the test population.
- Position only plus engine minus the large position-only model: −0.0399 (−0.0426 to −0.0374).
- Engine, ratings and ply only minus with ratings plus engine: +0.0035 (+0.0027 to +0.0043). With the evaluation, the 47 hand-made position features add little.
- With ratings, engine and clock minus with ratings plus engine: −0.0328 (−0.0360 to −0.0295).

**Where material misleads.** These slices test the "too materialistic" problem directly (with ratings, no engine → with ratings plus engine):

| Positions | Count | Log loss | Accuracy |
| --- | --- | --- | --- |
| Material and engine point opposite ways (material ±2 or more, engine ±1 or more the other way) | 3,338 | 0.9184 → 0.7025 | 46% → 68% |
| Material level (within 1 pawn), engine sees 3 pawns or more | 18,323 | 0.8027 → 0.6820 | 61% → 70% |
| A forced mate on the board | 7,350 | 0.4840 → 0.3561 | 85% → 90% |
| Material and engine agree (within 1.5 pawns) | 54,975 | 0.8488 → 0.7999 | 53% → 57% |

The gain grows with the game: in log loss it is −0.050 at plies 5 to 20 and −0.08 to −0.09 from ply 45 on. The engine does not help on **games that end on time** (0.7987 against the control's 0.7866): a good position does not stop a player losing on the clock. The clock does, which is why the model with both the engine and the clock is the best here.

**In the app.** The Move by move tab uses the engine models when it has an evaluation for each move: from the game's own `[%eval]` comments if at least 90% of its moves carry one (the same source as the training data), otherwise from a local Stockfish run for 0.05 seconds per position. On Streamlit Community Cloud, `packages.txt` installs the Debian `stockfish` package; the Docker image installs it too. Without either, the tab uses the models without an engine, as before, and says so. A checkbox turns the engine off. When the game also has clock times the clock model can use (a `[%clk]` on every move and a readable TimeControl) and both ratings are given, the tab uses the model with ratings, engine and clock (`live_model_engine_clock_with_ratings.joblib`, the same file that was scored above). That model has no position-only version, so without ratings the tab uses the position-only engine model and says the clock times are left out.

**Engine and clock together against the engine alone.** `python -m experiments.engine_eval_experiments clock-compare` loads the two with-ratings engine models through the app's own `load_bundle` (so its feature lists and order checks are used) and scores them on the same 10,000 October games (results in `docs/results/engine_clock_results.csv`). It reproduces the final test exactly. 9,963 of the 10,000 games have a clock on every scored position and a known base time, so the app would give them the clock model; on those, the difference is the same.

| Slice | Positions | Engine + ratings | Engine + ratings + clock |
| --- | --- | --- | --- |
| All | 122,371 | 0.7175 (65%) | **0.6836 (67%)** |
| Games the app gives the clock model | 121,948 | 0.7177 (65%) | **0.6841 (67%)** |
| Bullet | 22,300 | 0.7248 (62%) | **0.6277 (69%)** |
| Blitz | 62,075 | 0.7304 (65%) | **0.7079 (66%)** |
| Rapid | 34,476 | 0.6949 (66%) | **0.6805 (67%)** |
| Classical | 3,213 | 0.6663 (69%) | **0.6445 (71%)** |
| Games that end on time | 30,372 | 0.7987 (56%) | **0.6596 (66%)** |
| Games that do not end on time | 91,999 | 0.6907 (68%) | 0.6915 (67%) |

Log loss (accuracy). Paired bootstrap by game, log loss, engine and clock minus engine alone: −0.0328 (95% range −0.0360 to −0.0295) on all games, −0.0326 (−0.0359 to −0.0292) on the games the app gives the clock model. The gain grows with the game (−0.009 at plies 5 to 20, −0.023 at 25 to 40, −0.055 to −0.078 from ply 45) and comes almost entirely from games decided on time: on games that do not end on time the two models score the same. It is largest in bullet and small in rapid and classical.

The training and test evaluations are Lichess's; in the app they usually come from a quick Stockfish. On the 300 engine-check games (3,848 positions), with Stockfish 19 at the app's 0.05 s per position in place of the Lichess evaluations, the clock still helps as much:

| Evaluation source | Engine + ratings | Engine + ratings + clock |
| --- | --- | --- |
| Lichess `[%eval]` | 0.6885 (66%) | **0.6613 (66%)** |
| Stockfish 19, 0.05 s (the app) | 0.6916 (66%) | **0.6649 (66%)** |

**Caveats.**

- **Quick Stockfish is not Lichess's analysis.** The training evaluations came from Lichess's server analysis in 2021 (Stockfish 12 to 14, deeper search). The app's 0.05-second evaluation is shallower, and newer Stockfish versions (15.1 and later) rescale their evaluations so that +1.00 means about a 50% win chance, which is not the 2021 scale. `python -m experiments.engine_eval_experiments engine-check` scores the engine model on 300 October games with a local Stockfish at 0.02, 0.05 and 0.1 seconds per position against the Lichess evaluations, to measure this. With Stockfish 19 on Windows (results in `docs/results/engine_check_results.csv`), little is lost:

  | Evaluation source | Eval + ratings | Eval + position only | Correlation with Lichess eval | Mean difference |
  |---|---|---|---|---|
  | Lichess `[%eval]` (training source) | 0.6885 | 0.7159 | — | — |
  | Stockfish 19, 0.02 s | 0.6943 | 0.7212 | 0.984 | 0.71 pawns |
  | **Stockfish 19, 0.05 s (the app)** | **0.6920** | **0.7186** | 0.990 | 0.58 pawns |
  | Stockfish 19, 0.1 s | 0.6914 | 0.7178 | 0.992 | 0.52 pawns |

  Log loss on the same 3,848 positions; the current model without an engine scores 0.7772 there. The app's 0.05 s gives up 0.0035 of the 0.089 gain, and doubling it to 0.1 s wins back only 0.0006, so the app keeps 0.05 s. In the Opera Game with a 0.05 s evaluation, the engine model gives White 0.90 after 16.Qb8+ (the model without an engine: 0.49).
- **The clock model needs ratings and clocks.** Without both ratings, or without a clock on every move, the tab falls back to an engine model without the clock. Clock times typed by hand or from another site's format are read only if they are `[%clk h:mm:ss]` comments.
- **Analysed games only.** The engine models were trained and tested on games someone chose to analyse. They are 50% blitz, 28% rapid and 20% bullet, with 3% draws.
- **One test month, one site**, as for the other live models.

![Log loss by ply with and without the engine evaluation](results/engine_curve.png)

## What I tested and what I found

**Pre-game.** The rating gap carries almost all the information. Adding both ratings, the time control, the rated flag and the opening each moved test log loss by less than 0.003 (logistic regression: 0.7722, 0.7704, 0.7705, 0.7693; gradient boosting: 0.7745, 0.7721, 0.7731, 0.7721). Permutation importance agrees: the rating gap scores 0.094, the individual ratings about 0.007 to 0.009, and the opening about 0.003. A paired bootstrap of the soft voting ensemble minus the saved model gives -0.0017 (95% range -0.0055 to 0.0018), so the more complex models are not reliably better. The opening is only known after the first moves, so I count it as early-game information rather than pre-game information. Retraining on five times as much 2021 data also changed almost nothing (see [Pre-game model](#pre-game-model)).

**Personal analysis.** These numbers were measured on one player's games; the file is private and not in this repository. The personal curve beats the Elo formula (paired bootstrap -0.0144, 95% range -0.0216 to -0.0071) and the constant (-0.0367, range -0.0467 to -0.0263). Its slope is about 1.96 per 100 rating points against 0.576 for Elo, roughly 3.4 times steeper. I do not know why. Form, streak and time-control features added nothing measurable: gradient boosting scored 0.2078, a random forest 0.2085 and logistic regression with extra features 0.2087. On the newest games the curve was about 3 points too optimistic (mean predicted 0.572, actual 0.538). The learning curve shows that 50 games already beat Elo on average, but the 10th to 90th percentile band still reaches above the Elo line; from 100 games the whole band is below both the Elo and the general-model lines, and there is little gain beyond about 800 games (mean Brier 0.2195 at 50 games, 0.2113 at 100, 0.2078 at 800 and 0.2076 with all 2,522). The app therefore shows a personal number only with at least 200 clean games and a rating gap inside the 5th to 95th percentile of the user's own gaps, and it always shows the actual record in similar games next to it.

**Live game.** The position matters more as the game goes on. Early on, the ratings are the better signal. In the later ply ranges the position-only model is about as accurate as the model with ratings (0.724 against 0.721 at plies 65 to 90 and 0.763 against 0.756 at plies 95 to 120, which is within noise), while the ratings-only model falls below 50%. A paired bootstrap by game gives -0.0898 (95% range -0.0985 to -0.0805) for the model with ratings minus ratings only, and -0.0458 (-0.0550 to -0.0364) for with ratings minus position only. The calibration error of P(White wins) is 0.012 overall and between 0.011 and 0.045 across the ply ranges; the 95 to 120 range is above my own limit of 0.03. A calibrated version was tried and was worse (overall log loss 0.7131 against 0.7075), so it is not used. The estimates are therefore less reliable after ply 60. Material balance is by far the most important feature (permutation importance 0.153), then the rating gap (0.075); everything else is 0.010 or less (mobility 0.009 to 0.010, the individual ratings about 0.003). One model for all moves ties or beats the separate per-checkpoint gradient boosting models at plies 10, 20, 30 and 60 and is slightly worse at ply 40 (log loss 0.6922 against 0.6890). Positions between the training plies score only 0.0002 to 0.0126 worse in log loss, so the app shows the curve at every move. The tuning (learning rate 0.03 or 0.05, depth 3 or 4) chose the smallest settings in the grid again, so a smaller setting might do slightly better. These findings are for the first live models; the larger models are compared in "Does it hold up on new data?".

## What did not work

- **Predicting draws.** Draw recall is 0 for every pre-game model. Draws are about 4 to 5% of games and nothing I tried separates them from decisive games.
- **More complex pre-game models.** Gradient boosting, random forests, a neural network and an ensemble did not beat logistic regression on the rating gap by more than noise.
- **More pre-game data.** Five times as many, more recent games gave a log loss 0.0008 better: real but negligible.
- **Recency weighting** of the personal curve: 0.2077 to 0.2089 against 0.2076 unweighted (bootstrap +0.0005, range -0.0012 to 0.0021), and it did not fix the optimism on the newest games. Measured on one player's games; the file is private and not in this repository.
- **A time-control adjustment** to the personal curve scored 0.2068, but the gain was not reliable.
- **Time control in the live model.** The first version of the live model used the time control and a "rated" flag as inputs. Only 204 of the 19,113 training games have a base time of 1 to 4 minutes, and the 56 three-minute games went 57% to Black with no draws, so the model said Black wins about 65 to 69% at every move of a 3-minute game. I found this while testing real Chess.com style input, traced it, and removed the two features. The new model scores about the same (new minus old log loss -0.0028, 95% range -0.0078 to 0.0022, so not reliably different).
- **The neural network** for in-game prediction was the worst of the three models in log loss at every checkpoint except 60 plies, where logistic regression was worse.

## Limitations

- **No tactics without an engine.** The live models without an engine have no search, so they can badly misjudge sacrifices and mating attacks. The Opera Game example in the app shows this: the model favours Black just before White mates. The engine models fix much of this (see [Engine evaluation](#engine-evaluation)), but only when the game has Lichess analysis comments or Stockfish is installed where the app runs, and a quick Stockfish evaluation is shallower than the one they learned from.
- **Draws are almost never predicted.**
- **Different rating scales.** Chess.com and Lichess ratings are not on the same scale, so the Lichess-trained models are only a rough guide for Chess.com games.
- **One player.** The personal analysis was developed and tested on one player's games, and the 200-game threshold comes from that one player.
- **One fresh month.** The Kaggle test games were reused across several experiments. The September and October 2021 tests are fresh, but each is a single month of one site.
- **Rating gaps outside a player's own range** are not predicted by the personal curve.
- **Old ratings.** All the models in the app learned 2021 Lichess ratings; ratings today may differ.
- **Bullet and blitz.** The clock-free live models do not use the time control or the clock. Many bullet and blitz games are decided on the clock rather than on the board, so their estimates there are less reliable. The clock models fix much of this, but only for games with a clock time on every move and a readable TimeControl header, and they were tested only on Lichess.
- **Later in the game.** The in-game estimates are not shown before ply 5 and are least reliable after ply 120, where there is much less data.
- **Other endings.** Checkmate, stalemate and insufficient material are shown as the real result, not as model estimates. Other draws and resignations are not detected.

## Method notes

- **Leakage.** No feature known only after the game is used: not the result, the number of moves, how the game ended or later moves. In-game rows use only the board after that ply plus pre-game information, and the code has a guard that rejects forbidden columns. The rating-change columns of the Lichess database are known only after the game and are never read.
- **Game-level splits.** The Kaggle data is split 70/15/15, stratified on the result, with random_state=42. Every position from a game stays in that game's split, and cross-validation for the live model is grouped by game. The 2021 Lichess sets are whole months, with no game or month shared between training and test. The personal analysis is split by date: older games to fit, newer games to test.
- **Duplicates.** The Kaggle file has 20,058 rows; 945 repeated game ids were dropped before splitting, leaving 19,113 games. 318 games shorter than 5 plies have no live-model positions.
- **Model choice.** All settings were chosen on development or validation data only. Each test set was scored once per model and never used to choose anything.
- **Bootstrap ranges.** "95% range" means a paired bootstrap: test games are resampled 1,000 times and the difference between two models is recomputed each time. If the range includes 0, the difference is not reliable.
- **Log loss:** the average of minus the log of the probability the model gave to the actual result; lower is better, and it punishes confident mistakes.
- **Brier score:** the average squared gap between the predicted and the actual score; lower is better, and 0.25 is what always predicting 50% would get on decisive games.

## Model card

- **Purpose.** Estimate the chances of a white win, a draw and a black win before a game (from ratings) and during a game (from the position), for learning and curiosity.
- **Training data.** Pre-game: 99,887 rated Lichess games from May and June 2021, one row per game. Live (in the app): the same 99,887 games, 1,246,076 positions, one every 5 plies from ply 5 to 120, mostly bullet and blitz. Both come from the Hugging Face copy of the Lichess database. The first models (baselines) used the Kaggle dataset [Chess Game Dataset (Lichess)](https://www.kaggle.com/datasets/datasnaek/chess): 19,113 unique games for the first pre-game model, 219,312 positions from 18,795 games for the first live models.
- **Features.** Pre-game: the rating gap (white minus black). Live: material and piece counts, castling rights and king position, development, centre control, mobility, pawn structure (doubled, isolated and passed pawns), check, and pieces attacked but not defended, plus the ply number (47 features), and optionally the rating gap and both ratings (50 features). The clock models add the ten clock features described in "Clock features". No "rated" flag, and the clock-free models use no time control or clock.
- **Models** (all in [`models/`](../models/)). Pre-game: logistic regression (`pregame_model.joblib`, made by `experiments/train_pregame_model.py`). Live, in the app: gradient boosting with learning rate 0.05, chosen on June 2021 with models trained on May 2021 and refit on both months (`live_model_large_with_ratings.joblib`, `live_model_large_position_only.joblib`, settings in `live_model_meta.json`). For games with clock times: the same set-up with the clock features (`live_model_clock_with_ratings.joblib`, `live_model_clock_position_only.joblib`, typical clock values in `live_model_baselines_clock.json`). With an engine evaluation: the same set-up with the two engine features, trained on analysed games (`live_model_engine_with_ratings.joblib`, `live_model_engine_position_only.joblib`, typical values in `live_model_baselines_engine.json`, made by `experiments/engine_eval_experiments.py`). With an engine evaluation, clock times and both ratings: the same set-up with the clock and engine features together (`live_model_engine_clock_with_ratings.joblib`, with ratings only). Baselines used by the experiments: the first pre-game model (`pregame_model_kaggle.joblib`) and the first live models (`live_model_with_ratings.joblib`, `live_model_position_only.joblib`).
- **Metrics.** Pre-game, on October 2021 (per game): accuracy 0.5417, log loss 0.8136. Live, on October 2021 (per position): log loss 0.7924 with ratings and 0.8073 position only, calibration error 0.0045 and 0.0044; with the clock features, 0.7385 and 0.7509. On analysed October 2021 games, with the engine evaluation: 0.7175 with ratings and 0.7305 position only (against 0.7875 and 0.7644 without); with the engine evaluation and the clock, 0.6836 with ratings.
- **Intended use.** Exploring how ratings and simple position features relate to results, and looking back at a finished game.
- **Limitations.** No tactical search, no draw prediction, ratings from one site and one period, the clock only when every move has a clock time, the clock models untested outside Lichess, poor calibration of the clock-free models on games that end on time, poor calibration on another site's ratings, and less data for long games.
- **Must not be used for.** Betting, judging a player's strength or honesty (for example as evidence of cheating), advice during a live game, or replacing a chess engine.

## Privacy

- Uploaded PGN files and pasted games are processed in the server's memory and are not saved to disk or to a database.
- The personal analysis keeps the cleaned games, without any names, in the browser session's state only, and you can clear them from the page.
- The Move by move tab reads only the moves, the clock comments and the WhiteElo, BlackElo and TimeControl headers. TimeControl is used only to decide whether the clock model can be used and to work out its clock features, and it is never shown. Event, player names, sites and dates are ignored and never shown.
- The page reads games with a quiet parser so that header text is not written to the server log. I have not audited the hosting platform's own logs.

## SQL layer

The game report in the "Your games" tab can also be made with SQL. `experiments/games_db.py` loads the cleaned games into an SQLite database (a games table with indexes) and runs the grouped queries; column names are checked against a fixed list and values are passed as query parameters. `experiments/sql_report.py` prints the report from a PGN file (`python -m experiments.sql_report path/to/games.pgn`), with no names printed. [`sql_examples.md`](sql_examples.md) shows five example queries, including a window function for a rolling average over the last 20 games; `tests/test_games_db.py` runs them and checks that the SQL report matches the pandas version.

## Tests and CI

`python -m tests.run_all` runs every test script in `tests/` and prints one PASS or FAIL line for each. Every push and pull request to `main` does the same on GitHub Actions (`.github/workflows/tests.yml`): Python 3.13 on Ubuntu, `pip install -r requirements.txt` plus fsspec, then `python -m tests.run_all`. The scripts use made-up games, the public-domain Opera Game and the saved models. `test_pgn_tools.py` and `test_report_tools.py` also have a second part that reads a private PGN file; on GitHub it is missing, so they run the made-up tests, print a line saying the second part was skipped, and finish normally. Set the `PRIVATE_PGN` environment variable to point them at your own PGN file. `test_big_data_tools.py` needs fsspec, which is not in `requirements.txt`; without it the test prints a skip message. The tests job also installs Ubuntu's `stockfish` package, so the Stockfish parts of `test_engine_tools.py` and `test_live_engine.py` run there; without Stockfish they print a skip line. Set `STOCKFISH_PATH=none` to switch the engine off (the other page tests do this). A second CI job builds the Docker image and checks that the app answers its health check.

## Reproduce the experiments

Run everything from the project folder, as modules (`python -m experiments.<name>`), so the scripts find the app code in `chess_app/`. The experiments need a few packages the app does not:

```bash
pip install matplotlib pyarrow huggingface_hub fsspec
```

### Pre-game model (2021 Lichess games)

```bash
python -m experiments.train_pregame_model   # about 10 seconds once the data is here
```

It needs the sampled 2021 games in `data/biglichess/` (see the next section; about 1 GB is downloaded). If they are missing, it stops and prints the commands that fetch them. It writes `models/pregame_model.joblib`, `docs/results/pregame_results.csv` and `docs/results/pregame_accuracy_by_gap.png`. If `data/games.csv` (Kaggle) is also there, it adds the comparison on the Kaggle test split.

### Big-data experiments (2021 Lichess months)

These download about 1 GB in total (only a few columns of randomly chosen row groups are read). Games are sampled with `experiments.big_data_tools.build_parts`:

```bash
python -c "from experiments.big_data_tools import build_parts as b; b('train', '2021-05', 50000, 11, 'data/biglichess/train_parts'); b('train', '2021-06', 50000, 12, 'data/biglichess/train_parts'); b('test', '2021-09', 20000, 21, 'data/biglichess/test_parts')"
python -m experiments.fresh_test                         # first live models on September 2021
python -m experiments.large_model_experiments build      # samples October 2021 (seed 31)
python -m experiments.large_model_experiments select     # settings grid: train May, validate June
python -m experiments.large_model_experiments refit      # refit on May and June, save the large models
python -m experiments.large_model_experiments final      # the one final test on October 2021
python -m experiments.external_check                     # needs a private PGN file (PRIVATE_PGN)
python -m experiments.clock_experiments build 2021-05    # the same games again, with clock features (also 2021-06 and 2021-10)
python -m experiments.clock_experiments check            # the live features must equal the earlier cache
python -m experiments.clock_experiments select           # settings: train May, validate June
python -m experiments.clock_experiments refit            # refit on May and June, save the clock models
python -m experiments.clock_experiments final            # the one final test on October 2021
python -m experiments.engine_eval_experiments build 2021-05   # analysed games with [%eval] (also 2021-06 and 2021-10)
python -m experiments.engine_eval_experiments select          # settings: train May, validate June
python -m experiments.engine_eval_experiments refit           # refit on May and June, save the engine models
python -m experiments.engine_eval_experiments final           # the one final test on October 2021
python -m experiments.engine_eval_experiments engine-check    # needs a local Stockfish (or STOCKFISH_PATH)
python -m experiments.engine_eval_experiments clock-compare   # the app's engine models with and without the clock
```

The settings grid takes about 45 minutes on a laptop. Each script writes its results table and chart to `docs/results/`. The `refit` steps also save the "with time control" model variants, which only the experiments use; they are git-ignored. The neural network (`experiments.nn_tools`, `experiments.nn_experiments`, needs torch), calibration (`experiments.calibration_experiments`) and error analysis (`experiments.error_analysis`) scripts follow the same pattern; their docstrings list their steps.

### Kaggle experiments

To rerun the first experiments, download `games.csv` from the Kaggle dataset [Chess Game Dataset (Lichess)](https://www.kaggle.com/datasets/datasnaek/chess) and save it as `data/games.csv` (the `data/` folder is git-ignored):

```bash
python -m experiments.general_experiments      # pre-game models, writes docs/results/general_model_results.csv
python -m experiments.inplay_experiments       # checkpoint models, writes docs/results/inplay_results.csv and inplay_curve.png
python -m experiments.live_model_experiments   # first live models, writes their models and docs/results/live_model_results.csv and live_model_curve.png
```

`live_model_experiments` takes about 15 minutes from scratch, or about 5 minutes when it can reuse its cached feature table (`data/live_features.csv`), and it overwrites the baseline live models. The personal analysis and `docs/results/learning_curve.png` need a private PGN file that is not in this repository.

## File map

- **`app.py`**: the Streamlit entry point: title, one-line description and the four tabs.
- **`chess_app/`**: the app's code. One module per tab (`pregame_page.py`, `analysis_page.py` with `personal_odds.py`, `live_game_page.py`, `results_page.py`), the tools they use (`pgn_tools.py`, `report_tools.py`, `eval_tools.py`, `calculator_tools.py`, `data_quality.py`, `inplay_tools.py`, `live_model_tools.py`, `live_explain.py`, `clock_tools.py`, `engine_tools.py`), shared colours (`style.py`) and file locations (`paths.py`).
- **`experiments/`**: the scripts that train and test the models (`train_pregame_model.py`, `general_experiments.py`, `inplay_experiments.py`, `live_model_experiments.py`, `fresh_test.py`, `large_model_experiments.py`, `external_check.py`, `clock_experiments.py`, `engine_eval_experiments.py`, `calibration_experiments.py`, `error_analysis.py`, `nn_experiments.py`) and their helpers (`big_data_tools.py`, `nn_tools.py`, `ml_tools.py`, `games_db.py`, `sql_report.py`).
- **`models/`**: the saved models and their metadata (see the model card).
- **`tests/`**: one `test_*.py` script per module, and `run_all.py`.
- **`docs/`**: this page, `sql_examples.md`, and `results/` with every results table and chart.

## How this was built

I built this with Claude and Claude Code as coding assistants; I chose the questions, reviewed every result and decided what to keep.
