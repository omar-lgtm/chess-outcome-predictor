# Chess Outcome Predictor

[![tests](https://github.com/omar-lgtm/chess-outcome-predictor/actions/workflows/tests.yml/badge.svg)](https://github.com/omar-lgtm/chess-outcome-predictor/actions/workflows/tests.yml)

I built this project to see how far simple models can go in predicting chess results. It is a Streamlit app with three parts: a pre-game prediction from the two players' ratings, an analysis of a player's own games uploaded as a PGN file, and a "Live game" view that estimates the chances of a white win, a draw and a black win after every move of a pasted game. Along the way I compared the models I shipped with alternatives and baselines, and I note below what did not work.

**Live demo:** https://chess-outcome-predictor.streamlit.app/

**Repository:** https://github.com/omar-lgtm/chess-outcome-predictor

## What the app does

- **Predict a game.** Enter two ratings and see the probabilities of a white win, a draw and a black win from a logistic regression trained on about 19,000 Lichess games.
- **Your personal odds** (bottom of the first tab, after you upload games in the second tab). Three answers side by side: the general model, a personal curve fitted on your own games with a likely range, and your actual record in past games with a similar rating gap.
- **Analyse your games.** Upload a PGN export from Lichess or Chess.com. The app predicts each game's expected score from the rating gap and shows where you score clearly above or below that, by opening, time control and year.
- **Live game.** Paste a move list or a PGN (or load the Opera Game as an example). The app shows a stacked chart of the three probabilities for every ply, the board at any ply, and the three biggest swings in the estimate.

## Results at a glance

### Pre-game model (Lichess games)

Test set: 2,867 games. Log loss and Brier score: lower is better.

| Model | Features | Test accuracy | Test log loss |
| --- | --- | --- | --- |
| Always "white wins" | none | 0.4995 | 0.8477 |
| Saved model: logistic regression | rating gap only | 0.6195 | 0.7722 |
| Gradient boosting + isotonic calibration | all pre-game features and opening | 0.6163 | 0.7688 |
| Logistic regression | all pre-game features and opening | 0.609 | 0.7693 |
| Soft voting (LR + RF + GB) | all pre-game features and opening | 0.6107 | 0.7705 |
| Random forest | all pre-game features and opening | 0.6135 | 0.7790 |

The best alternative is about 0.003 better in log loss than the saved model, which is within noise (see below), so the app keeps the simple model.

### Personal analysis (one player's Chess.com games)

Measured on one player's games; the file is private and not in this repository. 3,604 clean games, all as White. The first 2,522 games were used to fit and the newest 1,082 to test. Brier score on the expected score, lower is better.

| Predictor | Test Brier score |
| --- | --- |
| Constant (average score) | 0.2443 |
| General Lichess model | 0.2283 |
| Elo formula | 0.2220 |
| Personal logistic curve on the rating gap | 0.2076 |

### Live game model (Lichess games replayed move by move)

Test set: 33,222 positions from 2,823 games. Accuracy by ply range (a ply is a half-move):

| Model | 5 to 20 | 25 to 40 | 45 to 60 | 65 to 90 | 95 to 120 |
| --- | --- | --- | --- | --- | --- |
| Gradient boosting with ratings | 0.621 | 0.670 | 0.722 | 0.721 | 0.756 |
| Gradient boosting, position only | 0.535 | 0.640 | 0.700 | 0.724 | 0.763 |
| Ratings only (logistic regression) | 0.615 | 0.602 | 0.585 | 0.554 | 0.493 |
| "More material wins" rule | 0.520 | 0.602 | 0.677 | 0.709 | 0.734 |

Overall test log loss: 0.7075 with ratings against 0.8148 for ratings only. The model with ratings uses the board, the move number, the rating gap and both ratings; it does not use the time control.

![Personal curve learning curve](docs/learning_curve.png)

The learning curve above is measured on one player's games; the file is private and not in this repository. It shows the personal curve's mean Brier score on the newest 1,082 games when it is fitted on random subsets of the older games, with the 10th to 90th percentile band over 30 repeats.

![Live game probabilities by ply](docs/live_model_curve.png)

## What I tested and what I found

**Pre-game.** The rating gap carries almost all the information. Adding both ratings, the time control, the rated flag and the opening each moved test log loss by less than 0.003 (logistic regression: 0.7722, 0.7704, 0.7705, 0.7693; gradient boosting: 0.7745, 0.7721, 0.7731, 0.7721). Permutation importance agrees: the rating gap scores 0.094, the individual ratings about 0.007 to 0.009, and the opening about 0.003. A paired bootstrap of the soft voting ensemble minus the saved model gives -0.0017 (95% range -0.0055 to 0.0018), so the more complex models are not reliably better. The opening is only known after the first moves, so I count it as early-game information rather than pre-game information.

**Personal analysis.** These numbers were measured on one player's games; the file is private and not in this repository. The personal curve beats the Elo formula (paired bootstrap -0.0144, 95% range -0.0216 to -0.0071) and the constant (-0.0367, range -0.0467 to -0.0263). Its slope is about 1.96 per 100 rating points against 0.576 for Elo, roughly 3.4 times steeper. I do not know why. Form, streak and time-control features added nothing measurable: gradient boosting scored 0.2078, a random forest 0.2085 and logistic regression with extra features 0.2087. On the newest games the curve was about 3 points too optimistic (mean predicted 0.572, actual 0.538). The learning curve shows that 50 games already beat Elo on average, but the 10th to 90th percentile band still reaches above the Elo line; from 100 games the whole band is below both the Elo and the general-model lines, and there is little gain beyond about 800 games (mean Brier 0.2195 at 50 games, 0.2113 at 100, 0.2078 at 800 and 0.2076 with all 2,522). The app therefore shows a personal number only with at least 200 clean games and a rating gap inside the 5th to 95th percentile of the user's own gaps, and it always shows the actual record in similar games next to it.

**Live game.** The position matters more as the game goes on. Early on, the ratings are the better signal. In the later ply ranges the position-only model is about as accurate as the model with ratings (0.724 against 0.721 at plies 65 to 90 and 0.763 against 0.756 at plies 95 to 120, which is within noise), while the ratings-only model falls below 50%. A paired bootstrap by game gives -0.0898 (95% range -0.0985 to -0.0805) for the model with ratings minus ratings only, and -0.0458 (-0.0550 to -0.0364) for with ratings minus position only. The calibration error of P(White wins) is 0.012 overall and between 0.011 and 0.045 across the ply ranges; the 95 to 120 range is above my own limit of 0.03. A calibrated version was tried and was worse (overall log loss 0.7131 against 0.7075), so it is not used. The estimates are therefore less reliable after ply 60. Material balance is by far the most important feature (permutation importance 0.153), then the rating gap (0.075); everything else is 0.010 or less (mobility 0.009 to 0.010, the individual ratings about 0.003). One model for all moves ties or beats the separate per-checkpoint gradient boosting models at plies 10, 20, 30 and 60 and is slightly worse at ply 40 (log loss 0.6922 against 0.6890). Positions between the training plies score only 0.0002 to 0.0126 worse in log loss, so the app shows the curve at every move. The tuning (learning rate 0.03 or 0.05, depth 3 or 4) chose the smallest settings in the grid again, so a smaller setting might do slightly better.

## What did not work

- **Predicting draws.** Draw recall is 0 for every pre-game model. Draws are about 5% of games and nothing I tried separates them from decisive games. In the original notebook, class weighting made the model predict some draws, but only about 6% of those were right and accuracy fell to 51 to 54%.
- **More complex pre-game models.** Gradient boosting, random forests, a neural network and an ensemble did not beat logistic regression on the rating gap by more than noise. A random forest with unlimited depth overfit badly in the original notebook (85% train accuracy, 58% validation).
- **Recency weighting** of the personal curve: 0.2077 to 0.2089 against 0.2076 unweighted (bootstrap +0.0005, range -0.0012 to 0.0021), and it did not fix the optimism on the newest games. Measured on one player's games; the file is private and not in this repository.
- **A time-control adjustment** to the personal curve scored 0.2068, but the gain was not reliable.
- **Time control in the live model.** The first version of the live model used the time control and a "rated" flag as inputs. Only 204 of the 19,113 training games have a base time of 1 to 4 minutes, and the 56 three-minute games went 57% to Black with no draws, so the model said Black wins about 65 to 69% at every move of a 3-minute game. I found this while testing real Chess.com style input, traced it, and removed the two features. The new model scores about the same (new minus old log loss -0.0028, 95% range -0.0078 to 0.0022, so not reliably different).
- **The neural network** for in-game prediction was the worst of the three models in log loss at every checkpoint except 60 plies, where logistic regression was worse.

## Limitations

- **No tactics.** The live model has no search, so it can badly misjudge sacrifices and mating attacks. The Opera Game example in the app shows this: the model favours Black just before White mates.
- **Draws are almost never predicted.**
- **Different rating scales.** Chess.com and Lichess ratings are not on the same scale, so the Lichess-trained model is only a rough guide for Chess.com games.
- **One player.** The personal analysis was developed and tested on one player's games, and the 200-game threshold comes from that one player.
- **A reused test set.** The test games from the 20,058-row Lichess file were used across several experiments. A fresh set of games would be a stronger final test; I have not done that yet.
- **Rating gaps outside a player's own range** are not predicted by the personal curve.
- **Old ratings.** Ratings of recent Lichess players may differ from those in this dataset.
- **Bullet and blitz.** The live model learned mostly from games of 5 minutes or longer, so its estimates for bullet and blitz games are less reliable. The time control is not used.
- **Later in the game.** The in-game estimates are not shown before ply 5, are less well calibrated after ply 60, and are least reliable after ply 120, where there is much less data.
- **Other endings.** Checkmate, stalemate and insufficient material are shown as the real result, not as model estimates. Other draws and resignations are not detected.

## Method notes

- **Leakage.** No feature known only after the game is used: not the result, the number of moves, how the game ended or later moves. In-game rows use only the board after that ply plus pre-game information, and the code has a guard that rejects forbidden columns.
- **Game-level splits.** The Lichess data is split 70/15/15, stratified on the result, with random_state=42. Every position from a game stays in that game's split, and cross-validation for the live model is grouped by game. The personal analysis is split by date: older games to fit, newer games to test.
- **Duplicates.** The file has 20,058 rows; 945 repeated game ids were dropped before splitting, leaving 19,113 games. 318 games shorter than 5 plies have no live-model positions.
- **Model choice.** All settings were chosen by cross-validation on the development data only. The test set was scored once per model and never used to choose anything.
- **Bootstrap ranges.** "95% range" means a paired bootstrap: test games are resampled 1,000 times and the difference between two models is recomputed each time. If the range includes 0, the difference is not reliable.
- **Log loss:** the average of minus the log of the probability the model gave to the actual result; lower is better, and it punishes confident mistakes.
- **Brier score:** the average squared gap between the predicted and the actual score; lower is better, and 0.25 is what always predicting 50% would get on decisive games.

## Model card

- **Purpose.** Estimate the chances of a white win, a draw and a black win before a game (from ratings) and during a game (from the position), for learning and curiosity.
- **Data.** 19,113 unique Lichess games from the Kaggle dataset [Chess Game Dataset (Lichess)](https://www.kaggle.com/datasets/datasnaek/chess). The live model uses 219,312 positions from 18,795 of them, one every 5 plies from ply 5 to 120.
- **Features.** Pre-game: the rating gap (white minus black). Live: material and piece counts, castling rights and king position, development, centre control, mobility, pawn structure (doubled, isolated and passed pawns), check, and pieces attacked but not defended, plus the ply number (47 features), and optionally the rating gap and both ratings (50 features). No time control and no "rated" flag.
- **Models.** Pre-game: logistic regression (`chess_model.joblib`). Live: gradient boosting with learning rate 0.03 and depth 3, tuned by 3-fold cross-validation grouped by game over learning rate 0.03 or 0.05 and depth 3 or 4, saved with and without ratings (`live_model_with_ratings.joblib`, `live_model_position_only.joblib`, settings in `live_model_meta.json`).
- **Metrics.** Pre-game test accuracy 0.6195 and log loss 0.7722. Live test log loss 0.7075 with ratings, calibration error 0.012 overall (0.045 after ply 95).
- **Intended use.** Exploring how ratings and simple position features relate to results, and looking back at a finished game.
- **Out of scope.** Advice during a live game, betting, judging a player's strength or honesty, or replacing a chess engine.
- **Known weaknesses.** No tactical search, no draw prediction, Lichess ratings from the dataset's time period, few bullet and blitz games, and less data for long games. The first pre-game model was trained in a notebook that is not in this repository; the saved model scores about 0.62 accuracy on the re-split, deduplicated test set.

## Privacy

- Uploaded PGN files and pasted games are processed in the server's memory and are not saved to disk or to a database.
- The personal analysis keeps the cleaned games, without any names, in the browser session's state only, and you can clear them from the page.
- The Live game tab reads only the moves and the WhiteElo and BlackElo headers. It does not read TimeControl or Event, and player names, sites and dates are ignored and never shown.
- The page reads games with a quiet parser so that header text is not written to the server log. I have not audited the hosting platform's own logs.

## Run it locally and reproduce the experiments

Requires Python 3 (I used 3.13). From the project folder:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

### Run with Docker

```bash
docker build -t chess-outcome-predictor .
docker run --rm -p 8501:8501 chess-outcome-predictor
```

Then open http://localhost:8501.

To rerun the experiments, download `games.csv` from the Kaggle dataset [Chess Game Dataset (Lichess)](https://www.kaggle.com/datasets/datasnaek/chess) and save it as `data/games.csv` (the `data/` folder is git-ignored). The charts need matplotlib, which the app does not:

```bash
pip install matplotlib
python general_experiments.py      # pre-game models, writes docs/general_model_results.csv
python inplay_experiments.py       # checkpoint models, writes docs/inplay_results.csv and docs/inplay_curve.png
python live_model_experiments.py   # live model, writes the .joblib files, docs/live_model_results.csv and docs/live_model_curve.png
```

`live_model_experiments.py` takes about 15 minutes from scratch, or about 5 minutes when it can reuse its cached feature table (`data/live_features.csv`), and it overwrites the saved live models. The personal analysis and `docs/learning_curve.png` need a private PGN file that is not in this repository.

Tests. Most use made-up games and the saved models only. `test_pgn_tools.py` and `test_report_tools.py` also have a second part that reads a private PGN file. When that file is missing, they run the made-up tests, print a line saying the second part was skipped, and finish normally. Set the `PRIVATE_PGN` environment variable to point them at your own PGN file.

```bash
python test_pgn_tools.py
python test_report_tools.py
python test_ml_tools.py
python test_eval_tools.py
python test_calculator_tools.py
python test_general_experiments.py
python test_inplay_tools.py
python test_live_model_tools.py
python test_live_game_page.py
```

### File map

- **App:** `app.py` (page and first tab), `analysis_page.py` (Analyse your games), `live_game_page.py` (Live game).
- **Tools:** `pgn_tools.py`, `report_tools.py`, `ml_tools.py`, `eval_tools.py`, `calculator_tools.py`, `inplay_tools.py`, `live_model_tools.py`.
- **Experiments:** `general_experiments.py`, `inplay_experiments.py`, `live_model_experiments.py`, with results and charts in `docs/`.
- **Models:** `chess_model.joblib`, `live_model_with_ratings.joblib`, `live_model_position_only.joblib`, `live_model_meta.json`.

## How this was built

I built this with Claude and Claude Code as coding assistants; I chose the questions, reviewed every result and decided what to keep.
