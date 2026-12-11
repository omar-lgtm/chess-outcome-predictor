# Chess Outcome Predictor

[![tests](https://github.com/omar-lgtm/chess-outcome-predictor/actions/workflows/tests.yml/badge.svg)](https://github.com/omar-lgtm/chess-outcome-predictor/actions/workflows/tests.yml)

A web app that estimates who will win a chess game (White, Black or a draw), either before the game from the two players' ratings or move by move for a game you paste. I built it to see how far simple models, trained on about 100,000 real Lichess games, can go at predicting chess results, and to test them honestly on games they never saw.

**Try it:** https://chess-outcome-predictor.streamlit.app/

## Headline numbers

All measured on 19,978 Lichess games from October 2021 that the models never saw during training.

| | Results predicted correctly |
| --- | --- |
| **Before the game**, from the two ratings | **54%** (always guessing White: 50%) |
| **Move by move**, from the position and ratings | **60%** |
| **Move by move, with clock times** | **64%** |

The before-the-game number is counted per game. The move-by-move numbers are counted over positions from move 3 to move 60. Most games are between players with similar ratings, which is hard to call, so 54% is close to what ratings alone allow. With a gap of more than 400 points it is 86%.

## Run it

Needs Python 3 (I used 3.13). From the project folder:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. Or with Docker:

```bash
docker build -t chess-outcome-predictor .
docker run --rm -p 8501:8501 chess-outcome-predictor
```

Run the tests with `python -m tests.run_all`. Retrain the pre-game model with `python -m experiments.train_pregame_model` (it needs the 2021 Lichess data; if the data is missing, it prints how to download it).

## What's in the folder

| Folder | What it holds |
| --- | --- |
| `app.py` | The app's entry point, with its four tabs |
| `chess_app/` | The app's code: one module per tab and the tools they use |
| `models/` | The saved models the app loads |
| `experiments/` | The scripts that train and test the models |
| `tests/` | One test script per module, and `run_all.py` |
| `docs/` | The detailed write-up, and every results table and chart in `docs/results/` |

## More detail

[**docs/details.md**](docs/details.md) has the full story: every experiment and its results, what did not work, the caveats and limitations, how the models were tested, the model card and the privacy notes.

In short: the models have no tactical search, almost never predict draws, and learned 2021 Lichess ratings, so treat them as a rough guide. Chess.com ratings in particular are on a different scale. Don't use the app for betting or for judging a player.
