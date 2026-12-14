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

**With Stockfish's evaluation as an input**, on 10,000 October 2021 games that had been analysed on Lichess: 65% against 60% for the model without it, and 68% against 46% in positions where material and the engine disagree, such as after a sacrifice. **With the evaluation and the clock times together** (new in the app), 67% on the same games (log loss 0.684 against 0.718 for the engine model alone); the gain comes from games decided on time. See [Engine evaluation](docs/details.md#engine-evaluation).

The before-the-game number is counted per game. The move-by-move numbers are counted over positions from move 3 to move 60. Most games are between players with similar ratings, which is hard to call, so 54% is close to what ratings alone allow. With a gap of more than 400 points it is 86%.

## Run it

Needs Python 3 (I used 3.13). From the project folder:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. For the engine evaluation in the Move by move tab, install [Stockfish](https://stockfishchess.org/download/) and put it on the PATH, or set `STOCKFISH_PATH` to the binary (Streamlit Community Cloud and the Docker image install it for you). Without it, the tab still works with the models that have no engine. A game with an engine evaluation, a clock time on every move and both ratings gets the model that uses all three.

Or with Docker:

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

In short: without an engine evaluation the models have no tactical search, almost never predict draws, and learned 2021 Lichess ratings, so treat them as a rough guide. Chess.com ratings in particular are on a different scale. Don't use the app for betting or for judging a player.
