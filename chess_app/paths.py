"""Where the project's files live, so no module has to guess from the working folder."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"            # saved models and their metadata
RESULTS_DIR = ROOT / "docs" / "results"  # results tables and charts written by the experiments
DATA_DIR = ROOT / "data"                # downloaded data (git-ignored)

# The pre-game model the app uses (made by experiments/train_pregame_model.py), and the
# first pre-game model, trained on the Kaggle games, that the older experiments compare against.
PREGAME_MODEL = MODELS_DIR / "pregame_model.joblib"
KAGGLE_PREGAME_MODEL = MODELS_DIR / "pregame_model_kaggle.joblib"
