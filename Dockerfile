FROM python:3.13-slim

WORKDIR /app

# Stockfish for the engine evaluation in the "Move by move" tab (the same
# Debian package that packages.txt installs on Streamlit Community Cloud).
RUN apt-get update && apt-get install -y --no-install-recommends stockfish \
    && rm -rf /var/lib/apt/lists/*
ENV PATH="/usr/games:${PATH}"

# Install the dependencies first, so this layer is reused when only the code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Only what the app needs: its code, the models it loads, the results files
# shown in the "How accurate is it?" tab, and the theme.
COPY app.py ./
COPY chess_app/ chess_app/
COPY models/pregame_model.joblib \
     models/live_model_large_with_ratings.joblib models/live_model_large_position_only.joblib \
     models/live_model_clock_with_ratings.joblib models/live_model_clock_position_only.joblib \
     models/live_model_engine_with_ratings.joblib models/live_model_engine_position_only.joblib \
     models/live_model_engine_clock_with_ratings.joblib \
     models/live_model_meta.json models/live_model_baselines.json models/live_model_baselines_clock.json \
     models/live_model_baselines_engine.json \
     models/
COPY docs/results/pregame_results.csv docs/results/pregame_accuracy_by_gap.png \
     docs/results/fresh_test_results.csv docs/results/fresh_test_curve.png \
     docs/results/large_model_results.csv docs/results/large_model_curve.png \
     docs/results/nn_results.csv docs/results/nn_curve.png \
     docs/results/clock_results.csv docs/results/clock_curve.png \
     docs/results/engine_results.csv docs/results/engine_curve.png \
     docs/results/external_check_results.csv docs/results/reliability.png \
     docs/results/
COPY .streamlit/ .streamlit/

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
