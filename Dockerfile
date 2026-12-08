FROM python:3.13-slim

WORKDIR /app

# Install the dependencies first, so this layer is reused when only the code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Only what the app needs: the modules app.py imports (directly or
# indirectly), the saved models, the chart shown in the first tab and the theme.
COPY app.py analysis_page.py live_game_page.py calculator_tools.py eval_tools.py \
     report_tools.py pgn_tools.py inplay_tools.py live_model_tools.py live_explain.py data_quality.py ./
COPY chess_model.joblib live_model_with_ratings.joblib live_model_position_only.joblib \
     live_model_meta.json live_model_baselines.json ./
COPY live_model_large_with_ratings.joblib ./
COPY live_model_large_position_only.joblib ./
# The clock models, used for games with clock times, and what they need.
COPY live_model_clock_with_ratings.joblib live_model_clock_position_only.joblib      live_model_baselines_clock.json clock_tools.py big_data_tools.py ./
COPY images/accuracy_by_gap.png images/
# The Results tab and the results files it reads.
COPY results_page.py ./
COPY docs/fresh_test_results.csv docs/large_model_results.csv docs/nn_results.csv \
     docs/external_check_results.csv docs/
COPY docs/fresh_test_curve.png docs/large_model_curve.png docs/nn_curve.png docs/reliability.png docs/
COPY docs/clock_results.csv docs/clock_curve.png docs/
COPY .streamlit/ .streamlit/

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
