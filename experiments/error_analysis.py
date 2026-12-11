"""
Error analysis of the large with-ratings live model (the one the app uses)
on the October 2021 test positions, plies 5 to 120.

This is analysis, not model selection: nothing here is used to choose or
change a model.

Run it with:  python -m experiments.error_analysis
Writes docs/results/error_analysis.csv (aggregate rows only) and docs/results/reliability.png.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.general_experiments import CLASSES, model_proba, per_game_log_loss
from experiments.large_model_experiments import BANDS, OCT_DIR, load_parts, per_row_brier, slice_scores
from chess_app.live_model_tools import APP_MODELS, load_bundle, ordered_features
from chess_app.paths import RESULTS_DIR

RESULTS_PATH = RESULTS_DIR / "error_analysis.csv"
PLOT_PATH = RESULTS_DIR / "reliability.png"
RATING_BANDS = ([0, 1200, 1500, 1800, 2100, np.inf],
                ["under 1200", "1200 to 1500", "1500 to 1800", "1800 to 2100", "over 2100"])
GAP_BUCKETS = ([0, 50, 100, 200, np.inf], ["0 to 50", "50 to 100", "100 to 200", "over 200"])
DRAW_THRESHOLD = 0.25
# Okabe-Ito colours (colour-blind safe), one per class.
CLASS_STYLE = {"white": ("#0072B2", "o"), "draw": ("#E69F00", "s"), "black": ("#009E73", "^")}


def reliability(p, actual, bins=10):
    """Equal-count bins: mean predicted against observed rate, with counts."""
    order = pd.Series(p).rank(method="first")
    bin_no = pd.qcut(order, bins, labels=False) + 1
    return (pd.DataFrame({"bin": bin_no, "p": p, "a": actual.astype(float)})
            .groupby("bin").agg(positions=("a", "size"), mean_predicted=("p", "mean"),
                                observed=("a", "mean")).reset_index())


def main():
    print("Analysis, not model selection: the large with-ratings model (as the app loads it) on "
          "October 2021, plies 5 to 120. Nothing here is used to choose or change a model.")
    bundle = load_bundle(models=APP_MODELS)
    model, names = bundle["with_ratings"], bundle["meta"]["features_with_ratings"]
    rows = load_parts(OCT_DIR)
    y = rows["winner"].to_numpy()
    p = model_proba(model, ordered_features(rows, names, model).astype(float))      # CLASSES order
    loss = per_game_log_loss(y, p)
    brier = per_row_brier(y, p)
    print(f"{rows['game_idx'].nunique()} games, {len(rows)} positions; overall log loss {loss.mean():.4f}, "
          f"Brier {brier.mean():.4f}")
    out = []

    # --- 1. Reliability ----------------------------------------------------------------------
    print("\n=== 1. Reliability (10 equal-count bins) ===")
    tables = {}
    for cls in ("white", "draw", "black"):
        table = reliability(p[:, CLASSES.index(cls)], y == cls)
        tables[cls] = table
        print(f"P({cls}):")
        print(table.round(4).to_string(index=False))
        for r in table.itertuples():
            out.append({"section": "reliability", "group_type": f"P({cls})", "group": f"bin {r.bin}",
                        "positions": r.positions, "mean_predicted": r.mean_predicted, "observed": r.observed})
    plot(tables)

    # --- 2. Errors by group -------------------------------------------------------------------
    average = (rows["white_rating"] + rows["black_rating"]) / 2
    rows["rating band"] = pd.cut(average, RATING_BANDS[0], labels=RATING_BANDS[1], right=False)
    rows["rating gap"] = pd.cut(rows["rating_diff"].abs(), GAP_BUCKETS[0], labels=GAP_BUCKETS[1], right=False)
    rows["ply band"] = pd.cut(rows["ply"], [0, 20, 40, 60, 90, 120], labels=[b for b, _, _ in BANDS])
    rows["time group"] = rows["time_group"]
    rows["termination"] = np.where(rows["ends_on_time"], "ends on time", "does not end on time")
    print("\n=== 2. Errors by group ===")
    total = loss.sum()
    for group_type in ("rating band", "rating gap", "ply band", "time group", "termination"):
        groups = [g for g in rows[group_type].astype(str).unique() if g != "nan"]
        order = (list(rows[group_type].cat.categories) if hasattr(rows[group_type], "cat")
                 else sorted(groups))
        lines = []
        for g in order:
            mask = (rows[group_type].astype(str) == str(g)).to_numpy()
            if mask.sum() == 0:
                continue
            s = slice_scores(y[mask], p[mask])
            lines.append({"group": g, "positions": int(mask.sum()), "share_of_positions": mask.mean(),
                          "log_loss": s["log_loss"], "brier": s["brier"], "ece": s["ece"],
                          "share_of_total_log_loss": loss[mask].sum() / total})
        table = pd.DataFrame(lines)
        print(f"-- {group_type} --")
        print(table.round(4).to_string(index=False))
        out += [{"section": "errors by group", "group_type": group_type, **line} for line in lines]

    # --- 3. Draws -------------------------------------------------------------------------------
    print("\n=== 3. Draws ===")
    p_draw = p[:, CLASSES.index("draw")]
    is_draw = y == "draw"
    for group_type in ("ply band", "rating band"):
        lines = []
        for g in rows[group_type].cat.categories:
            mask = (rows[group_type] == g).to_numpy()
            if mask.sum():
                lines.append({"group": g, "positions": int(mask.sum()),
                              "mean_predicted": p_draw[mask].mean(), "observed": is_draw[mask].mean()})
        print(f"-- predicted against actual draw rate, by {group_type} --")
        print(pd.DataFrame(lines).round(4).to_string(index=False))
        out += [{"section": "draws", "group_type": f"draw rate by {group_type}", **line} for line in lines]
    called = p_draw >= DRAW_THRESHOLD
    precision = is_draw[called].mean() if called.any() else float("nan")
    recall = called[is_draw].mean()
    argmax_draw = (p.argmax(axis=1) == CLASSES.index("draw")).mean()
    print(f"Draw called when P(draw) >= {DRAW_THRESHOLD}: {called.mean():.2%} of positions; "
          f"precision {precision:.3f}, recall {recall:.3f}")
    print(f"Share of positions where draw is the most likely class: {argmax_draw:.4%}")
    out += [{"section": "draws", "group_type": "threshold 0.25", "group": "share called", "value": called.mean()},
            {"section": "draws", "group_type": "threshold 0.25", "group": "precision", "value": precision},
            {"section": "draws", "group_type": "threshold 0.25", "group": "recall", "value": recall},
            {"section": "draws", "group_type": "most likely class", "group": "share draw", "value": argmax_draw}]

    # --- 4. The 15 worst positions (printed only, not saved) ----------------------------------------
    print("\n=== 4. The 15 worst positions by log loss (printed only; no ids, names or moves) ===")
    worst = np.argsort(-loss)[:15]
    table = pd.DataFrame({
        "ply": rows["ply"].to_numpy()[worst],
        "rating gap (W-B)": rows["rating_diff"].to_numpy()[worst].astype(int),
        "material balance": rows["material_balance"].to_numpy()[worst],
        "to move": np.where(rows["white_to_move"].to_numpy()[worst] == 1, "White", "Black"),
        "result": y[worst], "ends on time": rows["ends_on_time"].to_numpy()[worst],
        "P(white)": p[worst, CLASSES.index("white")], "P(draw)": p[worst, CLASSES.index("draw")],
        "P(black)": p[worst, CLASSES.index("black")], "loss": loss[worst],
    })
    print(table.round(3).to_string(index=False))
    summary = {"share ending on time": table["ends on time"].mean(),
               "share draws": (table["result"] == "draw").mean()}
    print("Among these 15: " + ", ".join(f"{k} {v:.0%}" for k, v in summary.items()))
    out += [{"section": "worst 15 positions", "group_type": "summary", "group": k, "value": v}
            for k, v in summary.items()]

    pd.DataFrame(out).round(4).to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved {RESULTS_PATH} (aggregate rows only)")


def plot(tables):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), dpi=130)
    for ax, cls in zip(axes, ("white", "draw", "black")):
        table, (colour, marker) = tables[cls], CLASS_STYLE[cls]
        top = max(table["mean_predicted"].max(), table["observed"].max()) * 1.08
        ax.plot([0, top], [0, top], color="#888888", linestyle="--", linewidth=1, label="perfect calibration")
        ax.plot(table["mean_predicted"], table["observed"], color=colour, marker=marker, linewidth=2,
                markersize=7, label=f"model, P({cls})")
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_title(f"P({cls} wins)" if cls != "draw" else "P(draw)")
        ax.set_xlabel("Mean predicted probability")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_ylabel("Observed rate")
    fig.suptitle("Reliability of the large with-ratings model, October 2021 (10 equal-count bins)")
    fig.tight_layout()
    fig.savefig(PLOT_PATH)
    print(f"Saved {PLOT_PATH}")


if __name__ == "__main__":
    pd.set_option("display.width", 240)
    main()
