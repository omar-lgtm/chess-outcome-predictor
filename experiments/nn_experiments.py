"""
A small convolutional network on the 17 x 8 x 8 board encoding (nn_tools),
compared with the large gradient boosting models on October 2021.

    python -m experiments.nn_experiments train    # trains A, B, C (and B with seed 1 if time allows); resumable
    python -m experiments.nn_experiments final    # the one final test on October 2021, then the csv and chart

Variants (scalar block from nn_tools.scalars):
    A "board"    board planes and ply
    B "ratings"  plus rating_diff, white_rating and black_rating
    C "hybrid"   plus the 47 hand-made position features (standardised on TRAIN)

Splits are by game: TRAIN is May 2021 plus 80% of June, VAL the other 20% of
June, TEST October 2021. The large boosting models saw all of May and June,
so the comparison slightly favours them.

Training: AdamW (lr 1e-3, weight decay 1e-4), batch 1024, at most 12 epochs,
early stopping with patience 2 on validation log loss. A checkpoint is saved
after every epoch to data/biglichess/nn_ckpt/ and a rerun resumes from it.
Total training is capped at 75 minutes, split evenly between A, B and C.
"""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

from experiments.general_experiments import CLASSES, model_proba, paired_bootstrap, per_game_log_loss
from experiments.large_model_experiments import (
    BANDS, MODEL_FILES, OCT_DIR, expected_calibration_error, load_parts, per_row_brier, slice_scores,
    variants,
)
from chess_app.live_model_tools import ordered_features
from experiments.nn_tools import load_split
from chess_app.paths import KAGGLE_PREGAME_MODEL, RESULTS_DIR

CKPT = Path("data/biglichess/nn_ckpt")
PLAN_FILE = CKPT / "plan.json"
RESULTS_PATH = RESULTS_DIR / "nn_results.csv"
CURVE_PATH = RESULTS_DIR / "nn_curve.png"
RUNS = [("A", "board", 0), ("B", "ratings", 0), ("C", "hybrid", 0)]
EXTRA_RUN = ("B", "ratings", 1)
NAMES = {"board": "A board", "ratings": "B ratings", "hybrid": "C hybrid"}
BATCH, MAX_EPOCHS, PATIENCE, LR, WEIGHT_DECAY = 1024, 12, 2, 1e-3, 1e-4
TOTAL_BUDGET, EXTRA_IF_UNDER = 75 * 60, 60 * 60
SLOW_EPOCH = 10 * 60


class BoardNet(nn.Module):
    """3 conv layers of 64 channels, then dense layers with the scalar block joined in."""

    def __init__(self, n_scalars):
        super().__init__()
        layers, channels = [], 17
        for _ in range(3):
            layers += [nn.Conv2d(channels, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU()]
            channels = 64
        self.conv = nn.Sequential(*layers)
        self.board_fc = nn.Sequential(nn.Flatten(), nn.Linear(64 * 8 * 8, 256), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(256 + n_scalars, 128), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(128, 3))

    def forward(self, boards, scalars):
        x = self.board_fc(self.conv(boards))
        return self.head(torch.cat([x, scalars], dim=1))


def n_parameters(model):
    return sum(p.numel() for p in model.parameters())


def run_name(letter, seed):
    return f"{letter}_seed{seed}"


# --- Data -------------------------------------------------------------------------------

def load_train(variant, half_games):
    boards, block, y, extra = load_split("train", variant, mmap=False)
    if half_games is not None:
        keep = np.isin(extra["game_idx"], np.array(half_games))
        boards, block, y = boards[keep], block[keep], y[keep]
    return boards, block, y


def predict(model, boards, block, batch=8192):
    """Probabilities (rows sum to 1) in label order 0 black, 1 draw, 2 white."""
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(boards), batch):
            b = torch.from_numpy(np.asarray(boards[start:start + batch], dtype=np.float32))
            s = torch.from_numpy(np.asarray(block[start:start + batch], dtype=np.float32))
            out.append(torch.softmax(model(b, s), dim=1).numpy())
    return np.concatenate(out).astype(np.float64)


def log_loss(y, p):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)).mean())


# --- The plan: full or half TRAIN -------------------------------------------------------

def make_plan():
    """Time ~150 batches of variant A; if a full epoch would take over 10 minutes, use half the TRAIN games."""
    if PLAN_FILE.exists():
        return json.loads(PLAN_FILE.read_text(encoding="utf-8"))
    CKPT.mkdir(parents=True, exist_ok=True)
    boards, block, y = load_train("board", None)
    torch.manual_seed(0)
    model = BoardNet(block.shape[1])
    optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.CrossEntropyLoss()
    order = np.random.default_rng(0).permutation(len(y))
    model.train()
    n_batches = 150
    for i in range(n_batches + 10):
        if i == 10:
            start = time.perf_counter()         # the first 10 batches are warm-up
        idx = np.sort(order[i * BATCH:(i + 1) * BATCH])
        loss = loss_fn(model(torch.from_numpy(boards[idx].astype(np.float32)),
                             torch.from_numpy(block[idx])), torch.from_numpy(y[idx]))
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    per_batch = (time.perf_counter() - start) / n_batches
    epoch = per_batch * len(y) / BATCH
    plan = {"estimated_epoch_seconds_full": round(epoch, 1), "half_train": epoch > SLOW_EPOCH,
            "timing_note": f"timed {n_batches} batches of variant A after 10 warm-up batches, "
                           "extrapolated to one epoch; this timing is not counted in the training budget"}
    if plan["half_train"]:
        _, _, _, extra = load_split("train", "board")
        games = np.unique(extra["game_idx"])
        half = np.sort(np.random.default_rng(0).choice(games, size=len(games) // 2, replace=False))
        plan["half_games"] = half.tolist()
    PLAN_FILE.write_text(json.dumps(plan), encoding="utf-8")
    return plan


# --- Training with checkpoints --------------------------------------------------------------

def checkpoint_path(letter, seed):
    return CKPT / f"{run_name(letter, seed)}.pt"


def load_state(letter, seed):
    path = checkpoint_path(letter, seed)
    return torch.load(path, weights_only=False) if path.exists() else None


def used_seconds():
    total = 0.0
    for letter, _, seed in RUNS + [EXTRA_RUN]:
        state = load_state(letter, seed)
        if state is not None:
            total += state["train_seconds"]
    return total


def train_run(letter, variant, seed, budget, plan):
    """Train one run until early stopping, 12 epochs or its time budget; resumes from its checkpoint."""
    state = load_state(letter, seed)
    if state is not None and state["finished"]:
        print(f"{run_name(letter, seed)}: already finished ({state['stop_reason']})")
        return state
    boards, block, y = load_train(variant, plan.get("half_games"))
    vb, vs, vy, _ = load_split("val", variant, mmap=False)
    torch.manual_seed(seed)
    model = BoardNet(block.shape[1])
    optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    if state is None:
        state = {"letter": letter, "variant": variant, "seed": seed, "epoch": 0, "history": [],
                 "best_val": float("inf"), "best_epoch": 0, "best_model": None, "bad_epochs": 0,
                 "train_seconds": 0.0, "finished": False, "stop_reason": None,
                 "n_train_positions": int(len(y)), "parameters": n_parameters(model)}
    else:
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        torch.set_rng_state(state["torch_rng"])
        print(f"{run_name(letter, seed)}: resuming after epoch {state['epoch']}")
    print(f"{run_name(letter, seed)} ({variant}): {state['parameters']:,} parameters, "
          f"{len(y):,} training positions, budget {budget / 60:.1f} min", flush=True)
    loss_fn = nn.CrossEntropyLoss()
    last_epoch_seconds = state["history"][-1]["seconds"] if state["history"] else 0.0
    while True:
        if state["epoch"] >= MAX_EPOCHS:
            state["stop_reason"] = f"reached {MAX_EPOCHS} epochs"
            break
        if state["bad_epochs"] >= PATIENCE:
            state["stop_reason"] = f"early stopping (no improvement for {PATIENCE} epochs)"
            break
        if state["train_seconds"] + last_epoch_seconds > budget:
            state["stop_reason"] = "time budget"
            break
        start = time.perf_counter()
        model.train()
        order = np.random.default_rng(seed * 1000 + state["epoch"]).permutation(len(y))
        total, count = 0.0, 0
        for i in range(0, len(y), BATCH):
            idx = np.sort(order[i:i + BATCH])
            target = torch.from_numpy(y[idx])
            loss = loss_fn(model(torch.from_numpy(boards[idx].astype(np.float32)),
                                 torch.from_numpy(block[idx])), target)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += float(loss) * len(idx)
            count += len(idx)
        val = log_loss(vy, predict(model, vb, vs))
        seconds = time.perf_counter() - start
        last_epoch_seconds = seconds
        state["epoch"] += 1
        state["train_seconds"] += seconds
        state["history"].append({"epoch": state["epoch"], "train_loss": total / count,
                                 "val_log_loss": val, "seconds": seconds})
        if val < state["best_val"] - 1e-6:
            state.update(best_val=val, best_epoch=state["epoch"], bad_epochs=0,
                         best_model={k: v.clone() for k, v in model.state_dict().items()})
        else:
            state["bad_epochs"] += 1
        state.update(model=model.state_dict(), optimiser=optimiser.state_dict(),
                     torch_rng=torch.get_rng_state())
        torch.save(state, checkpoint_path(letter, seed))
        print(f"  epoch {state['epoch']:>2}: train loss {total / count:.4f}, val log loss {val:.4f}, "
              f"{seconds:.0f} s (run total {state['train_seconds'] / 60:.1f} min)", flush=True)
    state["finished"] = True
    torch.save(state, checkpoint_path(letter, seed))
    print(f"  stopped: {state['stop_reason']}; best epoch {state['best_epoch']} "
          f"(val log loss {state['best_val']:.4f})", flush=True)
    return state


def train():
    plan = make_plan()
    print(f"Estimated full epoch: {plan['estimated_epoch_seconds_full'] / 60:.1f} min ({plan['timing_note']}).")
    if plan["half_train"]:
        print(f"Over 10 minutes, so every variant trains on a seeded random half of the TRAIN games "
              f"({len(plan['half_games'])} games).")
    else:
        print("Under 10 minutes, so every variant trains on all TRAIN games.")
    for letter, variant, seed in RUNS:
        train_run(letter, variant, seed, TOTAL_BUDGET / len(RUNS), plan)
    used = used_seconds()
    print(f"\nTraining time used by A, B and C: {used / 60:.1f} min")
    letter, variant, seed = EXTRA_RUN
    extra = load_state(letter, seed)
    if extra is not None or used < EXTRA_IF_UNDER:
        own = extra["train_seconds"] if extra is not None else 0.0
        train_run(letter, variant, seed, TOTAL_BUDGET - (used - own), plan)
    else:
        print("Over 60 minutes used, so B is not trained again with seed 1.")
    print(f"Total training time: {used_seconds() / 60:.1f} min")


# --- The final test --------------------------------------------------------------------------

def best_model(state):
    model = BoardNet({"board": 1, "ratings": 4}.get(state["variant"], 51))
    model.load_state_dict(state["best_model"])
    return model


def final():
    states = {}
    for letter, variant, seed in RUNS + [EXTRA_RUN]:
        state = load_state(letter, seed)
        if state is None:
            if (letter, variant, seed) == EXTRA_RUN:
                continue
            raise SystemExit(f"STOP: {run_name(letter, seed)} has not been trained.")
        if not state["finished"]:
            raise SystemExit(f"STOP: {run_name(letter, seed)} has not finished training.")
        states[(letter, seed)] = state

    print("FINAL TEST on October 2021, scored once, after training ended.")
    rows = load_parts(OCT_DIR)
    _, _, y_num, extra = load_split("test", "board")
    if not (np.array_equal(extra["game_idx"], rows["game_idx"].to_numpy())
            and np.array_equal(extra["ply"], rows["ply"].to_numpy())):
        raise SystemExit("STOP: the cached test arrays and the October parts are not in the same order.")
    y = np.array(CLASSES)[y_num]
    assert (y == rows["winner"].to_numpy()).all()

    proba = {}
    for (letter, seed), state in states.items():
        boards, block, _, _ = load_split("test", state["variant"])
        name = f"network {NAMES[state['variant']]}" + (f" (seed {seed})" if seed else "")
        proba[name] = predict(best_model(state), boards, block)    # 0 black, 1 draw, 2 white = CLASSES order
    columns = variants()
    for label, variant in (("boosting, position only", "position_only"), ("boosting, with ratings", "with_ratings")):
        model = joblib.load(MODEL_FILES[variant])
        proba[label] = model_proba(model, ordered_features(rows, columns[variant], model).astype(float))
    proba["pre-game, rating gap"] = model_proba(joblib.load(KAGGLE_PREGAME_MODEL),
                                                pd.DataFrame({"rating_diff": rows["rating_diff"]}))
    # The ensemble uses the network with the best VALIDATION log loss (seed 0 runs only).
    best_letter = min((s for (l, sd), s in states.items() if sd == 0), key=lambda s: s["best_val"])
    best_name = f"network {NAMES[best_letter['variant']]}"
    proba["ensemble: best network + boosting with ratings"] = (proba[best_name] + proba["boosting, with ratings"]) / 2
    print(f"Best network by validation log loss: {best_name} ({best_letter['best_val']:.4f}); used in the ensemble.")

    rows["band"] = pd.cut(rows["ply"], [0, 20, 40, 60, 90, 120], labels=[b for b, _, _ in BANDS])
    slices = [("overall", "all", np.ones(len(rows), bool))]
    slices += [("ply band", b, (rows["band"] == b).to_numpy()) for b, _, _ in BANDS]
    slices += [("time group", g, (rows["time_group"] == g).to_numpy())
               for g in ("bullet", "blitz", "rapid", "classical")]
    out = []
    for slice_type, label, mask in slices:
        for name, p in proba.items():
            out.append({"dataset": "final test 2021-10", "slice_type": slice_type, "slice": label,
                        "model": name, "n_positions": int(mask.sum()),
                        "n_games": int(rows.loc[mask, "game_idx"].nunique()), **slice_scores(y[mask], p[mask])})
    table = pd.DataFrame(out).drop(columns="dataset").round(4)
    for slice_type in table["slice_type"].unique():
        print(f"\n--- {slice_type} ---")
        print(table[table["slice_type"] == slice_type].drop(columns="slice_type").to_string(index=False))

    per_game = pd.DataFrame({"game": rows["game_idx"]})
    for name, p in proba.items():
        per_game[f"ll {name}"] = per_game_log_loss(y, p)
        per_game[f"br {name}"] = per_row_brier(y, p)
    per_game = per_game.groupby("game").mean()
    pairs = [("network B ratings", "boosting, with ratings"), ("network A board", "boosting, position only"),
             ("network C hybrid", "boosting, with ratings"),
             ("ensemble: best network + boosting with ratings", "boosting, with ratings")]
    print(f"\n=== Paired bootstrap by game ({len(per_game)} games, 1,000 resamples) ===")
    for a, b in pairs:
        for metric, prefix in (("log loss", "ll"), ("Brier", "br")):
            r = paired_bootstrap(per_game[f"{prefix} {a}"].to_numpy(), per_game[f"{prefix} {b}"].to_numpy())
            print(f"{a} minus {b}, {metric}: {r['mean_diff']:+.4f} (95% range {r['low']:+.4f} to "
                  f"{r['high']:+.4f}; negative = the first is better)")
            out.append({"dataset": "final test 2021-10", "slice_type": "bootstrap", "slice": metric,
                        "model": f"{a} minus {b}", "n_games": len(per_game), "diff": r["mean_diff"],
                        "diff_low": r["low"], "diff_high": r["high"]})

    print("\n=== Training ===")
    for (letter, seed), state in states.items():
        name = f"network {NAMES[state['variant']]}" + (f" (seed {seed})" if seed else "")
        print(f"{name}: {state['parameters']:,} parameters, {state['n_train_positions']:,} training positions, "
              f"{state['epoch']} epochs in {state['train_seconds'] / 60:.1f} min, best epoch {state['best_epoch']} "
              f"(val log loss {state['best_val']:.4f}), stopped by: {state['stop_reason']}")
        out.append({"dataset": "training", "slice_type": "run", "slice": f"seed {seed}", "model": name,
                    "parameters": state["parameters"], "n_positions": state["n_train_positions"],
                    "epochs": state["epoch"], "best_epoch": state["best_epoch"], "log_loss": state["best_val"],
                    "train_minutes": state["train_seconds"] / 60, "stop_reason": state["stop_reason"]})
        for h in state["history"]:
            out.append({"dataset": "validation 2021-06 (20% of games)", "slice_type": "epoch",
                        "slice": f"epoch {h['epoch']}", "model": name, "log_loss": h["val_log_loss"],
                        "train_loss": h["train_loss"], "train_minutes": h["seconds"] / 60})
    if (("B", 0) in states) and (("B", 1) in states):
        a, b = states[("B", 0)]["best_val"], states[("B", 1)]["best_val"]
        test_a = multiclass_ll(y, proba["network B ratings"])
        test_b = multiclass_ll(y, proba["network B ratings (seed 1)"])
        print(f"Seed noise, B: validation {a:.4f} against {b:.4f}; October {test_a:.4f} against {test_b:.4f}")

    pd.DataFrame(out).round(4).to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved {RESULTS_PATH}")
    chart(states)


def multiclass_ll(y, p):
    return float(per_game_log_loss(y, p).mean())


def chart(states):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = {("A", 0): ("#E69F00", "s", "--"), ("B", 0): ("#0072B2", "o", "-"),
             ("C", 0): ("#009E73", "^", ":"), ("B", 1): ("#CC79A7", "D", "-.")}
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=130)
    for key, state in states.items():
        colour, marker, line = style[key]
        epochs = [h["epoch"] for h in state["history"]]
        losses = [h["val_log_loss"] for h in state["history"]]
        name = f"{NAMES[state['variant']]}" + (f" (seed {key[1]})" if key[1] else "")
        ax.plot(epochs, losses, color=colour, marker=marker, linestyle=line, linewidth=2, markersize=7,
                label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation log loss (lower is better)")
    ax.set_title("Neural network: validation log loss per epoch (20% of June 2021 games)")
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(CURVE_PATH)
    print(f"Saved {CURVE_PATH}")


if __name__ == "__main__":
    stages = {"train": train, "final": final}
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        raise SystemExit("Usage: python -m experiments.nn_experiments {train|final}")
    pd.set_option("display.width", 240)
    stages[sys.argv[1]]()
