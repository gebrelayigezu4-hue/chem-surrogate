"""Train the neural network: features now -> their change in the next 1 us.

The network is an MLP (multi-layer perceptron): 9 inputs, three hidden layers
of 256 units, 9 outputs. Each unit takes a weighted sum of the layer before and
bends it with a smooth curve (GELU). Without that bend, three layers would
collapse into one linear regression, which is the baseline we already have.

Run it from the repo root, after src/make_table.py:
    python src/train_mlp.py

Outputs:
    data/mlp_seed0.pt, ...   the trained weights (not committed)
    figures/loss.png         training and validation loss per epoch
    results/table.md         one row per seed
"""
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from make_table import COLUMNS, DATA_DIR
from scoring import ROOT, load_part, load_scaler, one_step_scores, rollout_scores, save_scores

# ---------------------------------------------------------------------------
# Settings, chosen with src/tune.py (see results/tuning.md)
# ---------------------------------------------------------------------------
WIDTH = 256              # 128 missed cold starts; 512 was hardly better and slower
HIDDEN_LAYERS = 3
LEARNING_RATE = 1e-3     # at the start; it falls smoothly to 0 by the last epoch
EPOCHS = 50              # one epoch = one pass over all training rows
BATCH = 256              # rows per weight update
SEEDS = (0, 1, 2)        # train three times: one good run could just be luck
torch.set_num_threads(1) # each network gets one core; the seeds run side by side


def build_model(width=WIDTH):
    layers, size = [], len(COLUMNS)
    for _ in range(HIDDEN_LAYERS):
        layers += [nn.Linear(size, width), nn.GELU()]
        size = width
    layers.append(nn.Linear(size, len(COLUMNS)))
    return nn.Sequential(*layers)


def as_function(model, s):
    """Wrap the network as predict_change(X) -> dX in real units.

    The network only ever sees standardized numbers, so we scale on the way in
    and undo the scaling on the way out.
    """
    def predict_change(X):
        x = torch.as_tensor((X - s["x_mean"]) / s["x_std"], dtype=torch.float32)
        with torch.no_grad():                    # no learning here, just use it
            return model(x).numpy().astype(float) * s["dx_std"] + s["dx_mean"]
    return predict_change


def load_model(seed):
    model = build_model()
    model.load_state_dict(torch.load(DATA_DIR / f"mlp_seed{seed}.pt", weights_only=True))
    return model.eval()


def train(seed, width=WIDTH, decay=True, nudged=None):
    """Train one network. Returns the model and its loss per epoch.

    decay:  let the learning rate fall smoothly to 0 by the last epoch.
    nudged: (X, dX) with one nudged copy of every training row. Each time a row
            is used, a coin toss decides between the original and the copy, so
            the number of weight updates stays the same.
    """
    torch.manual_seed(seed)                      # fixes the random starting weights
    s = load_scaler()

    def tensors(X, dX):
        x = (X - s["x_mean"]) / s["x_std"]
        y = (dX - s["dx_mean"]) / s["dx_std"]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

    train_part, val_part = load_part("train"), load_part("val")
    x, y = tensors(train_part["X"], train_part["dX"])
    x_val, y_val = tensors(val_part["X"], val_part["dX"])
    if nudged is not None:
        x_nudged, y_nudged = tensors(*nudged)
    model = build_model(width)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    if decay:
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    loss_fn = nn.MSELoss()
    history = []
    for _ in range(EPOCHS):
        order = torch.randperm(len(x))           # new order every epoch
        total = 0.0
        for start in range(0, len(x), BATCH):
            rows = order[start:start + BATCH]
            inputs, answers = x[rows], y[rows]
            if nudged is not None:
                coin = torch.rand(len(rows), 1) < 0.5
                inputs = torch.where(coin, x_nudged[rows], inputs)
                answers = torch.where(coin, y_nudged[rows], answers)
            loss = loss_fn(model(inputs), answers)    # 1. how wrong are we?
            optimizer.zero_grad()
            loss.backward()                           # 2. which way should each weight move?
            optimizer.step()                          # 3. move them a little
            total += loss.item() * len(rows)
        if decay:
            schedule.step()
        with torch.no_grad():
            history.append((total / len(x), loss_fn(model(x_val), y_val).item()))
    return model.eval(), np.array(history)


def plot_loss(histories):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for seed, h in histories.items():
        epochs = np.arange(1, len(h) + 1)
        first = seed == SEEDS[0]
        ax.plot(epochs, h[:, 0], color="#257de0", lw=1.6, alpha=0.8, label="training rows" if first else None)
        ax.plot(epochs, h[:, 1], color="#f47230", lw=1.6, alpha=0.8, label="validation rows" if first else None)
    ax.set_yscale("log")
    ax.set_xlabel("Epoch (passes over the training rows)")
    ax.set_ylabel("Mean squared error (standardized), log scale")
    ax.set_title(f"The network's one-step error while it learns ({len(histories)} random starts)",
                 loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "loss.png", dpi=150)
    plt.close(fig)


def train_and_time(seed):
    start = time.perf_counter()
    model, history = train(seed)
    return model.state_dict(), history, time.perf_counter() - start


def main():
    s, val = load_scaler(), load_part("val")
    n_weights = sum(p.numel() for p in build_model().parameters())
    print(f"MLP with {n_weights:,} weights, {EPOCHS} epochs, seeds {SEEDS}")
    histories = {}
    with ProcessPoolExecutor(len(SEEDS)) as pool:
        trained = dict(zip(SEEDS, pool.map(train_and_time, SEEDS)))
    for seed, (weights, histories[seed], seconds) in trained.items():
        torch.save(weights, DATA_DIR / f"mlp_seed{seed}.pt")
        predict_change = as_function(load_model(seed), s)
        one = one_step_scores(predict_change, val)
        roll = rollout_scores(predict_change, "val")
        save_scores(f"MLP 3×{WIDTH}, falling learning rate, seed {seed}", one, roll)
        print(f"  seed {seed}: R2 of dT {one['r2']['T']:.4f} | delay error median "
              f"{100 * roll['delay_error_median']:.1f}%, worst {100 * roll['delay_error_worst']:.1f}% | "
              f"within 10%: {roll['within_target']}/{roll['runs']} | {seconds:.0f} s")
    plot_loss(histories)
    print("Saved data/mlp_seed*.pt, figures/loss.png and results/table.md")


if __name__ == "__main__":
    main()
