"""The simplest model that could work: linear regression.

It predicts each column's change as a weighted sum of the 9 features. We expect
it to fail. The point is to measure how badly, so we can say what the neural
network's extra complexity buys. A result without a baseline can't be judged.

Run it from the repo root, after src/make_table.py:
    python src/train_baseline.py

Output:
    results/table.md   the row "Linear regression"
"""
from sklearn.linear_model import LinearRegression

from make_table import COLUMNS
from scoring import load_part, load_scaler, one_step_scores, rollout_scores, save_scores


def train():
    """Fit on the training rows and return predict_change(X) -> dX."""
    s = load_scaler()
    part = load_part("train")
    model = LinearRegression()
    model.fit((part["X"] - s["x_mean"]) / s["x_std"], (part["dX"] - s["dx_mean"]) / s["dx_std"])

    def predict_change(X):
        return model.predict((X - s["x_mean"]) / s["x_std"]) * s["dx_std"] + s["dx_mean"]

    return predict_change


def main():
    predict_change = train()
    one = one_step_scores(predict_change, load_part("val"))
    roll = rollout_scores(predict_change, "val")
    save_scores("Linear regression", one, roll)

    print("One step on the validation rows (1 = perfect, 0 = guessing the mean)")
    for c in COLUMNS:
        print(f"  {c:5s} R2 = {one['r2'][c]:7.3f}")
    print(f"  RMSE of the temperature change: {one['rmse']['T']:.2f} K per step")
    print(f"Rollout: {roll['ignited']} of {roll['runs']} runs ignite, "
          f"{roll['within_target']} of {roll['runs']} have a delay within 10%")
    print("Saved results/table.md")


if __name__ == "__main__":
    main()
