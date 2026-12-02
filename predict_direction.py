"""Time-aware random-forest baseline for 15-trading-day index direction.

The script deliberately separates threshold tuning from final testing and
ensures that every training label is known before the relevant split date.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

FEATURES = [
    "ret1", "ret5", "ret10", "ma_ratio5", "ma_ratio10", "ma_ratio20",
    "ma_ratio60", "vol5", "vol20", "volume_ratio20", "amount_ratio20",
    "hl_range", "oc_ret", "up_days_5", "up_days_10", "rsi14",
    "macd", "macd_signal", "macd_hist",
]


def build_features(raw: pd.DataFrame, horizon: int = 15) -> pd.DataFrame:
    required = {"date", "open", "close", "high", "low", "volume", "amount"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"], errors="raise")
    for column in required - {"date"}:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)

    df["ret1"] = df["close"].pct_change()
    df["ret5"] = df["close"].pct_change(5)
    df["ret10"] = df["close"].pct_change(10)
    for window in (5, 10, 20, 60):
        average = df["close"].rolling(window).mean()
        df[f"ma_ratio{window}"] = df["close"] / average - 1
    df["vol5"] = df["ret1"].rolling(5).std()
    df["vol20"] = df["ret1"].rolling(20).std()
    df["volume_ratio20"] = df["volume"] / (df["volume"].rolling(20).mean() + 1e-9)
    df["amount_ratio20"] = df["amount"] / (df["amount"].rolling(20).mean() + 1e-9)
    df["hl_range"] = (df["high"] - df["low"]) / (df["close"] + 1e-9)
    df["oc_ret"] = (df["close"] - df["open"]) / (df["open"] + 1e-9)
    df["up_days_5"] = (df["ret1"] > 0).astype(int).rolling(5).sum()
    df["up_days_10"] = (df["ret1"] > 0).astype(int).rolling(10).sum()

    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi14"] = 100 - 100 / (1 + gain / (loss + 1e-9))
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    df["future_date"] = df["date"].shift(-horizon)
    df["future_close"] = df["close"].shift(-horizon)
    df["fwd_ret"] = df["future_close"] / df["close"] - 1
    df["target"] = np.where(
        df["future_close"].notna(), (df["future_close"] > df["close"]).astype(int), np.nan
    )
    result = df.dropna(subset=FEATURES + ["target", "future_date"]).copy()
    result["target"] = result["target"].astype(int)
    return result


def make_model(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=500, max_depth=5, min_samples_leaf=20,
        class_weight="balanced_subsample", random_state=seed, n_jobs=1,
    )


def run(data: pd.DataFrame, tune_start: str, test_start: str, test_end: str, seed: int):
    tune_start_ts, test_start_ts, test_end_ts = map(pd.Timestamp, (tune_start, test_start, test_end))
    early = data[(data.date < tune_start_ts) & (data.future_date < tune_start_ts)]
    tune = data[(data.date >= tune_start_ts) & (data.date < test_start_ts) & (data.future_date < test_start_ts)]
    final_train = data[(data.date < test_start_ts) & (data.future_date < test_start_ts)]
    test = data[(data.date >= test_start_ts) & (data.date <= test_end_ts)]
    if min(len(early), len(tune), len(test)) == 0:
        raise ValueError("A time split is empty. Check the input date range and split dates.")

    tuner = make_model(seed).fit(early[FEATURES], early.target)
    tune_probability = tuner.predict_proba(tune[FEATURES])[:, 1]
    thresholds = np.arange(0.30, 0.701, 0.01)
    tune_scores = [accuracy_score(tune.target, tune_probability >= value) for value in thresholds]
    threshold = float(thresholds[int(np.argmax(tune_scores))])

    model = make_model(seed).fit(final_train[FEATURES], final_train.target)
    probability = model.predict_proba(test[FEATURES])[:, 1]
    prediction = (probability >= threshold).astype(int)
    baseline = float(max(test.target.mean(), 1 - test.target.mean()))
    metrics = {
        "threshold_selected_on_tune_set": threshold,
        "tune_accuracy": float(max(tune_scores)),
        "tune_majority_class_baseline": float(max(tune.target.mean(), 1 - tune.target.mean())),
        "test_accuracy": float(accuracy_score(test.target, prediction)),
        "majority_class_baseline": baseline,
        "test_auc": float(roc_auc_score(test.target, probability)) if test.target.nunique() == 2 else None,
        "train_rows": len(final_train), "tune_rows": len(tune), "test_rows": len(test),
        "classification_report": classification_report(test.target, prediction, output_dict=True),
        "confusion_matrix": confusion_matrix(test.target, prediction).tolist(),
    }
    results = test[["date", "close", "future_date", "future_close", "fwd_ret", "target"]].copy()
    results["pred_proba_up"] = probability
    results["pred"] = prediction
    results["correct"] = (results.target == results.pred).astype(int)
    results["cumulative_accuracy"] = results.correct.expanding().mean()
    return metrics, results


def save_plot(results: pd.DataFrame, output: Path) -> None:
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True,
        gridspec_kw={"height_ratios": [2.5, 1]},
    )
    top.plot(results.date, results.fwd_ret * 100, label="Actual 15-day return")
    top.axhline(0, color="gray", linestyle="--", linewidth=1)
    top.set_ylabel("Return (%)")
    top.grid(alpha=.25)
    bottom.plot(results.date, results.cumulative_accuracy * 100, color="#d97706")
    bottom.axhline(50, color="gray", linestyle="--", linewidth=1)
    bottom.set_ylabel("Accuracy (%)")
    bottom.set_xlabel("Test date")
    bottom.set_ylim(0, 100)
    bottom.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/private"))
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--tune-start", default="2025-07-01")
    parser.add_argument("--test-start", default="2026-01-01")
    parser.add_argument("--test-end", default="2026-06-30")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = build_features(pd.read_csv(args.input), args.horizon)
    metrics, results = run(data, args.tune_start, args.test_start, args.test_end, args.seed)
    metrics["horizon_trading_days"] = args.horizon
    (args.output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    results.to_csv(args.output / "test_predictions.csv", index=False, encoding="utf-8-sig")
    save_plot(results, args.output / "accuracy_trend.png")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

