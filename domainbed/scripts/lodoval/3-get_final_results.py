import argparse
import json
import re
from pathlib import Path

import pandas as pd

SCALAR_METRICS = ["acc", "bacc", "f1", "f1_pos0", "f1_pos1", "auroc"]
EXTRA_METRICS = ["loss", "macro_sensitivity", "macro_specificity"]
PER_CLASS_METRICS = ["sensitivity", "specificity"]  # in the log they are dicts {class: value}
MINIMIZE = {"loss"}  # validation metrics that are minimized


def _flatten_per_class(rec):
    """env0_in_sensitivity = {"0": a, "1": b} -> env0_in_sensitivity_c0, ..._c1.

    Accepts a dict (str or int keys after JSON) or a list.
    """
    for key in list(rec):
        if key.endswith(tuple(f"_{m}" for m in PER_CLASS_METRICS)) \
                and isinstance(rec[key], (dict, list)):
            value = rec.pop(key)
            items = value.items() if isinstance(value, dict) else enumerate(value)
            for cls, v in items:
                rec[f"{key}_c{cls}"] = v
    return rec


def get_data(data_dir):
    """Read ALL the steps from every results.jsonl."""
    rows = []
    for path in Path(data_dir).rglob("results.jsonl"):
        with path.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                rec = _flatten_per_class(json.loads(line))
                rec["log_file"] = str(path)
                rec["log_idx"] = i
                rows.append(rec)

    if not rows:
        raise ValueError(f"No results.jsonl with data in {data_dir}")

    df = pd.json_normalize(rows, sep=".")

    # Without --lodoval, real_test_envs has a single environment
    if (df["args.real_test_envs"].apply(len) != 1).any():
        raise ValueError("Some logs have more than one test env (are they from lodoval?).")

    df["test_env"] = df["args.real_test_envs"].str[0]
    df["model"] = df["hparams.model"]
    return df


def add_val_metric(df, metric):
    """val_metric = mean of env{j}_out_{metric} over the domains j != test_env."""
    df = df.copy()
    df["val_metric"] = float("nan")
    for te, idx in df.groupby("test_env").groups.items():
        cols = [c for c in df.columns
                if (m := re.fullmatch(rf"env(\d+)_out_{metric}", c))
                and int(m.group(1)) != te]
        if not cols:
            raise ValueError(
                f"No env*_out_{metric} columns for test_env={te}. "
                "Was it trained with rich_eval (--lodoval or --extra_metrics) "
                "and holdout_fraction > 0?")
        df.loc[idx, "val_metric"] = df.loc[idx, cols].mean(axis=1)
    return df


def select_best_step(df, metric):
    """One row per (results.jsonl, test_env): the step with the best validation.

    A single results.jsonl can contain several test_envs (main.py loops over
    them in one process), and the step restarts for each one. That is why we
    group by both. In case of a tie, the earliest step is kept.
    """
    df = add_val_metric(df, metric)
    df = df.dropna(subset=["val_metric"]).sort_values(
        ["log_file", "test_env", "step"])
    g = df.groupby(["log_file", "test_env"])["val_metric"]
    idx = g.idxmin() if metric in MINIMIZE else g.idxmax()
    return df.loc[idx].reset_index(drop=True)


def add_test_metrics(df, metrics):
    """Copy env{te}_in_{m} -> test_{m}; includes per-class sensitivity/specificity."""
    classes = sorted({
        int(m.group(1)) for c in df.columns
        if (m := re.search(r"_(?:sensitivity|specificity)_c(\d+)$", c))
    })
    names = list(metrics) + [f"{m}_c{c}" for m in PER_CLASS_METRICS for c in classes]

    for n in names:
        df[f"test_{n}"] = float("nan")
    for te, idx in df.groupby("test_env").groups.items():
        for n in names:
            src = f"env{te}_in_{n}"
            if src in df.columns:
                df.loc[idx, f"test_{n}"] = df.loc[idx, src]
    return df, [f"test_{n}" for n in names]


def print_table(df, metrics):
    df, test_cols = add_test_metrics(df, metrics)

    index = ["dataset", "trial_seed", "test_env", "model", "algorithm"]
    cols = ["args.hparams_seed", "step", "val_metric"] + test_cols

    table = (
        df[["args.dataset", "args.trial_seed", "test_env", "model",
            "args.algorithm"] + cols]
        .rename(columns={"args.dataset": "dataset",
                         "args.trial_seed": "trial_seed",
                         "args.algorithm": "algorithm",
                         "args.hparams_seed": "hparams_seed"})
        .sort_values(index)
        .set_index(index)
    )

    dups = table.index.duplicated(keep=False)
    if dups.any():
        print(f"WARNING: {dups.sum()} rows with a repeated index:")
        print(table[dups])

    with pd.option_context("display.max_rows", None,
                           "display.max_columns", None,
                           "display.width", 200,
                           "display.float_format", "{:.4f}".format):
        print(table)

    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="FINAL_RESULTS")
    parser.add_argument("--metrics", nargs="+",
                        default=SCALAR_METRICS + EXTRA_METRICS,
                        help="Test metrics to report")
    parser.add_argument("--select", default="loss",
                        choices=SCALAR_METRICS + EXTRA_METRICS,
                        help="Validation metric used to pick the step "
                             "(loss is minimized, the rest are maximized)")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    df = select_best_step(get_data(args.data_dir), args.select)
    table = print_table(df, args.metrics)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        table.reset_index().to_csv(args.out, index=False)
        print(f"CSV saved to {args.out}")


if __name__ == "__main__":
    main()