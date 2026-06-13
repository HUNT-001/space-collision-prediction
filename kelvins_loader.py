"""
Loader for the ESA Kelvins Collision Avoidance Challenge dataset.

Each row is one CDM. Each `event_id` is a time series of CDMs for one close
approach. The supervised target is the FINAL risk: the `risk` value in the last
CDM of each event (the one closest to time-of-closest-approach, i.e. smallest
`time_to_tca`). `risk` is log10(probability of collision); the challenge's
high-risk class is risk >= -6.

Usage:
    python kelvins_loader.py /path/to/train_data.csv
    # or import: from kelvins_loader import load_events, make_event_table
"""
import argparse
import numpy as np
import pandas as pd

HIGH_RISK_THRESHOLD = -6.0          # ESA challenge definition of a high-risk event
NONHIGH_FLOOR = -30.0               # risk values are floored at -30 in the data


def load_cdms(path: str) -> pd.DataFrame:
    """Load the raw per-CDM table and sort each event chronologically."""
    df = pd.read_csv(path)
    # smaller time_to_tca == closer to closest approach == later in time
    df = df.sort_values(["event_id", "time_to_tca"], ascending=[True, False])
    return df.reset_index(drop=True)


def make_event_table(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse to one row per event with the target label = final-CDM risk.

    Returns the last CDM of each event (closest to TCA) plus:
      - n_cdms:        how many CDMs were observed for the event
      - final_risk:    the label (log10 Pc in the last CDM)
      - high_risk:     bool, final_risk >= HIGH_RISK_THRESHOLD
    """
    last = df.sort_values("time_to_tca").groupby("event_id", as_index=False).first()
    counts = df.groupby("event_id").size().rename("n_cdms")
    last = last.merge(counts, on="event_id")
    last["final_risk"] = last["risk"]
    last["high_risk"] = last["final_risk"] >= HIGH_RISK_THRESHOLD
    return last


def split_by_event(df: pd.DataFrame, val_frac: float = 0.2, seed: int = 42):
    """Train/val split at the EVENT level (never split CDMs of one event across
    the two sets, or you leak)."""
    rng = np.random.default_rng(seed)
    events = df["event_id"].unique()
    rng.shuffle(events)
    n_val = int(len(events) * val_frac)
    val_ids = set(events[:n_val])
    is_val = df["event_id"].isin(val_ids)
    return df[~is_val].copy(), df[is_val].copy()


def summary(df: pd.DataFrame):
    ev = make_event_table(df)
    print(f"CDM rows ............. {len(df):,}")
    print(f"unique events ........ {ev['event_id'].nunique():,}")
    print(f"CDMs/event ........... min {ev['n_cdms'].min()}, "
          f"median {int(ev['n_cdms'].median())}, max {ev['n_cdms'].max()}")
    print(f"time_to_tca (days) ... {df['time_to_tca'].min():.2f} to {df['time_to_tca'].max():.2f}")
    hi = int(ev["high_risk"].sum())
    print(f"high-risk events ..... {hi:,} / {len(ev):,} = {100*hi/len(ev):.2f}%  (final risk >= {HIGH_RISK_THRESHOLD})")
    print(f"final_risk ........... min {ev['final_risk'].min():.2f}, "
          f"median {ev['final_risk'].median():.2f}, max {ev['final_risk'].max():.2f}")
    miss = df.isna().mean().sort_values(ascending=False)
    miss = miss[miss > 0].head(8)
    if len(miss):
        print("top columns by missing fraction:")
        for c, v in miss.items():
            print(f"   {c:<28} {100*v:5.1f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="path to train_data.csv or test_data.csv")
    args = ap.parse_args()
    df = load_cdms(args.path)
    summary(df)
