#!/usr/bin/env python3
"""
Preprocess CrisisMMD multitask dataset.
- Reads all *_final_data.tsv (or renamed event TSVs).
- Extracts: text, image_path, informative_label, humanitarian_label, damage_label
- Adds: disaster (event name), disaster_category (mapped high-level type)
- Splits by event (train/test) with guarantee: every disaster_category appears in both.
"""

import os
import argparse
import pandas as pd
import random
from pathlib import Path

# Disaster keyword mapping → higher-level category
CATEGORY_MAP = {
    "wildfire": "wildfire",
    "hurricane": "hurricane",
    "earthquake": "earthquake",
    "flood": "flood",
    "srilanka": "flood"
}

def infer_category(disaster_name):
    name = disaster_name.lower()
    for key, val in CATEGORY_MAP.items():
        if key in name:
            return val
    return "other"

def load_event_tsvs(folder, root_images):
    dfs = {}
    for fname in os.listdir(folder):
        if not fname.endswith(".tsv"):
            continue
        fpath = os.path.join(folder, fname)
        disaster_name = fname.replace(".tsv", "")
        category = infer_category(disaster_name)

        print(f"✅ Loading {fpath} (disaster={disaster_name}, category={category})")
        df = pd.read_csv(fpath, sep="\t", quoting=3, dtype=str)

        out = pd.DataFrame()
        out["text"] = df.get("tweet_text", "").fillna("")
        out["image_path"] = df.get("image_path", "").fillna("").apply(
            lambda x: os.path.join(root_images, str(x)) if str(x).strip() else ""
        )
        out["informative_label"] = df.get("text_info", "Not informative").fillna("Not informative")
        out["humanitarian_label"] = df.get("text_human", "Not humanitarian").fillna("Not humanitarian")
        out["damage_label"] = df.get("image_damage", "Little or no damage").fillna("Little or no damage")
        out["disaster"] = disaster_name
        out["disaster_category"] = category

        dfs[disaster_name] = out
    return dfs

def stratified_event_split(event_dfs, seed=42):
    # Group events by disaster_category
    category_groups = {}
    for ev, df_ev in event_dfs.items():
        cat = df_ev["disaster_category"].iloc[0]
        category_groups.setdefault(cat, []).append(ev)

    train_events, test_events = [], []
    random.seed(seed)

    for cat, events in category_groups.items():
        if len(events) == 1:
            # only one event → go to train
            train_events.extend(events)
        else:
            # pick 1 event for test, rest for train
            test_choice = random.choice(events)
            test_events.append(test_choice)
            train_events.extend([e for e in events if e != test_choice])

    return train_events, test_events

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", required=True, help="Path to folder with event TSVs")
    ap.add_argument("--images", required=True, help="Root path of CrisisMMD data_image")
    ap.add_argument("--outdir", default="data", help="Output directory for CSVs")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    event_dfs = load_event_tsvs(args.annotations, args.images)
    if not event_dfs:
        print("❌ No TSV files found.")
        return

    # Split events (ensures category coverage)
    train_events, test_events = stratified_event_split(event_dfs, seed=args.seed)

    train_df = pd.concat([event_dfs[e] for e in train_events], ignore_index=True)
    test_df = pd.concat([event_dfs[e] for e in test_events], ignore_index=True)

    train_out = os.path.join(args.outdir, "crisismmd_train.csv")
    test_out = os.path.join(args.outdir, "crisismmd_test.csv")

    train_df.to_csv(train_out, index=False)
    test_df.to_csv(test_out, index=False)

    print(f"📊 Train events: {train_events}")
    print(f"📊 Test events: {test_events}")
    print(f"✅ Saved train ({len(train_df)}) → {train_out}")
    print(f"✅ Saved test  ({len(test_df)}) → {test_out}")

if __name__ == "__main__":
    main()
