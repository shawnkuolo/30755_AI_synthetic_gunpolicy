"""
compare_responses.py
=====================
Compares AI agent response distributions with the published Pew Research
human percentages and computes summary statistics used in the report.

Inputs
------
    results_gpt4o.csv, results_claude.csv  (raw EDSL output)

Outputs
-------
    summary_table.csv     - subgroup-level % favor for human + each AI model
    summary_stats.txt     - MAE per model, optional chi-square diagnostics

EDSL schema notes
-----------------
EDSL's Results.to_pandas() produces a WIDE DataFrame: one row per (agent,
iteration, model), with question answers stored in columns named
"answer.<question_name>" and agent traits in columns named "agent.<trait>".

This script:
  1. Loads each per-model CSV.
  2. Identifies answer columns and agent trait columns automatically.
  3. Melts to long format: one row per (agent, item, response).
  4. Maps responses to a binary % favor and aggregates by subgroup.

Human reference values come from the Pew 2023 report
"Gun Violence Widely Viewed as a Major and Growing National Problem"
(ATP Wave 129, N=5,115, June 5-11, 2023).
"""

import pandas as pd

# Pew published % favor for the two replicated GUNPRIORITY1 items, by subgroup
HUMAN = pd.DataFrame({
    "policy":   ["assault"]*5 + ["mental"]*5,
    "group":    ["Overall","Democrat","Republican","Gun owner","Non-owner"]*2,
    "pct_favor":[64,85,42,43,77,
                 88,89,88,87,89],
})

FAVOR_RESPONSES = {"Strongly favor", "Somewhat favor"}

# Map any column name we might see to the canonical trait key used in HUMAN.
TRAIT_ALIASES = {
    "party":  ["agent.party", "party", "agent_traits.party"],
    "guns":   ["agent.guns",  "guns",  "agent_traits.guns"],
}

ITEM_NAMES = ["assault", "mental"]

def find_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def normalize(df):
    """Rename whatever EDSL produced into a stable set of column names:
    party, guns, and one column per item (answer_<item>)."""
    out = pd.DataFrame(index=df.index)

    party_col = find_col(df, TRAIT_ALIASES["party"])
    guns_col  = find_col(df, TRAIT_ALIASES["guns"])
    if party_col is None or guns_col is None:
        raise RuntimeError(
            "Could not find party/guns columns. "
            f"Available columns: {list(df.columns)}"
        )

    out["party"] = df[party_col].astype(str)
    out["guns"]  = df[guns_col].astype(str)

    for item in ITEM_NAMES:
        # Try common EDSL answer-column patterns
        ans_col = find_col(df, [
            f"answer.{item}", item, f"answer_{item}", f"answers.{item}",
        ])
        if ans_col is None:
            print(f"  WARNING: no answer column found for item '{item}'")
            continue
        out[f"answer_{item}"] = df[ans_col].astype(str)
    return out

def collapse_favor(s):
    """Return % of non-null responses that count as favor."""
    s = s.dropna()
    s = s[~s.isin(["nan", "None", ""])]
    if len(s) == 0:
        return float("nan")
    return s.isin(FAVOR_RESPONSES).mean() * 100

def subgroup_pct(df, item):
    col = f"answer_{item}"
    if col not in df.columns:
        return pd.DataFrame()
    rows = [
        ("Overall",    df[col]),
        ("Democrat",   df.loc[df["party"].str.startswith("Democrat"),   col]),
        ("Republican", df.loc[df["party"].str.startswith("Republican"), col]),
        ("Gun owner",  df.loc[df["guns"]  == "Gun owner",               col]),
        ("Non-owner",  df.loc[df["guns"]  == "Non-owner",               col]),
    ]
    return pd.DataFrame([
        {"policy": item, "group": g, "pct_favor": collapse_favor(s)}
        for g, s in rows
    ])

def build_summary(csv_path, model_tag):
    print(f"\nLoading {csv_path} for {model_tag}...")
    raw = pd.read_csv(csv_path)
    print(f"  raw shape: {raw.shape}")
    norm = normalize(raw)
    print(f"  normalized columns: {list(norm.columns)}")
    parts = [subgroup_pct(norm, item) for item in ITEM_NAMES]
    parts = [p for p in parts if len(p) > 0]
    if not parts:
        raise RuntimeError(f"No usable item columns in {csv_path}")
    out = pd.concat(parts, ignore_index=True)
    out["source"] = model_tag
    return out

if __name__ == "__main__":
    frames = [HUMAN.assign(source="Human (Pew)")]
    for path, tag in [("results_gpt4o.csv", "GPT-4o"),
                      ("results_claude.csv", "Claude Sonnet 4.6")]:
        try:
            frames.append(build_summary(path, tag))
        except FileNotFoundError:
            print(f"{path}: not found, skipping")

    summary = pd.concat(frames, ignore_index=True)
    summary.to_csv("summary_table.csv", index=False)
    print("\nWrote summary_table.csv")

    with open("summary_stats.txt", "w") as f:
        for src in summary["source"].unique():
            if src == "Human (Pew)":
                continue
            merged = summary[summary["source"].isin(["Human (Pew)", src])] \
                .pivot_table(index=["policy","group"], columns="source",
                             values="pct_favor").dropna()
            if "Human (Pew)" not in merged.columns or src not in merged.columns:
                continue
            mae = (merged["Human (Pew)"] - merged[src]).abs().mean()
            f.write(f"{src}: MAE vs Pew = {mae:.2f} pp ({len(merged)} cells)\n")
            f.write(str(merged) + "\n\n")
            print(f"{src}: MAE = {mae:.2f} pp")
    print("Wrote summary_stats.txt")
