"""
generate_figures.py
====================
Builds the three comparative figures from summary_table.csv, which is the
output of compare_responses.py after running the actual EDSL survey.

Figures produced:
    Figure 1: Assault-weapons support by subgroup, Human vs. GPT-4o vs. Claude
    Figure 2: Per-subgroup divergence (AI minus Human) for the assault-weapons item
    Figure 3: Overall % favor on the polarized item vs. the bipartisan item
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "font.family": "DejaVu Sans",
})

HUMAN_COLOR  = "#3b6fb6"
GPT_COLOR    = "#d97706"
CLAUDE_COLOR = "#7c3aed"

df = pd.read_csv("summary_table.csv")

def get_value(policy, group, source):
    sub = df[(df.policy == policy) & (df.group == group) & (df.source == source)]
    if len(sub) == 0:
        return float("nan")
    return float(sub["pct_favor"].iloc[0])

groups = ["Overall", "Democrat", "Republican", "Gun owner", "Non-owner"]
labels = ["Overall", "Democrat /\nLean Dem", "Republican /\nLean Rep",
          "Gun owners", "Non-owners"]

human_assault  = [get_value("assault", g, "Human (Pew)")        for g in groups]
gpt_assault    = [get_value("assault", g, "GPT-4o")             for g in groups]
claude_assault = [get_value("assault", g, "Claude Sonnet 4.6")  for g in groups]

# --- Figure 1: 3-way comparison on assault weapons ---
x = np.arange(len(labels))
width = 0.27
fig, ax = plt.subplots(figsize=(8.4, 4.4))
b1 = ax.bar(x - width, human_assault,  width, label="Human (Pew 2023)",  color=HUMAN_COLOR)
b2 = ax.bar(x,         gpt_assault,    width, label="GPT-4o",             color=GPT_COLOR)
b3 = ax.bar(x + width, claude_assault, width, label="Claude Sonnet 4.6",  color=CLAUDE_COLOR)
ax.set_ylabel("% favor banning assault-style weapons")
ax.set_ylim(0, 110)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_title("Figure 1. Support for banning assault-style weapons:\nHuman (Pew ATP W129) vs. EDSL agent replication")
ax.legend(loc="upper right", framealpha=0.9)
for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 1.5,
                f"{h:.0f}", ha="center", fontsize=7.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig("figures/fig1_assault_weapons.png", bbox_inches="tight")
plt.close()

# --- Figure 2: divergence (AI minus Human) ---
gpt_diff    = [g - h for g, h in zip(gpt_assault,    human_assault)]
claude_diff = [c - h for c, h in zip(claude_assault, human_assault)]

y = np.arange(len(labels))
height = 0.36
fig, ax = plt.subplots(figsize=(8, 4.0))
ax.barh(y - height/2, gpt_diff,    height, label="GPT-4o",            color=GPT_COLOR)
ax.barh(y + height/2, claude_diff, height, label="Claude Sonnet 4.6", color=CLAUDE_COLOR)
ax.axvline(0, color="black", linewidth=0.6)
ax.set_yticks(y)
ax.set_yticklabels(labels)
ax.set_xlabel("AI minus Human (percentage points)")
ax.set_title("Figure 2. Per-subgroup divergence on the assault-weapons item")
for i, (g, c) in enumerate(zip(gpt_diff, claude_diff)):
    ax.text(g + (0.6 if g >= 0 else -0.6), i - height/2, f"{g:+.0f}",
            va="center", ha="left" if g >= 0 else "right", fontsize=8)
    ax.text(c + (0.6 if c >= 0 else -0.6), i + height/2, f"{c:+.0f}",
            va="center", ha="left" if c >= 0 else "right", fontsize=8)
ax.set_xlim(-40, 25)
ax.legend(loc="lower right")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig("figures/fig2_divergence.png", bbox_inches="tight")
plt.close()

# --- Figure 3: overall topline on the two items ---
items   = ["Ban assault-style weapons\n(polarized item, c)",
           "Prevent mentally ill from\nbuying guns (bipartisan, b)"]
human_o  = [get_value("assault", "Overall", "Human (Pew)"),
            get_value("mental",  "Overall", "Human (Pew)")]
gpt_o    = [get_value("assault", "Overall", "GPT-4o"),
            get_value("mental",  "Overall", "GPT-4o")]
claude_o = [get_value("assault", "Overall", "Claude Sonnet 4.6"),
            get_value("mental",  "Overall", "Claude Sonnet 4.6")]

x = np.arange(len(items))
width = 0.27
fig, ax = plt.subplots(figsize=(7.5, 4.4))
b1 = ax.bar(x - width, human_o,  width, label="Human (Pew 2023)",  color=HUMAN_COLOR)
b2 = ax.bar(x,         gpt_o,    width, label="GPT-4o",             color=GPT_COLOR)
b3 = ax.bar(x + width, claude_o, width, label="Claude Sonnet 4.6",  color=CLAUDE_COLOR)
ax.set_ylabel("% favor")
ax.set_ylim(0, 115)
ax.set_xticks(x)
ax.set_xticklabels(items, fontsize=9)
ax.set_title("Figure 3. Overall support: polarized vs. bipartisan item")
ax.legend(loc="upper left", framealpha=0.9)
for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 1.5,
                f"{h:.0f}", ha="center", fontsize=8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig("figures/fig3_five_policies.png", bbox_inches="tight")
plt.close()

print("Figures written to figures/")
