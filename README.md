# EDSL Synthetic Replication: Pew 2023 Gun Policy

Individual final report for the EDSL synthetic replication assignment. Replicates two items from Pew Research Center's June 2023 gun-policy survey (ATP Wave 129, N=5,115) using 600 AI personas across GPT-4o and Claude Sonnet 4.6, then compares the synthetic response distributions to the published human percentages.

**Author**: Shawn Luo (shawnluo@uchicago.edu)
**Coop archive**: https://www.expectedparrot.com/content/67826f55-7bbc-42c9-a91d-7242d36c65d0

---

## TL;DR of the finding

Two failure modes show up clearly:

1. **Stereotype caricature on the polarized item.** On "banning assault-style weapons," AI Democrats favor the ban at ~100% (Pew: 85%) and AI Republicans collapse to 7-18% (Pew: 42%). The AI partisan gap is roughly 2x the real one.
2. **Consensus ceiling on the bipartisan item.** On "preventing mentally ill from purchasing guns," 100% of all 1,200 AI responses favor the policy. The 12% of real Americans who oppose this policy do not exist in the synthetic sample.

Full numbers and discussion in `Shawn_Luo_EDSL_Replication_Report.docx`.

---

## Files in this folder

```
30755/
├── Shawn_Luo_EDSL_Replication_Report.docx   # final report (memo + appendix)
├── README.md                                # this file
└── src./
│   ├── run_edsl_replication.py                  # builds personas, runs EDSL survey
│   ├── compare_responses.py                     # CSV -> summary_table.csv + stats
│   └── generate_figures.py                      # summary_table.csv -> 3 figures
├── results/
│   ├── results_gpt4o.csv                        # 600 personas x 2 items, GPT-4o
│   ├──  results_claude.csv                       # 600 personas x 2 items, Claude
│   ├──  summary_table.csv                        # subgroup % favor by source
│   └── summary_stats.txt                        # MAE per model vs Pew
│
├── checkpoints/                             # per-batch CSVs (50 personas each)
│   ├── gpt4o_batch_000.csv ... batch_011.csv
│   └── claude_batch_000.csv ... batch_011.csv
│
└── figures/
    ├── fig1_assault_weapons.png             # 3-way subgroup comparison
    ├── fig2_divergence.png                  # AI minus Human by subgroup
    └── fig3_five_policies.png               # polarized vs bipartisan topline
```

---

## Workflow

```
                     Pew topline (real % favor by subgroup)
                                    │
                                    ▼
        ┌───────────────────────────────────────────────┐
        │  600 personas, weighted to ATP W129 marginals │
        │  (age, gender, race, education, party, guns)  │
        └───────────────────────────────────────────────┘
                                    │
                                    ▼
        ┌───────────────────────────────────────────────┐
        │  run_edsl_replication.py                       │
        │  • Two GUNPRIORITY1 items (verbatim Pew)       │
        │  • Five-option scale incl. "No answer"         │
        │  • Item + option order randomized per agent    │
        │  • Batches of 50 personas with checkpointing   │
        │                                                │
        │  Models: gpt-4o, claude-sonnet-4-6             │
        └───────────────────────────────────────────────┘
                          │              │
                  GPT-4o  │              │  Claude
                          ▼              ▼
                results_gpt4o.csv   results_claude.csv
                          │              │
                          └──────┬───────┘
                                 ▼
        ┌───────────────────────────────────────────────┐
        │  compare_responses.py                          │
        │  • Auto-detect EDSL wide-format columns        │
        │  • Collapse 5-pt scale to binary % favor       │
        │  • Aggregate by Overall / Party / Gun owner    │
        │  • Join to Pew published percentages           │
        │  • Compute MAE per model                       │
        └───────────────────────────────────────────────┘
                                 │
                                 ▼
                        summary_table.csv
                        summary_stats.txt
                                 │
                                 ▼
        ┌───────────────────────────────────────────────┐
        │  generate_figures.py                           │
        │  → fig1_assault_weapons.png                    │
        │  → fig2_divergence.png                         │
        │  → fig3_five_policies.png                      │
        └───────────────────────────────────────────────┘
```

---

## How to reproduce from scratch

### 1. Environment

```bash
pip install edsl pandas numpy matplotlib scipy
```

### 2. API keys (pick one path)

**Option A: Expected Parrot remote inference (recommended)**

```bash
export EXPECTED_PARROT_API_KEY=ep_...
```

Then go to the EP Settings page and enable "Run surveys remotely." EP will proxy GPT-4o and Claude for you. You need credits on your EP account.

**Option B: Direct provider keys**

```bash
export OPENAI_API_KEY=sk-...
export ANTHROPIC_API_KEY=sk-ant-...
```

Disable remote inference in EP Settings (or just don't set `EXPECTED_PARROT_API_KEY`).

### 3. Run the survey

```bash
caffeinate -dimsu python run_edsl_replication.py
```

`caffeinate` prevents macOS from sleeping mid-run, which would suspend the Python process and break the remote-inference connection. If the script crashes partway, just rerun it; existing batches in `checkpoints/` will be skipped automatically.

Expected wall time: 30-60 minutes for 2,400 model calls.

### 4. Compute summary statistics

```bash
python compare_responses.py
```

Writes `summary_table.csv` (subgroup percentages for each source) and `summary_stats.txt` (MAE per model versus Pew).

### 5. Generate figures

```bash
python generate_figures.py
```

Reads `summary_table.csv` and writes the three figures in `figures/`.

### 6. Inspect (optional)

If you ever want to look at raw EDSL columns:

```bash
python peek_csv.py
```

If a job finished on Coop but the local Python session died before saving, pull the results back:

```bash
python fetch_from_coop.py   # edit the UUID at the top first
```

---

## Reproducibility notes

- The persona random seed is fixed at 42 in `run_edsl_replication.py`. Reruns produce the same persona joint sample, but model responses are stochastic at `temperature=0.7`, so subgroup percentages may shift by a point or two between runs.
- The Pew percentages in `compare_responses.py` are hardcoded from the published topline (June 2023, GUNPRIORITY1 items b and c). If you replace the survey, update `HUMAN` accordingly.
- All EDSL responses for the final report were collected on May 22, 2026 and are archived in Coop at the link above. Anyone with the link can pull the same Results object via `fetch_from_coop.py`.

---

## Caveats

- Personas are drawn from independent marginals because Pew does not publish the full joint cross-tabulation. The synthetic sample matches each marginal but not the joint structure.
- Only six demographic attributes are modeled (age, gender, race, education, party, gun ownership). State of residence, religious tradition, and ideology beyond party ID are not.
- The five-point response scale includes "No answer," but in practice neither model ever picked it; this is itself a data-quality observation worth flagging.
- The synthetic gap between GPT-4o and Claude on the Republican subgroup is roughly 11 points, which is on the same order as the AI-to-human gap on the Democratic side. Model identity matters; a single-model replication would mislead.

---

## References

- Pew Research Center. (2023, June 28). *Gun Violence Widely Viewed as a Major and Growing National Problem.* https://www.pewresearch.org/politics/2023/06/28/gun-violence-widely-viewed-as-a-major-and-growing-national-problem/
- Santurkar, S., Durmus, E., Ladhak, F., Lee, C., Liang, P., & Hashimoto, T. (2023). Whose Opinions Do Language Models Reflect? *ICML 2023.*
- Bisbee, J., Clinton, J. D., Dorff, C., Kenkel, B., & Larson, J. M. (2024). Synthetic Replacements for Human Survey Data? The Perils of Large Language Models. *Political Analysis.*
- Argyle, L. P., Busby, E. C., Fulda, N., Gubler, J. R., Rytting, C., & Wingate, D. (2023). Out of One, Many: Using Language Models to Simulate Human Samples. *Political Analysis, 31(3), 337-351.*
- Cheng, M., Piccardi, T., & Yang, D. (2023). CoMPosT: Characterizing and Evaluating Caricature in LLM Simulations. *EMNLP 2023.*
