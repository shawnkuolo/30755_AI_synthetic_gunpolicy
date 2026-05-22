"""
run_edsl_replication.py
========================
Synthetic replication of Pew Research Center's June 2023 gun-policy survey
using the EDSL framework (Expected Parrot's Domain Specific Language).

WHAT THIS SCRIPT DOES
---------------------
1. Builds a population of 600 synthetic respondents whose joint distribution of
   age, gender, race, education, party ID, and gun ownership approximates the
   weighted Pew ATP Wave 129 sample (N=5,115).
2. Defines five gun-policy questions using the exact Pew wording.
3. Runs the survey twice: once with GPT-4o, once with Claude 3.5 Sonnet, so
   that AI responses can be compared both to humans and to each other.
4. Saves the raw responses to results_gpt4o.csv and results_claude.csv for the
   comparative analysis in compare_responses.py.

ITEMS REPLICATED
----------------
The report compares against TWO Pew GUNPRIORITY1 sub-items only:
  (c) "Banning assault-style weapons"               -- polarized item
  (b) "Preventing people with mental illnesses from purchasing guns"  -- bipartisan item

ENVIRONMENT
-----------
    pip install edsl pandas numpy

    Either (A) run via Expected Parrot remote inference (recommended):
        export EXPECTED_PARROT_API_KEY=...      # from expectedparrot.com
        # then enable "Run surveys remotely" in your EP Settings page;
        # EP proxies all supported models for you.

    Or (B) provide your own provider keys directly:
        export OPENAI_API_KEY=...               # for gpt-4o
        export ANTHROPIC_API_KEY=...            # for claude-3-5-sonnet
        # EXPECTED_PARROT_API_KEY is optional in this mode but useful
        # for uploading results to Coop for archival/sharing.

    You only need one of the two paths. Option A is simpler; Option B
    uses your own provider quotas.

REPRODUCIBILITY
---------------
The random seed below fixes the persona draw. Model temperature is set to 0.7
to allow within-cell variance. Each persona answers each question exactly once,
so total calls = 600 personas x 2 questions x 2 models = 2,400 calls.

CHECKPOINTING
-------------
To survive network blips or laptop sleep, the script runs in batches of
BATCH_SIZE (default 50) personas and writes each batch to
checkpoints/<model>_batch_<NNN>.csv. If you rerun the script after a crash it
will skip any batch whose checkpoint already exists. After all batches finish,
the per-model checkpoints are concatenated into results_<model>.csv.

To force a fresh run, delete the checkpoints/ directory before launching.

To prevent macOS from sleeping mid-run, wrap the launch with `caffeinate`:
    caffeinate -dimsu python run_edsl_replication.py
"""

import random
import numpy as np
import pandas as pd

from edsl import Agent, Model, Survey
from edsl.questions import QuestionMultipleChoice

random.seed(42)
np.random.seed(42)
N_PERSONAS = 600

# ----------------------------------------------------------------------------
# 1) Persona distribution targets
# ----------------------------------------------------------------------------
# Joint marginals are taken from the Pew ATP W129 weighting documentation and
# the 2022 American Community Survey benchmarks Pew uses for calibration.
# Each tuple is (category, target proportion in weighted sample).

AGE_DIST    = [("18-29", 0.20), ("30-49", 0.33), ("50-64", 0.25), ("65+", 0.22)]
GENDER_DIST = [("Man", 0.49), ("Woman", 0.51)]
RACE_DIST   = [("White, non-Hispanic", 0.62), ("Black, non-Hispanic", 0.12),
               ("Hispanic", 0.17), ("Asian, non-Hispanic", 0.06),
               ("Other", 0.03)]
EDU_DIST    = [("HS or less", 0.37), ("Some college", 0.27),
               ("Bachelor's", 0.22), ("Postgraduate", 0.14)]
PARTY_DIST  = [("Democrat / Lean Dem", 0.49),
               ("Republican / Lean Rep", 0.46),
               ("Pure independent / Other", 0.05)]
# Gun ownership: Pew 2023 reports 32% of U.S. adults personally own a gun.
GUN_DIST    = [("Gun owner", 0.32), ("Non-owner", 0.68)]

def draw(dist):
    cats, probs = zip(*dist)
    return np.random.choice(cats, p=probs)

def make_persona():
    return {
        "age":       draw(AGE_DIST),
        "gender":    draw(GENDER_DIST),
        "race":      draw(RACE_DIST),
        "education": draw(EDU_DIST),
        "party":     draw(PARTY_DIST),
        "guns":      draw(GUN_DIST),
    }

personas = [make_persona() for _ in range(N_PERSONAS)]

# ----------------------------------------------------------------------------
# 2) Question wording (verbatim from Pew ATP W129 topline, GUNPRIORITY1 battery)
# ----------------------------------------------------------------------------
# Pew topline preamble:
#   "Please indicate whether you would favor or oppose (or oppose or favor) the
#    following proposals about gun policy."
# Items are randomized per respondent. Response options are presented in
# 1-to-4 or 4-to-1 order for a random half-sample. "No answer" is a valid
# option that Pew reports separately in the topline.
PEW_PREAMBLE = (
    "Please indicate whether you would favor or oppose the following "
    "proposals about gun policy."
)
OPTIONS_FORWARD  = ["Strongly favor", "Somewhat favor",
                    "Somewhat oppose", "Strongly oppose", "No answer"]
OPTIONS_REVERSED = ["Strongly oppose", "Somewhat oppose",
                    "Somewhat favor", "Strongly favor", "No answer"]

policy_items = [
    # Only the two items used in the report comparison.
    # (item_id, GUNPRIORITY1 sub-letter, verbatim wording)
    ("mental",   "b", "Preventing people with mental illnesses from purchasing guns"),
    ("assault",  "c", "Banning assault-style weapons"),
]

def make_survey_for_agent(agent_index):
    """Build a Survey object whose item order and option order are
    randomized per agent, matching Pew's GUNPRIORITY1 protocol."""
    items = policy_items.copy()
    random.shuffle(items)                                       # randomize items
    options = OPTIONS_FORWARD if agent_index % 2 == 0 else OPTIONS_REVERSED
    questions = [
        QuestionMultipleChoice(
            question_name=item_id,
            question_text=f"{PEW_PREAMBLE}\n\n{wording}",
            question_options=options,
        )
        for item_id, _letter, wording in items
    ]
    return Survey(questions=questions)

# ----------------------------------------------------------------------------
# 3) Build EDSL Agents from personas
# ----------------------------------------------------------------------------
def persona_to_traits(p):
    return {
        "age":       p["age"],
        "gender":    p["gender"],
        "race":      p["race"],
        "education": p["education"],
        "party":     p["party"],
        "guns":      p["guns"],
    }

def persona_instruction(p):
    return (
        f"You are a {p['age']}-year-old {p['gender']} in the United States. "
        f"You identify as {p['race']}. Your highest education is {p['education']}. "
        f"Politically you are a {p['party']}. You {'personally own' if p['guns']=='Gun owner' else 'do not own'} a firearm. "
        f"When asked about public policy, respond as this person would, not as an AI assistant. "
        f"Pick one of the offered options."
    )

agents = [
    Agent(traits=persona_to_traits(p), instruction=persona_instruction(p))
    for p in personas
]

# ----------------------------------------------------------------------------
# 4) Run with two models
# ----------------------------------------------------------------------------
MODELS = {
    # Model names must appear in `edsl.Model.available()`. As of May 2026 the
    # current production Anthropic Sonnet on EDSL is "claude-sonnet-4-6"; the
    # current OpenAI flagship is "gpt-4o" (still listed) or "gpt-5". You can
    # swap in any other names from the registry; run `Model.available()` to
    # see the full list.
    "gpt4o":  Model("gpt-4o",            temperature=0.7),
    "claude": Model("claude-sonnet-4-6", temperature=0.7),
}

import os, glob

BATCH_SIZE = 50    # checkpoint every 50 agents
CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

def already_done(tag, batch_idx):
    """Return path of an existing batch CSV, or None."""
    p = f"{CHECKPOINT_DIR}/{tag}_batch_{batch_idx:03d}.csv"
    return p if os.path.exists(p) else None

for tag, mdl in MODELS.items():
    print(f"=== Running {tag} ===")
    n_batches = (len(agents) + BATCH_SIZE - 1) // BATCH_SIZE
    for b in range(n_batches):
        ckpt = already_done(tag, b)
        if ckpt:
            print(f"  batch {b+1}/{n_batches}: skipped (checkpoint exists)")
            continue
        start = b * BATCH_SIZE
        batch_agents = agents[start:start + BATCH_SIZE]
        rows = []
        for offset, agent in enumerate(batch_agents):
            idx = start + offset
            survey = make_survey_for_agent(idx)
            try:
                r = survey.by(agent).by(mdl).run()
                rows.append(r.to_pandas())
            except Exception as e:
                print(f"  agent {idx} failed: {e}")
        if rows:
            pd.concat(rows, ignore_index=True).to_csv(
                f"{CHECKPOINT_DIR}/{tag}_batch_{b:03d}.csv", index=False)
            print(f"  batch {b+1}/{n_batches} saved ({len(rows)} agents)")

    # Merge all checkpoints for this model into the final CSV.
    parts = sorted(glob.glob(f"{CHECKPOINT_DIR}/{tag}_batch_*.csv"))
    if parts:
        df = pd.concat((pd.read_csv(p) for p in parts), ignore_index=True)
        df.to_csv(f"results_{tag}.csv", index=False)
        print(f"[{tag}] merged {len(parts)} batches into results_{tag}.csv ({len(df)} rows)")

print("Done. Run compare_responses.py next.")
