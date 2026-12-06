import os
import time
import pandas as pd
from tqdm import tqdm
from openai import OpenAI
from dotenv import load_dotenv
        

load_dotenv()

# ── Prompt ────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """
Your task is to annotate descriptions of scientific figures from neuroscience research according to the following four-level semantic model.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
THE FOUR-LEVEL MODEL
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Each figure contains two parts: an IMAGE (e.g. brain scan, anatomical map) and a CHART (e.g. scatter plot, bar graph). Descriptions may draw on both.

L1 — ELEMENTAL PROPERTIES
  Content that names or locates something directly visible in one part of the figure, with no
  interpretation required. This type of content identifies what is shown, where, and how.
  Covers: region names, axis labels, chart type, what an arrow or highlight points to, how many
  panels there are, what a color or mark represents.
  Test: could a reader produce this by looking at a single element of the figure, without
  needing to compare or relate anything?
  Examples: "the MRI image points to the superior cerebellar peduncle", "the x-axis shows
  symptom severity", "the highlighted region is on the right side of the brain".

L2 — OBSERVED RELATIONSHIPS WITHIN THE FIGURE
  Content that reports a trend, difference, or co-occurrence readable directly from the figure.
  The claim restates what the data shows — a direction, a level, a gap — without characterising
  its shape or explaining its cause.
  Covers: directional trends, group differences, regional comparisons, magnitude statements,
  co-occurrence of values across image and chart.
  Test: does the claim report what is visible — a direction, a level, a difference — without
  naming the structure of the pattern or explaining what caused it?

  DOES NOT COVER — do not classify as L2 if the claim:
    - Names the shape or logic of a pattern rather than just reporting it. The test is
      whether the claim answers "what kind of effect is this?" rather than "what did the
      data show?". A claim that an effect only appears in one subgroup, only above a
      severity threshold, or is absent where expected names a structure — even if it
      sounds like a simple observation.                                             (→ L3)
    - Draws on knowledge of what a brain region or pathway normally does to interpret
      the observation. If the claim could not be made by someone who has never studied
      neuroscience, it is not L2.                                                   (→ L4)
  NOTE: The surface form of a claim does not determine its level. A claim can sound
  like a direct data reading while actually rendering a judgment about pattern structure
  or importing real-world knowledge. Before classifying as L2, ask: is this claim
  simply pointing at what the figure shows, or is it characterising what the figure
  amounts to? The former is L2; the latter is L3 or higher.

  Examples: "the cerebellar signal is elevated in the patient group", "youths with higher
  symptom scores have a stronger signal in that pathway", "the patient group scores higher
  on both measures", "signal strength is lower on the left side than the right".

L3 — INTEGRATED INTERPRETATION OF THE DATA PATTERN
  Content that names *what kind* of pattern is present — characterising the shape, transition,
  or structure of the data, not just reporting a direction or value. Requires synthesising
  across the full figure (image + chart) into a single structural claim, without drawing on
  knowledge of what brain regions normally do.

  Key distinction from L2: L2 says *what happens*; L3 says *what kind of thing is happening*.
    L2: "signal increases as symptoms worsen"             → reports a trend
    L3: "signal increases only above a severity threshold → names the structure
         — the effect is conditional, not uniform"           of that trend

  Classify as L3 when the claim does any of these:
    - NAMES THE SHAPE of a relationship: the effect is dose-dependent, threshold-gated,
      selective to a subgroup, uniform across all groups — characterising the logic of
      how the pattern is distributed, not just that it exists
    - IDENTIFIES A TRAJECTORY TYPE: a value rises then reverses, peaks then drops, or
      accelerates — naming the shape of change over time, not just its direction
    - CHARACTERISES A STRUCTURAL CONTRAST: two measures or groups move in ways that are
      not merely different in degree but opposite in structure — one rises as the other
      falls, one group shifts while another does not change at all
    - IDENTIFIES A CONDITIONAL OR SELECTIVE STRUCTURE: the effect only appears in one
      subgroup, only above a severity threshold, or only under a specific condition —
      the conditionality itself is the claim, not merely the trend within that condition.
      Distinguish from L2: "signal is higher in patients" (L2, reports a difference);
      "signal is elevated only in patients with high severity, not in mild cases —
      the effect is gated, not graded" (L3, names the conditional structure).
    - SUMMARY CHARACTERISATION: a claim that steps back from individual data points to
      render a judgment about what the overall pattern amounts to. The move is: instead
      of pointing at what the data shows, the claim names what the data adds up to.
      Distinguish from L2: a claim that reads off a single visible value or direction
      is L2; a claim that collapses multiple observations into a characterisation of
      the whole is L3.

  DOES NOT COVER:
    - Simple trend reports that name a direction but not a structure (→ L2): "signal is
      decreasing", "the patient group shows stronger activation"
    - Claims that interpret the pattern in terms of neural mechanism or function (→ L4)

  Examples: "the two measures diverge in opposite directions rather than both declining —
  one rises as the other falls — so this is not a general suppression but a split",
  "deviation only appears at higher severity, making the pattern dose-dependent rather
  than uniform", "signal peaks in the acute phase then sharply reverses during recovery —
  a trajectory that is not a simple decline", "the effect is present in the patient group
  but entirely absent in controls — the pattern is selective, not general".

L4 — DOMAIN-SPECIFIC AND MECHANISTIC MEANING
  Content that can only be generated by bringing in knowledge from outside the figure:
  what a brain region or pathway normally contributes, how the neural system works,
  clinical significance, or the paper's theoretical context.
  Covers: mechanistic inference about what a pattern implies for neural function, functional
  interpretation requiring knowledge of a region's normal role, clinical relevance such as
  prognosis or treatment implications, explanations that require knowing how the system
  normally works.
  Key distinction from L3: L3 names the structure of what the data shows; L4 explains what
  that structure means for the brain or patient — a step that requires knowledge the figure
  cannot provide.
  Test: the relevant question is not whether a claim sounds factual or observational,
  but whether it could be produced by someone with access only to the figure and no
  prior knowledge. A claim that draws on knowledge of how the world works — who holds
  power, what conditions produce what outcomes, what a system is normally capable of —
  requires outside knowledge and is L4, regardless of how data-like it sounds.
  Examples: "this implies tau in the blood is tracking damage in selective communication
  routes rather than a whole-brain change", "the pattern suggests the cerebellum has lost
  both its coordination capacity and its ability to relay signals outward — two distinct
  disruptions, not one", "this matters because it suggests the thalamus, normally a gating
  hub, has lost its ability to filter incoming pain signals after injury".

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ANNOTATION INSTRUCTIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

You will be given a DESCRIPTION from a neuroscience figure. Annotate it as follows:

1. For each sentence assign: <L1>, <L2>, <L3>, or <L4>.
"""

USER_TEMPLATE = "DESCRIPTION:\n{description}"

# ── Core annotation ───────────────────────────────────────────────────────────

def annotate_description(
    client: OpenAI,
    image_id: str,
    description: str,
    model: str,
    max_retries: int = 3,
    backoff: float = 5.0,
) -> dict:
    user_msg = USER_TEMPLATE.format(description=description.strip())

    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": user_msg},
                ],
                temperature=0.0,   # annotation should be deterministic
                max_completion_tokens=1024,
            )
            
            annotation = response.choices[0].message.content.strip()
            return {"image_id": image_id, "GPT_ann": annotation, "error": None}
        except Exception as exc:
            if attempt == max_retries:
                return {"image_id": image_id, "GPT_ann": None, "error": str(exc)}
            wait = backoff * attempt
            print(f"\n[{image_id}] attempt {attempt} failed ({exc}). Retrying in {wait}s …")
            time.sleep(wait)

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    INPUT_CSV = "annotations_extracted.csv"
    OUTPUT_CSV = "annotations_extracted.csv"
    MODEL = "gpt-5.2"

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY is not set.\n"
            "Export it before running:  export OPENAI_API_KEY=sk-..."
        )

    client = OpenAI(api_key=api_key)

    df = pd.read_csv(INPUT_CSV)
    required = {"image_id", "sentence"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing columns: {missing}")
      
    # Drop rows where sentence is empty / errored
    df = df[df["sentence"].notna() & (df["sentence"].str.strip() != "")]
    rows = df[["image_id", "sentence"]].to_dict("records")
    # Load already processed image_ids from output file if it exists
    processed_ids = set()
    if os.path.exists(OUTPUT_CSV):
        existing_df = pd.read_csv(OUTPUT_CSV)
        if "GPT_ann" in existing_df.columns:
            processed_ids = set(existing_df[existing_df["GPT_ann"].notna()]["image_id"].unique())
            print(f"Found {len(processed_ids)} already processed image_ids")
    
    # Filter out rows that have already been processed
    rows = [row for row in rows if row["image_id"] not in processed_ids]
    if not rows:
        print("All rows have been processed. Nothing to do.")
        return

    print(f"Loaded {len(rows)} rows from '{INPUT_CSV}'.")
    print(f"Model : {MODEL}\n")

    results = []
    for row in tqdm(rows, desc="Annotating"):
        result = annotate_description(
            client,
            row["image_id"],
            row["sentence"],
            MODEL,
        )
        results.append(result)

    result_df = pd.DataFrame(results)

    # Merge back with original dataframe
    df = df.merge(result_df[["image_id", "GPT_ann", "error"]], on="image_id", how="left")

    errors = result_df[result_df["error"].notna()]
    if not errors.empty:
        print(f"\n⚠  {len(errors)} row(s) failed:")
        for _, r in errors.iterrows():
            print(f"  {r['image_id']}: {r['error']}")

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n✓ Saved {len(df)} rows → '{OUTPUT_CSV}'")

    success = result_df[result_df["error"].isna()]
    if not success.empty:
        sample = success.iloc[0]
        print(f"\n── Sample ({sample['image_id']}) ──")
        print(sample["GPT_ann"])


if __name__ == "__main__":
    main()