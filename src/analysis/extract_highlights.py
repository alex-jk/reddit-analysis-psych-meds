"""
extract_highlights.py - Extract highlights and co-medications from positive depression posts.

Pulls posts where:
  - label_depression = TRUE
  - depression_outcome = 'positive'
  - selftext length > 75th percentile among those posts

For each post, one GPT call extracts:
  - highlights:      2-3 exact sentences about their lamotrigine experience
  - co_medications:  medications currently taken alongside lamotrigine

Output: data/output/positive_highlights.csv

Run:              venv/Scripts/python src/analysis/extract_highlights.py
Sample (no save): venv/Scripts/python src/analysis/extract_highlights.py --sample
Add co-meds only: venv/Scripts/python src/analysis/extract_highlights.py --extract-combos
Add bipolar col:  venv/Scripts/python src/analysis/extract_highlights.py --add-bipolar
"""

import ast
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import psycopg2
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

CSV_PATH = "data/output/positive_highlights.csv"

EXTRACT_PROMPT = """You are reading a Reddit post from someone who takes lamotrigine/lamictal for depression.

Extract two things and return as JSON:

1. "highlights": 2-3 sentences copied EXACTLY as the person wrote them (no paraphrasing, no grammar fixes) that best capture how lamotrigine affected their depression, any specific changes (mood, energy, motivation, side effects), and how long it took if mentioned. Only use sentences that actually appear word-for-word in the post. Skip questions. Return as a plain string.

2. "co_medications": medications the person is CURRENTLY taking ALONGSIDE lamotrigine, with a sentiment for each. Work in two separate steps:

   Step A — decide if a medication counts as "current". It COUNTS if the post indicates ongoing/present use, including long-term use ("I've been taking X for years", "I'm on X and Y", "still taking X", "currently on X"). It does NOT count — exclude it entirely, do not give it a sentiment — if the post says it was stopped, tapered off, quit, discontinued, or switched away from, or if it's only a past medication, a hypothetical ("would X help alongside lamotrigine?"), something being compared to lamotrigine, or something a doctor is only proposing/considering starting. Do NOT include lamotrigine/lamictal itself under any circumstance.

   Step B — for each medication that passed Step A, set "sentiment":
     "positive" — the post credits CURRENTLY TAKING this medication with improvement
     "negative" — the post says this medication made things worse, caused a bad reaction, or is causing problems
     "unclear"  — mentioned as currently taken, but the post doesn't say whether it's helping or hurting

   IMPORTANT: if improvement is credited to STOPPING a medication, that medication fails Step A — exclude it, do not mark it "positive".

   Use standard medication names (e.g. "sertraline", "Wellbutrin", "Adderall"). Return as a JSON array of objects, e.g. [{"name": "sertraline", "sentiment": "positive"}]. Return [] if none.

Respond ONLY with: {"highlights": "...", "co_medications": [...]}"""


def get_pg_conn():
    url = os.getenv("SUPABASE_DB_URL")
    if not url:
        raise EnvironmentError("SUPABASE_DB_URL not set in .env")
    return psycopg2.connect(url)


def get_openai_client():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "your_key_here":
        raise EnvironmentError("OPENAI_API_KEY not set in .env")
    return OpenAI(api_key=api_key)


def strip_json_fences(raw: str) -> str:
    """GPT sometimes wraps JSON output in a ```json ... ``` code fence; strip it if present."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[: -3]
        text = text.strip()
    return text


def call_api(client: OpenAI, title: str, selftext: str, model: str) -> dict | None:
    text = f"Title: {title}\n\n{selftext[:1200]}"
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": EXTRACT_PROMPT},
                    {"role": "user",   "content": text},
                ],
                max_tokens=450,
                temperature=0,
            )
            return json.loads(strip_json_fences(resp.choices[0].message.content))
        except Exception as e:
            if attempt == 2:
                print(f"  ERR({e})")
                return None
            time.sleep(5 * (attempt + 1))
    return None


def load_posts_from_db(sample_mode: bool) -> pd.DataFrame:
    """
    All unipolar positive-depression posts with usable text (no length percentile
    cutoff -- that previously dropped 75% of eligible posts, leaving too few to see
    real medication-combo frequencies).
    """
    conn = get_pg_conn()
    print("Loading posts from DB ...", end=" ", flush=True)
    with conn.cursor() as cur:
        cur.execute("""
            SELECT post_id, subreddit, title, selftext,
                   LENGTH(selftext) AS text_length,
                   comorbid_conditions
            FROM posts
            WHERE label_depression = TRUE
              AND depression_outcome = 'positive'
              AND selftext IS NOT NULL
              AND selftext NOT IN ('', '[removed]', '[deleted]')
              AND NOT EXISTS (
                  SELECT 1 FROM unnest(comorbid_conditions) c WHERE c ILIKE '%%bipolar%%'
              )
            ORDER BY text_length DESC
            LIMIT %s
        """, (5 if sample_mode else 10_000_000,))
        rows = cur.fetchall()
    conn.close()
    df = pd.DataFrame(rows, columns=["post_id", "subreddit", "title", "selftext", "text_length", "comorbid_conditions"])
    df["has_bipolar"] = df["comorbid_conditions"].apply(
        lambda x: any("bipolar" in c.lower() for c in x) if x else False
    )
    print(f"{len(df):,} posts")
    return df


def run_main(client: OpenAI, model: str, sample_mode: bool):
    df = load_posts_from_db(sample_mode)
    if sample_mode:
        print("=== SAMPLE MODE — results will NOT be saved ===\n")

    results = {row.post_id: None for row in df.itertuples()}

    def process(row):
        return row.post_id, call_api(client, row.title or "", row.selftext or "", model)

    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(process, row): row for row in df.itertuples()}
        for i, future in enumerate(as_completed(futures), 1):
            post_id, result = future.result()
            results[post_id] = result
            print(f"  [{i}/{len(df)}] {post_id} done")
            if sample_mode and result:
                print(f"    highlights:     {result.get('highlights')}")
                print(f"    co_medications: {result.get('co_medications')}\n")

    df["highlights"]     = df["post_id"].map(lambda pid: (results[pid] or {}).get("highlights"))
    df["co_medications"] = df["post_id"].map(lambda pid: (results[pid] or {}).get("co_medications", []))

    if not sample_mode:
        os.makedirs("data/output", exist_ok=True)
        df[["post_id", "subreddit", "title", "selftext", "highlights",
            "co_medications", "comorbid_conditions", "has_bipolar", "text_length"]].to_csv(CSV_PATH, index=False)
        print(f"\nSaved to {CSV_PATH} ({len(df):,} rows)")


COMBO_PROMPT = """You are reading a Reddit post from someone who takes lamotrigine/lamictal for depression. Identify any OTHER medications they are CURRENTLY taking alongside it, with a sentiment for each. Work in two separate steps.

Step A — decide if a medication counts as "current". It COUNTS if the post indicates ongoing/present use, including long-term use ("I've been taking X for years", "I'm on X and Y", "still taking X", "currently on X"). It does NOT count — exclude it entirely, do not give it a sentiment — if the post says it was stopped, tapered off, quit, discontinued, or switched away from, or if it's only a past medication, a hypothetical ("would X help alongside lamotrigine?"), something being compared to lamotrigine, or something a doctor is only proposing/considering starting. Do NOT include lamotrigine/lamictal itself under any circumstance — it is never its own co-medication.

Step B — for each medication that passed Step A, set "sentiment":
    "positive" — the post credits CURRENTLY TAKING this medication with improvement
    "negative" — the post says this medication made things worse, caused a bad reaction, or is causing problems
    "unclear"  — mentioned as currently taken, but the post doesn't say whether it's helping or hurting

IMPORTANT: if improvement is credited to STOPPING a medication, that medication fails Step A — exclude it, do not mark it "positive".

Use standard medication names (e.g. "sertraline", "Wellbutrin", "Adderall"). Return ONLY a JSON array of objects, e.g. [{"name": "sertraline", "sentiment": "positive"}]. Return [] if no co-medications."""


def extract_combos_for_df(client: OpenAI, model: str, df: pd.DataFrame, sample_mode: bool) -> dict:
    def extract_combos(row):
        text = f"Title: {row.title}\n\n{str(row.selftext)[:1200]}"
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": COMBO_PROMPT},
                        {"role": "user",   "content": text},
                    ],
                    max_tokens=200,
                    temperature=0,
                )
                return row.post_id, json.loads(strip_json_fences(resp.choices[0].message.content))
            except Exception as e:
                if attempt == 2:
                    print(f"  ERR {row.post_id}: {e}")
                    return row.post_id, []
                time.sleep(5 * (attempt + 1))
        return row.post_id, []

    combos = {}
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(extract_combos, row): row for row in df.itertuples()}
        for i, future in enumerate(as_completed(futures), 1):
            post_id, result = future.result()
            combos[post_id] = result
            print(f"  [{i}/{len(df)}] {post_id}: {result}")
            if sample_mode and i >= 5:
                print("Sample done.")
                break
    return combos


def run_extract_combos(client: OpenAI, model: str, sample_mode: bool):
    """
    Re-extracts co_medications WITH sentiment for EVERY post in the CSV (not just
    ones that already have a co-med listed) -- a post with no co-med extracted by
    an earlier/different prompt pass may still have one a fresh read would catch,
    so re-checking everyone with the current prompt is the only way to keep the
    whole dataset consistent with a single, known extraction logic.
    """
    df = pd.read_csv(CSV_PATH)

    if "selftext" not in df.columns or df["selftext"].isna().all():
        raise ValueError("CSV is missing selftext — re-run without --extract-combos to regenerate it.")

    print(f"Re-extracting co-medications (with sentiment) for all {len(df):,} posts ...\n")

    combos = extract_combos_for_df(client, model, df, sample_mode)
    if sample_mode:
        return

    df["co_medications"] = df["post_id"].map(lambda pid: combos.get(pid, []))
    df.to_csv(CSV_PATH, index=False)

    all_meds = [f"{m.get('name','?').lower()} ({m.get('sentiment','?')})" for c in combos.values() for m in (c or [])]
    print("\nMost common co-medications (with sentiment):")
    for med, count in Counter(all_meds).most_common(30):
        print(f"  {med}: {count}")
    print(f"\nSaved to {CSV_PATH}")


def add_bipolar_column():
    df = pd.read_csv(CSV_PATH)
    df["comorbid_conditions"] = df["comorbid_conditions"].apply(
        lambda x: ast.literal_eval(x) if pd.notna(x) and str(x) not in ("", "[]") else []
    )
    df["has_bipolar"] = df["comorbid_conditions"].apply(
        lambda x: any("bipolar" in c.lower() for c in x) if x else False
    )
    df.to_csv(CSV_PATH, index=False)
    print(f"Done. Bipolar: {df['has_bipolar'].sum()} / {len(df)} posts")


def main():
    import sys
    sample_mode = "--sample" in sys.argv
    model = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--model=")), "gpt-4o-mini")

    if "--add-bipolar" in sys.argv:
        add_bipolar_column()
        return

    client = get_openai_client()

    if "--extract-combos" in sys.argv:
        run_extract_combos(client, model, sample_mode)
        return

    run_main(client, model, sample_mode)


if __name__ == "__main__":
    main()
