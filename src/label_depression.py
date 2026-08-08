"""
label_depression.py - Second-pass labelling for depression posts.

Runs only on posts where label_depression = TRUE.
Extracts:
  - depression_outcome: poster's own experience with lamotrigine for depression
      'positive'      - they report improvement in depression/mood
      'negative'      - they report no improvement or worsening
      'mixed'         - partial or unclear improvement
      'not_mentioned' - post is about depression but doesn't discuss their outcome
  - comorbid_conditions: list of any other psychiatric/medical conditions the poster
      mentions having (free extraction, no assumed list)

Run: venv/Scripts/python src/label_depression.py
Run sample (no DB writes): venv/Scripts/python src/label_depression.py --sample
"""

import os
import json
import time
import psycopg2
import psycopg2.extras
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = """You are analysing Reddit posts from people taking lamotrigine/lamictal for depression.

Extract two things:

1. depression_outcome — the poster's OWN personal experience of lamotrigine's effect on their depression. This must be specifically about lamotrigine/lamictal, not other medications.
   - "positive": the poster explicitly states lamotrigine improved their depression, mood, or depressive symptoms (e.g. "lamictal helped my depression", "I feel less depressed since starting it", "it lifted my mood")
   - "negative": the poster explicitly states lamotrigine did not help their depression or made it worse (e.g. "lamictal didn't touch my depression", "my depression got worse on it", "it's not working for my depression")
   - "mixed": the poster reports both positive and negative effects on depression, or partial improvement
   - "not_mentioned": use this if the poster has not clearly stated whether lamotrigine helped or worsened their depression — including if they say they haven't noticed any effect yet, are asking others for experiences, are only discussing side effects, or the post is too ambiguous to classify. When in doubt, use not_mentioned.

   IMPORTANT: Do NOT use "negative" just because the poster says they haven't noticed any effect yet or feel nothing — that is "not_mentioned". Only use "negative" if they explicitly say it is not helping their depression.
   IMPORTANT: If the poster is on multiple medications (e.g. Lexapro + Lamictal), only classify based on what they explicitly attribute to lamotrigine/lamictal specifically.

2. comorbid_conditions — a list of any OTHER psychiatric or medical conditions the poster mentions having (besides depression which is already captured). Extract only conditions explicitly stated as something the poster has. Use short standard names (e.g. "ADHD", "PTSD", "OCD", "anxiety disorder", "BPD", "bipolar", "fibromyalgia"). Return an empty list [] if none are mentioned.

Respond ONLY with a JSON object, no explanation:
{"depression_outcome": "positive"/"negative"/"mixed"/"not_mentioned", "comorbid_conditions": ["condition1", "condition2"]}"""


def get_pg_conn():
    url = os.getenv("SUPABASE_DB_URL")
    if not url:
        raise EnvironmentError("SUPABASE_DB_URL not set in .env")
    return psycopg2.connect(url)


def classify_post(client: OpenAI, title: str, selftext: str, model: str) -> dict | None:
    text = f"Title: {title}\n\n{(selftext or '')[:800]}"
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": text},
                ],
                max_tokens=150,
                temperature=0,
            )
            raw = resp.choices[0].message.content.strip()
            return json.loads(raw)
        except Exception as e:
            if attempt == 2:
                print(f" ERR({e})", end="", flush=True)
                return None
            time.sleep(5 * (attempt + 1))
    return None


def main():
    import sys
    sample_mode = "--sample" in sys.argv

    model = "gpt-4o-mini"
    for arg in sys.argv:
        if arg.startswith("--model="):
            model = arg.split("=", 1)[1]

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "your_key_here":
        raise EnvironmentError("OPENAI_API_KEY not set in .env")

    print(f"Using model: {model}")
    client = OpenAI(api_key=api_key)
    pg_conn = get_pg_conn()

    print("Loading depression posts ...", end=" ", flush=True)
    with pg_conn.cursor() as cur:
        cur.execute("""
            SELECT post_id, subreddit, title, selftext
            FROM posts
            WHERE label_depression = TRUE
              AND depression_outcome IS NULL
              AND selftext IS NOT NULL
              AND selftext NOT IN ('', '[removed]', '[deleted]')
            ORDER BY RANDOM()
            LIMIT %s
        """, (20 if sample_mode else 10_000_000,))
        posts = cur.fetchall()
    print(f"{len(posts):,} posts to process\n")

    if sample_mode:
        print("=== SAMPLE MODE — results will NOT be written to DB ===\n")

    labelled = 0
    for i, (post_id, subreddit, title, selftext) in enumerate(posts, 1):
        result = classify_post(client, title or "", selftext or "", model)
        if result is None:
            continue

        outcome = result.get("depression_outcome", "not_mentioned")
        comorbid = result.get("comorbid_conditions", [])
        if not isinstance(comorbid, list):
            comorbid = []

        if sample_mode:
            print(f"[{i}] r/{subreddit} | {post_id}")
            print(f"  Title:  {title or ''}")
            print(f"  Text:\n{(selftext or '')}\n")
            print(f"  Outcome:    {outcome}")
            print(f"  Comorbid:   {comorbid}")
            print()
        else:
            with pg_conn.cursor() as cur:
                cur.execute("""
                    UPDATE posts
                    SET depression_outcome  = %s,
                        comorbid_conditions = %s
                    WHERE post_id = %s
                """, (outcome, comorbid, post_id))
            pg_conn.commit()
            labelled += 1

            if i % 50 == 0:
                print(f"  [{i}/{len(posts)}] labelled so far: {labelled:,}")

        time.sleep(0.05)

    if not sample_mode:
        print(f"\nDone. {labelled:,} depression posts labelled.")
    pg_conn.close()


if __name__ == "__main__":
    main()
