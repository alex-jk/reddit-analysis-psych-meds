"""
extract_highlights.py - Extract key sentences from positive depression posts.

Pulls posts where:
  - label_depression = TRUE
  - depression_outcome = 'positive'
  - selftext length > 75th percentile among those posts

For each post, uses GPT to extract 2-3 sentences capturing the person's
experience with lamotrigine for depression.

Output: data/positive_highlights.csv

Run: venv/Scripts/python src/extract_highlights.py
Run sample (5 posts, no CSV write): venv/Scripts/python src/extract_highlights.py --sample
"""

import os
import time
import psycopg2
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

SYSTEM_PROMPT = """You are reading a Reddit post from someone who takes lamotrigine/lamictal for depression.

Extract 2-3 sentences that best capture how lamotrigine affected their depression, any specific changes (mood, energy, motivation), and how long it took if mentioned.

Rules:
- Copy sentences EXACTLY as the person wrote them — do not paraphrase, rephrase, or clean up grammar/spelling
- Only use sentences that actually appear word-for-word in the post
- Include sentences about side effects if the poster mentions them alongside their depression experience
- Do NOT include sentences that are just questions
- Return only the extracted sentences as plain text, separated by a space. No bullet points, no intro text, no quotation marks."""


def get_pg_conn():
    url = os.getenv("SUPABASE_DB_URL")
    if not url:
        raise EnvironmentError("SUPABASE_DB_URL not set in .env")
    return psycopg2.connect(url)


def extract_highlights(client: OpenAI, title: str, selftext: str, model: str) -> str | None:
    text = f"Title: {title}\n\n{selftext}"
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": text},
                ],
                max_tokens=200,
                temperature=0,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            if attempt == 2:
                print(f"  ERR({e})")
                return None
            time.sleep(5 * (attempt + 1))
    return None


def add_bipolar_column():
    import ast
    path = "data/output/positive_highlights.csv"
    df = pd.read_csv(path)
    df["comorbid_conditions"] = df["comorbid_conditions"].apply(
        lambda x: ast.literal_eval(x) if pd.notna(x) and str(x) not in ("", "[]") else []
    )
    df["has_bipolar"] = df["comorbid_conditions"].apply(
        lambda x: any("bipolar" in c.lower() for c in x) if x else False
    )
    df.to_csv(path, index=False)
    print(f"Done. Bipolar: {df['has_bipolar'].sum()} / {len(df)} posts")


def main():
    import sys
    sample_mode = "--sample" in sys.argv

    if "--add-bipolar" in sys.argv:
        add_bipolar_column()
        return

    model = "gpt-4o-mini"
    for arg in sys.argv:
        if arg.startswith("--model="):
            model = arg.split("=", 1)[1]

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "your_key_here":
        raise EnvironmentError("OPENAI_API_KEY not set in .env")

    client = OpenAI(api_key=api_key)
    conn = get_pg_conn()

    print("Loading positive depression posts above 75th percentile length ...", end=" ", flush=True)
    with conn.cursor() as cur:
        cur.execute("""
            WITH base AS (
                SELECT post_id, subreddit, title, selftext,
                       LENGTH(selftext) AS text_length,
                       comorbid_conditions
                FROM posts
                WHERE label_depression = TRUE
                  AND depression_outcome = 'positive'
                  AND selftext IS NOT NULL
                  AND selftext NOT IN ('', '[removed]', '[deleted]')
            ),
            threshold AS (
                SELECT PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY text_length) AS p75
                FROM base
            )
            SELECT b.post_id, b.subreddit, b.title, b.selftext,
                   b.text_length, b.comorbid_conditions
            FROM base b, threshold t
            WHERE b.text_length > t.p75
            ORDER BY b.text_length DESC
            LIMIT %s
        """, (5 if sample_mode else 10_000_000,))
        rows = cur.fetchall()
    conn.close()

    df = pd.DataFrame(rows, columns=["post_id", "subreddit", "title", "selftext", "text_length", "comorbid_conditions"])
    df["has_bipolar"] = df["comorbid_conditions"].apply(
        lambda x: any("bipolar" in c.lower() for c in x) if x else False
    )
    print(f"{len(df):,} posts loaded")

    if sample_mode:
        print("=== SAMPLE MODE — results will NOT be saved ===\n")

    highlights = []
    for i, row in enumerate(df.itertuples(), 1):
        print(f"[{i}/{len(df)}] {row.post_id} ...", end=" ", flush=True)
        result = extract_highlights(client, row.title or "", row.selftext or "", model)
        highlights.append(result)
        print("done")
        if sample_mode:
            print(f"  Title: {row.title}")
            print(f"  Highlights: {result}\n")
        time.sleep(0.05)

    df["highlights"] = highlights

    if not sample_mode:
        os.makedirs("data/output", exist_ok=True)
        out_path = "data/output/positive_highlights.csv"
        df[["post_id", "subreddit", "title", "highlights", "comorbid_conditions", "has_bipolar", "text_length"]].to_csv(out_path, index=False)
        print(f"\nSaved to {out_path} ({len(df):,} rows)")
    else:
        print("Sample done — run without --sample to save CSV.")


if __name__ == "__main__":
    main()
