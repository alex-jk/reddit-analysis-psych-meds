"""
label_posts.py - Label posts using GPT-4o-mini.

For each post, classifies into 4 binary categories:
  - depression:   discusses depression or mood stabilization for depression
  - anxiety:      discusses anxiety or panic
  - ocd:          discusses OCD or intrusive thoughts
  - side_effects: discusses side effects of lamotrigine

Updates label_* columns in the posts table.
Skips posts already labelled (where label_depression IS NOT NULL).

Run: venv/Scripts/python src/label_posts.py
"""

import os
import json
import time
import psycopg2
import psycopg2.extras
from openai import OpenAI
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed

load_dotenv()

SYSTEM_PROMPT = """You are a classifier for Reddit posts about psychiatric medication (lamotrigine/lamictal).

Classify the post into these 4 binary categories (true/false each):
- depression: the post explicitly mentions depression, depressed, feeling depressed, depressive episode, depressive disorder, major depressive disorder, MDD, or clinical depression. Do NOT set to true for bipolar disorder, mania, mood stabilisation, or general mental health mentions unless depression is also explicitly stated.
- anxiety: the post discusses anxiety, panic attacks, or anxiety disorders
- ocd: the post discusses OCD, intrusive thoughts, or obsessive-compulsive behaviors
- side_effects: the post discusses side effects specifically of lamotrigine/lamictal (e.g. rash, hair loss, brain fog, weight changes, fatigue, nausea, dizziness, titration issues). Set to false if side effects of OTHER medications are mentioned but not lamotrigine/lamictal itself.

A post can be true for multiple or none of these categories.

Respond ONLY with a JSON object, no explanation:
{"depression": true/false, "anxiety": true/false, "ocd": true/false, "side_effects": true/false}"""


def get_pg_conn():
    url = os.getenv("SUPABASE_DB_URL")
    if not url:
        raise EnvironmentError("SUPABASE_DB_URL not set in .env")
    return psycopg2.connect(url)


def classify_post(client: OpenAI, title: str, selftext: str, model: str) -> dict | None:
    text = f"Title: {title}\n\n{(selftext or '')[:600]}"
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": text},
                ],
                max_tokens=60,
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
    workers = 8
    for arg in sys.argv:
        if arg.startswith("--model="):
            model = arg.split("=", 1)[1]
        elif arg.startswith("--workers="):
            workers = int(arg.split("=", 1)[1])

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key == "your_key_here":
        raise EnvironmentError("OPENAI_API_KEY not set in .env")

    print(f"Using model: {model}, workers: {workers}")
    client = OpenAI(api_key=api_key)
    pg_conn = get_pg_conn()

    # Load posts that haven't been labelled yet
    print("Loading unlabelled posts ...", end=" ", flush=True)
    with pg_conn.cursor() as cur:
        cur.execute("""
            SELECT post_id, subreddit, title, selftext
            FROM posts
            WHERE label_depression IS NULL
              AND selftext IS NOT NULL
              AND selftext NOT IN ('', '[removed]', '[deleted]')
            ORDER BY RANDOM()
            LIMIT %s
        """, (20 if sample_mode else 10_000_000,))
        posts = cur.fetchall()
    print(f"{len(posts):,} posts to label\n")

    if sample_mode:
        print("=== SAMPLE MODE — results will NOT be written to DB ===\n")

    if sample_mode:
        for i, (post_id, subreddit, title, selftext) in enumerate(posts, 1):
            labels = classify_post(client, title or "", selftext or "", model)
            if labels is None:
                continue
            print(f"[{i}] r/{subreddit} | {post_id}")
            print(f"  Title:  {(title or '')}")
            print(f"  Text:\n{(selftext or '')}\n")
            print(f"  Labels: depression={labels.get('depression')}  "
                  f"anxiety={labels.get('anxiety')}  "
                  f"ocd={labels.get('ocd')}  "
                  f"side_effects={labels.get('side_effects')}")
            print()
        pg_conn.close()
        return

    # Full run: concurrent workers
    labelled = 0
    total = len(posts)

    def process(item):
        post_id, subreddit, title, selftext = item
        labels = classify_post(client, title or "", selftext or "", model)
        return post_id, labels

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process, row): row for row in posts}
        for i, future in enumerate(as_completed(futures), 1):
            post_id, labels = future.result()
            if labels is None:
                continue
            with pg_conn.cursor() as cur:
                cur.execute("""
                    UPDATE posts
                    SET label_depression   = %s,
                        label_anxiety      = %s,
                        label_ocd          = %s,
                        label_side_effects = %s
                    WHERE post_id = %s
                """, (
                    bool(labels.get("depression")),
                    bool(labels.get("anxiety")),
                    bool(labels.get("ocd")),
                    bool(labels.get("side_effects")),
                    post_id,
                ))
            pg_conn.commit()
            labelled += 1
            if labelled % 100 == 0:
                print(f"  [{labelled}/{total}] labelled so far")

    print(f"\nDone. {labelled:,} posts labelled.")
    pg_conn.close()


if __name__ == "__main__":
    main()
