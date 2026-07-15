"""
fetch_comments.py - Fetch comments for all collected posts via Arctic Shift API.

Fetches comments per post using link_id (t3_POST_ID) — no keyword filter needed.
This works for all subreddits (dedicated and general) and returns all comments
on each post, not just those mentioning keywords.

Uses scan_log with 'cc/post/POST_ID' labels so it can resume on re-run.

Run: venv/Scripts/python src/fetch_comments.py
"""

import os
import time
import requests
import psycopg2
import psycopg2.extras
from dotenv import load_dotenv

load_dotenv()

ARCTIC_SHIFT_COMMENTS_API = "https://arctic-shift.photon-reddit.com/api/comments/search"
SLEEP_BETWEEN = 0.25  # seconds between requests


# ── DB helpers ────────────────────────────────────────────────────────────────

def get_pg_conn():
    url = os.getenv("SUPABASE_DB_URL")
    if not url or "[YOUR-PASSWORD]" in url:
        raise EnvironmentError("SUPABASE_DB_URL not set in .env")
    return psycopg2.connect(url)


def is_done(pg_conn, label: str) -> bool:
    with pg_conn.cursor() as cur:
        cur.execute("SELECT 1 FROM scan_log WHERE month = %s", (label,))
        return cur.fetchone() is not None


def log_done(pg_conn, label: str, n: int) -> None:
    with pg_conn.cursor() as cur:
        cur.execute(
            "INSERT INTO scan_log (month, posts_inserted) VALUES (%s, %s) "
            "ON CONFLICT (month) DO NOTHING",
            (label, n),
        )
    pg_conn.commit()


def upsert_comments(pg_conn, rows: list) -> int:
    if not rows:
        return 0
    data = [
        (
            str(r["comment_id"]),
            str(r["post_id"]),
            str(r["subreddit"])   if r.get("subreddit")   else None,
            str(r["body"])        if r.get("body")         else None,
            int(r["score"])       if r.get("score") is not None else None,
            int(r["created_utc"]) if r.get("created_utc") is not None else None,
            str(r["author"])      if r.get("author")       else None,
        )
        for r in rows
    ]
    with pg_conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            """
            INSERT INTO comments (comment_id, post_id, subreddit, body, score,
                                  created_utc, author)
            VALUES %s
            ON CONFLICT (comment_id) DO NOTHING
            """,
            data,
            page_size=500,
        )
    pg_conn.commit()
    return len(data)


# ── Arctic Shift fetch ────────────────────────────────────────────────────────

def _as_request(params: dict) -> list:
    """Single Arctic Shift API request with retry on 429."""
    for attempt in range(3):
        try:
            resp = requests.get(ARCTIC_SHIFT_COMMENTS_API, params=params, timeout=60)
            if resp.status_code == 429:
                wait = 60 * (attempt + 1)  # 60s, 120s, 180s
                print(f" [rate limit, waiting {wait}s]", end="", flush=True)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json().get("data", [])
        except Exception:
            if attempt == 2:
                raise
            time.sleep(15 * (attempt + 1))
    return []


def fetch_comments_for_post(post_id: str) -> list:
    """Fetch all comments for a single post using link_id."""
    link_id = f"t3_{post_id}"
    all_comments = []
    after_utc = None

    while True:
        params = {"link_id": link_id, "limit": 100, "sort": "asc"}
        if after_utc is not None:
            params["after"] = after_utc

        batch = _as_request(params)
        if not batch:
            break

        for c in batch:
            cid = c.get("id")
            if not cid:
                continue
            all_comments.append({
                "comment_id":  cid,
                "post_id":     post_id,
                "subreddit":   c.get("subreddit"),
                "body":        c.get("body"),
                "score":       c.get("score"),
                "created_utc": int(c.get("created_utc") or 0),
                "author":      c.get("author"),
            })

        if len(batch) < 100:
            break

        last_utc = int(batch[-1].get("created_utc") or 0)
        after_utc = last_utc + 1
        time.sleep(SLEEP_BETWEEN)

    return all_comments


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    pg_conn = get_pg_conn()

    print("Loading post_ids from Supabase ...", end=" ", flush=True)
    with pg_conn.cursor() as cur:
        cur.execute("SELECT post_id FROM posts ORDER BY created_date")
        all_post_ids = [row[0] for row in cur.fetchall()]
    print(f"{len(all_post_ids):,} posts loaded")

    # Load all already-processed post IDs in one query instead of one-by-one
    print("Checking scan_log ...", end=" ", flush=True)
    with pg_conn.cursor() as cur:
        cur.execute("SELECT month FROM scan_log WHERE month LIKE 'cc/post/%'")
        done_labels = {row[0] for row in cur.fetchall()}
    done_post_ids = {label.replace("cc/post/", "") for label in done_labels}
    pending = [pid for pid in all_post_ids if pid not in done_post_ids]
    already_done = len(all_post_ids) - len(pending)
    print(f"{already_done:,} already done, {len(pending):,} remaining\n")

    total = 0
    for i, post_id in enumerate(pending, 1):
        label = f"cc/post/{post_id}"

        try:
            comments = fetch_comments_for_post(post_id)
        except Exception as e:
            print(f"  [{i}/{len(pending)}] {post_id}: ERR({e})")
            time.sleep(4)
            continue

        n = upsert_comments(pg_conn, comments)
        total += n
        log_done(pg_conn, label, n)

        # Print every 50 posts, or whenever there are comments
        if n > 0 or i % 50 == 0:
            print(f"  [{i}/{len(pending)}] {post_id}: {n} comments  (running total: {total:,})")

        time.sleep(SLEEP_BETWEEN)

    print(f"\nDone. Total comments added: {total:,}")
    pg_conn.close()


if __name__ == "__main__":
    main()
