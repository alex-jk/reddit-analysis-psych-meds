"""
collect.py - Fetch lamotrigine posts from Reddit via HuggingFace Arctic dataset.

Uses DuckDB to query the open-index/arctic Parquet files directly on HuggingFace
without downloading the full dataset (~12B rows). Covers all of Reddit history
from 2005 to early 2026.

Iterates month by month so only one month of data is in RAM at a time.
Each batch is streamed directly to Supabase (PostgreSQL) then freed from memory.

Then optionally top-ups with PRAW for posts more recent than Arctic's coverage.
PRAW data is also written directly to Supabase.

Output: Supabase tables: posts, comments
"""

import ctypes
import os
import platform
import tempfile
import time
import duckdb
import pandas as pd
import praw
import psycopg2
import psycopg2.extras
import requests
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv()

# --- Sleep prevention (Windows) ----------------------------------------------

_ES_CONTINUOUS       = 0x80000000
_ES_SYSTEM_REQUIRED  = 0x00000001
_ES_DISPLAY_REQUIRED = 0x00000002

def _prevent_sleep():
    """Tell Windows not to sleep or lock the screen while the script runs."""
    if platform.system() == "Windows":
        ctypes.windll.kernel32.SetThreadExecutionState(
            _ES_CONTINUOUS | _ES_SYSTEM_REQUIRED | _ES_DISPLAY_REQUIRED
        )

def _allow_sleep():
    """Restore default Windows sleep/lock behaviour."""
    if platform.system() == "Windows":
        ctypes.windll.kernel32.SetThreadExecutionState(_ES_CONTINUOUS)

# --- Configuration -----------------------------------------------------------

# Dedicated subreddits: query ALL posts (no keyword filter needed)
DEDICATED_SUBREDDITS = ("Lamotrigine", "lamictal")

# General subreddits: filter by keyword in title or body
GENERAL_SUBREDDITS = (
    "depressionregimens",
    "OCD",
    "Anxiety",
)

# Keywords to match in general subreddits (case-insensitive)
KEYWORDS = ("lamotrigine", "lamictal")

# Arctic dataset covers 2005-2026; lamotrigine subreddits realistically ~2015+
START_YEAR = 2015
END_YEAR = 2026  # inclusive; adjust if Arctic extends further

# TEST_MODE: scans only one specific month file and limits rows - fast feedback
# Set to False for full run
TEST_MODE = False
TEST_YEAR = 2025
TEST_MONTH = "06"   # just June 2025
TEST_LIMIT = 50     # max rows per query in test mode

# Set True to also fetch recent posts via PRAW (covers post-Arctic period)
PRAW_TOPUP = True
MAX_COMMENTS_PER_POST = 100

# HuggingFace path template - DuckDB resolves these remotely, no download needed
HF_SUBMISSIONS = "hf://datasets/open-index/arctic/data/submissions/{year}/{month}/*.parquet"
# Single-month path for TEST_MODE
HF_SUBMISSIONS_TEST = f"hf://datasets/open-index/arctic/data/submissions/{TEST_YEAR}/{TEST_MONTH}/*.parquet"

# Arctic Shift API - used to fill the gap months missing from the HF dataset
ARCTIC_SHIFT_API = "https://arctic-shift.photon-reddit.com/api/posts/search"

# Months not present in the open-index/arctic HuggingFace dataset:
# 2021/05-12, all of 2022, 2023/01-11
ARCTIC_SHIFT_GAP_MONTHS = [
    (year, month)
    for year in range(2021, 2024)
    for month in range(1, 13)
    if (year == 2021 and month >= 5) or year == 2022 or (year == 2023 and month <= 11)
]

# -----------------------------------------------------------------------------


def get_pg_conn():
    """Connect to Supabase PostgreSQL."""
    url = os.getenv("SUPABASE_DB_URL")
    if not url or "[YOUR-PASSWORD]" in url:
        raise EnvironmentError(
            "SUPABASE_DB_URL not set in .env. "
            "Replace [YOUR-PASSWORD] with your actual Supabase password."
        )
    return psycopg2.connect(url)


def ensure_tables(pg_conn) -> None:
    """Create posts, comments, and scan_log tables in Supabase if they don't exist."""
    with pg_conn.cursor() as cur:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS posts (
                post_id      TEXT PRIMARY KEY,
                subreddit    TEXT,
                title        TEXT,
                selftext     TEXT,
                score        INTEGER,
                num_comments INTEGER,
                created_utc  BIGINT,
                created_date TEXT,
                url          TEXT,
                author       TEXT,
                flair        TEXT,
                over_18      BOOLEAN
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS comments (
                comment_id  TEXT PRIMARY KEY,
                post_id     TEXT,
                subreddit   TEXT,
                body        TEXT,
                score       INTEGER,
                created_utc BIGINT,
                author      TEXT
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS scan_log (
                month           TEXT PRIMARY KEY,
                scanned_at      TIMESTAMPTZ DEFAULT NOW(),
                posts_inserted  INTEGER
            )
        """)
    pg_conn.commit()
    print("Supabase tables ready.")


def is_month_done(pg_conn, label: str) -> bool:
    """Return True if this month was already successfully scanned."""
    with pg_conn.cursor() as cur:
        cur.execute("SELECT 1 FROM scan_log WHERE month = %s", (label,))
        return cur.fetchone() is not None


def log_month_done(pg_conn, label: str, n_posts: int) -> None:
    """Record a successfully scanned month in scan_log."""
    with pg_conn.cursor() as cur:
        cur.execute(
            "INSERT INTO scan_log (month, posts_inserted) VALUES (%s, %s) ON CONFLICT (month) DO NOTHING",
            (label, n_posts),
        )
    pg_conn.commit()


def upsert_posts(pg_conn, df: pd.DataFrame) -> int:
    """
    Upsert a DataFrame of posts to Supabase.
    Skips duplicates (ON CONFLICT DO NOTHING).
    Returns number of rows in the batch.
    """
    if df.empty:
        return 0
    rows = [
        (
            str(row.post_id),
            str(row.subreddit) if pd.notna(row.subreddit) else None,
            str(row.title) if pd.notna(row.title) else None,
            str(row.selftext) if pd.notna(row.selftext) else None,
            int(row.score) if pd.notna(row.score) else None,
            int(row.num_comments) if pd.notna(row.num_comments) else None,
            int(row.created_utc) if pd.notna(row.created_utc) else None,
            str(row.created_date) if pd.notna(row.created_date) else None,
            str(row.url) if pd.notna(row.url) else None,
            str(row.author) if pd.notna(row.author) else None,
            str(row.flair) if pd.notna(row.flair) else None,
            bool(row.over_18) if pd.notna(row.over_18) else None,
        )
        for row in df.itertuples(index=False)
    ]
    with pg_conn.cursor() as cur:
        psycopg2.extras.execute_values(
            cur,
            """
            INSERT INTO posts (post_id, subreddit, title, selftext, score,
                               num_comments, created_utc, created_date, url,
                               author, flair, over_18)
            VALUES %s
            ON CONFLICT (post_id) DO NOTHING
            """,
            rows,
            page_size=500,
        )
    pg_conn.commit()
    return len(rows)


def upsert_comments(pg_conn, rows: list) -> int:
    """
    Upsert a list of comment dicts to Supabase.
    Skips duplicates (ON CONFLICT DO NOTHING).
    Returns number of rows in the batch.
    """
    if not rows:
        return 0
    data = [
        (
            str(r["comment_id"]),
            str(r["post_id"]),
            str(r["subreddit"]) if r.get("subreddit") else None,
            str(r["body"]) if r.get("body") else None,
            int(r["score"]) if r.get("score") is not None else None,
            int(r["created_utc"]) if r.get("created_utc") is not None else None,
            str(r["author"]) if r.get("author") else None,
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


def query_with_retry(conn: duckdb.DuckDBPyConnection, sql: str, label: str = "query", max_attempts: int = 3) -> pd.DataFrame:
    """Execute a DuckDB SQL query, retrying on any HTTP error with exponential backoff.
    Fails fast (3 attempts: 30s, 60s) so rate-limited months are skipped quickly
    and can be retried on the next run."""
    wait = 30
    for attempt in range(1, max_attempts + 1):
        try:
            return conn.execute(sql).fetchdf()
        except Exception as e:
            err = str(e)
            is_http_error = any(code in err for code in ("429", "403", "401", "500", "503", "HTTP 0"))
            if is_http_error and attempt < max_attempts:
                print(f"\n    HTTP error ({label}, attempt {attempt}/{max_attempts}). Waiting {wait}s...", flush=True)
                time.sleep(wait)
                wait *= 2
            else:
                raise


def build_keyword_filter(col: str) -> str:
    """Build a SQL OR condition for keyword matching across title/selftext."""
    clauses = [f"lower({col}) LIKE '%{kw.lower()}%'" for kw in KEYWORDS]
    return "(" + " OR ".join(clauses) + ")"


def fetch_and_stream_posts(conn: duckdb.DuckDBPyConnection, pg_conn) -> set:
    """
    Query Arctic Parquet files on HuggingFace month by month.
    Each monthly batch is immediately upserted to Supabase then freed from memory.
    At most one month of data is held in RAM at any time.

    Returns the set of all post_ids collected (for PRAW deduplication).
    """
    total = 0
    post_ids = set()
    limit_clause = f"LIMIT {TEST_LIMIT}" if TEST_MODE else ""

    if TEST_MODE:
        scan_paths = [(f"{TEST_YEAR}/{TEST_MONTH}", HF_SUBMISSIONS_TEST)]
        print(f"  [TEST MODE] Scanning: submissions/{TEST_YEAR}/{TEST_MONTH}/*.parquet")
    else:
        scan_paths = [
            (f"{year}/{month:02d}",
             HF_SUBMISSIONS.format(year=year, month=f"{month:02d}"))
            for year in range(START_YEAR, END_YEAR + 1)
            for month in range(1, 13)
        ]

    kw_title = build_keyword_filter("title")
    kw_body  = build_keyword_filter("selftext")

    for label, path in scan_paths:
        if not TEST_MODE and is_month_done(pg_conn, label):
            print(f"  Skipping submissions/{label} (already done)")
            continue

        print(f"  Scanning submissions/{label} ...", end=" ", flush=True)

        dedicated_sql = f"""
            SELECT
                id         AS post_id,
                subreddit,
                title,
                selftext,
                score,
                num_comments,
                created_utc,
                strftime(to_timestamp(created_utc), '%Y-%m-%d') AS created_date,
                url,
                author,
                link_flair_text AS flair,
                over_18
            FROM read_parquet('{path}')
            WHERE subreddit IN {DEDICATED_SUBREDDITS}
            {limit_clause}
        """

        general_sql = f"""
            SELECT
                id         AS post_id,
                subreddit,
                title,
                selftext,
                score,
                num_comments,
                created_utc,
                strftime(to_timestamp(created_utc), '%Y-%m-%d') AS created_date,
                url,
                author,
                link_flair_text AS flair,
                over_18
            FROM read_parquet('{path}')
            WHERE subreddit IN {GENERAL_SUBREDDITS}
              AND ({kw_title} OR {kw_body})
            {limit_clause}
        """

        try:
            df_dedicated = query_with_retry(conn, dedicated_sql, "dedicated")
            df_general   = query_with_retry(conn, general_sql, "general")
            batch = pd.concat([df_dedicated, df_general], ignore_index=True).drop_duplicates("post_id")
            del df_dedicated, df_general  # free immediately

            # Stream to Supabase, then free memory
            upsert_posts(pg_conn, batch)
            post_ids.update(batch["post_id"].tolist())
            counts_by_sub = batch.groupby("subreddit").size().to_dict()
            counts_str = "  ".join(f"{sub}:{n}" for sub, n in sorted(counts_by_sub.items()))
            print(f"{len(batch)} posts -> Supabase  [{counts_str}]")
            total += len(batch)
            log_month_done(pg_conn, label, len(batch))
            del batch  # free memory before next month's scan

        except Exception as e:
            err = str(e)
            if "404" in err:
                # Month doesn't exist in this dataset - log as done so future runs skip it
                print(f"ERROR: not in dataset (404)")
                log_month_done(pg_conn, label, 0)
            else:
                print(f"ERROR: {e}")
                time.sleep(30)  # pause after real errors to avoid rate limiting
            continue

        if not TEST_MODE:
            time.sleep(30)  # pause between months to avoid HuggingFace rate limiting

    print(f"\nTotal posts streamed to Supabase from Arctic: {total}")
    return post_ids


# ── Arctic Shift gap fill ─────────────────────────────────────────────────────

def _arctic_shift_fetch_sub_month(sub: str, is_dedicated: bool, year: int, month: int) -> dict:
    """
    Fetch all posts for one subreddit in one calendar month from the Arctic Shift API.
    Returns a dict keyed by post_id to avoid duplicates across keyword passes.
    Paginates using sort=asc + advancing 'after' to the last result's timestamp.
    """
    if month == 12:
        end = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
    else:
        end = datetime(year, month + 1, 1, tzinfo=timezone.utc)

    # Dedicated subs: fetch everything. General subs: one pass per keyword.
    keyword_passes = [None] if is_dedicated else list(KEYWORDS)
    posts = {}

    for kw in keyword_passes:
        after_dt = datetime(year, month, 1, tzinfo=timezone.utc)

        while True:
            params = {
                "subreddit": sub,
                "after": after_dt.strftime("%Y-%m-%dT%H:%M:%S"),
                "before": end.strftime("%Y-%m-%dT%H:%M:%S"),
                "limit": 100,
                "sort": "asc",
            }
            if kw:
                params["query"] = kw

            batch = None
            for attempt in range(3):
                try:
                    resp = requests.get(ARCTIC_SHIFT_API, params=params, timeout=60)
                    if resp.status_code == 422 and "query" in params:
                        # Full-text search times out on large subreddits; fall back to title only
                        params = {**params, "title": params.pop("query")}
                        resp = requests.get(ARCTIC_SHIFT_API, params=params, timeout=60)
                    if resp.status_code == 429:
                        wait = 60 * (attempt + 1)  # 60s, 120s
                        time.sleep(wait)
                        continue
                    resp.raise_for_status()
                    batch = resp.json().get("data", [])
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(15 * (attempt + 1))

            if not batch:
                break

            for post in batch:
                pid = post.get("id")
                if pid and pid not in posts:
                    utc = int(post.get("created_utc") or 0)
                    posts[pid] = {
                        "post_id": pid,
                        "subreddit": post.get("subreddit", sub),
                        "title": post.get("title"),
                        "selftext": post.get("selftext"),
                        "score": post.get("score"),
                        "num_comments": post.get("num_comments"),
                        "created_utc": utc,
                        "created_date": datetime.fromtimestamp(utc, tz=timezone.utc).strftime("%Y-%m-%d"),
                        "url": post.get("url"),
                        "author": post.get("author"),
                        "flair": post.get("link_flair_text"),
                        "over_18": post.get("over_18", False),
                    }

            if len(batch) < 100:
                break  # last page

            last_utc = int(batch[-1].get("created_utc") or 0)
            after_dt = datetime.fromtimestamp(last_utc + 1, tz=timezone.utc)
            time.sleep(1)

    return posts


def arctic_shift_gap_fill(pg_conn) -> None:
    """
    Fill the 31 months missing from the HuggingFace Arctic dataset (2021/05-2023/11)
    by querying the Arctic Shift REST API directly.
    Uses scan_log with 'as/YYYY/MM' labels so it can resume on re-run.
    """
    print(f"  Gap months to fill: {len(ARCTIC_SHIFT_GAP_MONTHS)}")
    total = 0

    for year, month in ARCTIC_SHIFT_GAP_MONTHS:
        label = f"as/{year}/{month:02d}"
        if is_month_done(pg_conn, label):
            print(f"  Skipping {year}/{month:02d} (already done)")
            continue

        print(f"  Fetching {year}/{month:02d} ...", end=" ", flush=True)
        all_posts = {}

        for sub in list(DEDICATED_SUBREDDITS) + list(GENERAL_SUBREDDITS):
            try:
                fetched = _arctic_shift_fetch_sub_month(sub, sub in DEDICATED_SUBREDDITS, year, month)
                all_posts.update(fetched)
            except Exception as e:
                print(f"\n    Error ({sub}): {e}", end="")
            time.sleep(4)  # rate limit buffer between subreddits

        n = 0
        if all_posts:
            df = pd.DataFrame(all_posts.values())
            upsert_posts(pg_conn, df)
            n = len(df)
            counts_by_sub = df.groupby("subreddit").size().to_dict()
            counts_str = "  ".join(f"{s}:{c}" for s, c in sorted(counts_by_sub.items()))
            print(f"{n} posts -> Supabase  [{counts_str}]")
            total += n
            del df
        else:
            print("0 posts")

        log_month_done(pg_conn, label, n)
        time.sleep(2)  # polite pause between months

    print(f"\nTotal gap posts from Arctic Shift: {total}")


# ── PRAW top-up ──────────────────────────────────────────────────────────────

def get_reddit_client():
    client_id     = os.getenv("REDDIT_CLIENT_ID")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET")
    user_agent    = os.getenv("REDDIT_USER_AGENT")
    if not all([client_id, client_secret, user_agent]):
        raise EnvironmentError("Missing Reddit credentials in .env")
    return praw.Reddit(client_id=client_id, client_secret=client_secret, user_agent=user_agent)


def praw_topup(pg_conn, existing_ids: set) -> None:
    """Fetch recent posts via PRAW not yet in Arctic; stream directly to Supabase."""
    print("\nPRAW top-up for recent posts ...")

    # Load all post_ids already in Supabase (covers months skipped this run)
    with pg_conn.cursor() as cur:
        cur.execute("SELECT post_id FROM posts")
        existing_ids = {row[0] for row in cur.fetchall()}
    print(f"  {len(existing_ids)} existing posts loaded from Supabase for deduplication")

    try:
        reddit = get_reddit_client()
    except EnvironmentError as e:
        print(f"  Skipping: {e}")
        return

    all_subs = list(DEDICATED_SUBREDDITS) + list(GENERAL_SUBREDDITS)
    total_posts = 0
    total_comments = 0

    for sub_name in all_subs:
        sub = reddit.subreddit(sub_name)
        is_dedicated = sub_name in DEDICATED_SUBREDDITS
        posts_batch = []
        try:
            listing = sub.new(limit=None) if is_dedicated else sub.search(
                "lamotrigine OR lamictal", sort="new", time_filter="all", limit=None
            )
            for post in listing:
                if post.id in existing_ids:
                    continue
                posts_batch.append({
                    "post_id": post.id,
                    "subreddit": sub_name,
                    "title": post.title,
                    "selftext": post.selftext,
                    "score": post.score,
                    "num_comments": post.num_comments,
                    "created_utc": post.created_utc,
                    "created_date": datetime.fromtimestamp(post.created_utc, tz=timezone.utc).strftime("%Y-%m-%d"),
                    "url": post.url,
                    "author": str(post.author),
                    "flair": post.link_flair_text,
                    "over_18": post.over_18,
                })
        except Exception as e:
            print(f"  r/{sub_name} error: {e}")
        time.sleep(1)

        if posts_batch:
            df = pd.DataFrame(posts_batch)
            upsert_posts(pg_conn, df)
            existing_ids.update(p["post_id"] for p in posts_batch)
            total_posts += len(posts_batch)
            print(f"  r/{sub_name}: {len(posts_batch)} new posts -> Supabase")
            del df

            # Fetch and stream comments for new posts in this subreddit
            for i, p in enumerate(posts_batch, 1):
                comments_batch = []
                try:
                    submission = reddit.submission(id=p["post_id"])
                    submission.comments.replace_more(limit=0)
                    for c in list(submission.comments)[:MAX_COMMENTS_PER_POST]:
                        comments_batch.append({
                            "comment_id": c.id,
                            "post_id": p["post_id"],
                            "subreddit": p["subreddit"],
                            "body": c.body,
                            "score": c.score,
                            "created_utc": c.created_utc,
                            "author": str(c.author),
                        })
                except Exception:
                    pass
                if comments_batch:
                    upsert_comments(pg_conn, comments_batch)
                    total_comments += len(comments_batch)
                if i % 50 == 0:
                    print(f"  Comments: {i}/{len(posts_batch)} posts processed for r/{sub_name}")
                time.sleep(0.5)
        else:
            print(f"  r/{sub_name}: 0 new posts")

    print(f"  PRAW total: {total_posts} posts, {total_comments} comments -> Supabase")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    _prevent_sleep()
    try:
        _main()
    finally:
        _allow_sleep()


def _main():
    # In-memory DuckDB - only used for querying HuggingFace Parquet remotely
    # Supabase handles all persistence; no data accumulates in local memory
    conn = duckdb.connect()

    # Prevent OOM on large monthly parquet files.
    # memory_limit tells DuckDB when to start spilling; temp_directory says where.
    # Without memory_limit, DuckDB defaults to 80% of RAM and crashes at the OS level
    # before its own spill logic ever fires.
    tmp_dir = os.path.join(tempfile.gettempdir(), "duckdb_temp").replace("\\", "/")
    os.makedirs(tmp_dir, exist_ok=True)
    conn.execute(f"SET temp_directory='{tmp_dir}'")
    conn.execute("SET memory_limit='1500MB'")
    conn.execute("SET threads=2")

    hf_token = os.getenv("HF_TOKEN")
    if not hf_token or hf_token == "your_hf_token_here":
        raise EnvironmentError(
            "HF_TOKEN not set in .env. "
            "Get a free read token at huggingface.co/settings/tokens and add it to .env"
        )
    conn.execute("INSTALL httpfs; LOAD httpfs;")
    conn.execute(f"""
        CREATE OR REPLACE SECRET hf_secret (
            TYPE HUGGINGFACE,
            TOKEN '{hf_token}'
        )
    """)

    # Connect to Supabase and create tables if needed
    print("Connecting to Supabase ...")
    pg_conn = get_pg_conn()
    ensure_tables(pg_conn)

    # Phase 1: Arctic historical data -> stream to Supabase
    print("=" * 60)
    print(f"PHASE 1: Arctic Parquet (HuggingFace) [{START_YEAR}-{END_YEAR}]")
    print("=" * 60)
    post_ids = fetch_and_stream_posts(conn, pg_conn)

    # Phase 1.5: Arctic Shift API gap fill (2021/05-2023/11)
    print("\n" + "=" * 60)
    print("PHASE 1.5: Arctic Shift API gap fill (2021/05-2023/11)")
    print("=" * 60)
    arctic_shift_gap_fill(pg_conn)

    # Phase 2: PRAW top-up -> stream to Supabase
    if PRAW_TOPUP:
        print("\n" + "=" * 60)
        print("PHASE 2: PRAW top-up (recent posts)")
        print("=" * 60)
        praw_topup(pg_conn, post_ids)

    print("\n" + "=" * 60)
    print("Done. All data streamed to Supabase.")

    conn.close()
    pg_conn.close()


if __name__ == "__main__":
    main()
