"""
explore.py - Quick exploratory look at the collected Reddit data in Supabase.
"""

import os
import pandas as pd
import psycopg2
from dotenv import load_dotenv

load_dotenv()

pg = psycopg2.connect(os.getenv("SUPABASE_DB_URL"))

# ── Counts ────────────────────────────────────────────────────────────────────

print("=== ROW COUNTS ===")
for table in ("posts", "comments"):
    with pg.cursor() as cur:
        cur.execute(f"SELECT COUNT(*) FROM {table}")
        print(f"  {table}: {cur.fetchone()[0]:,}")

# ── Posts: date range ─────────────────────────────────────────────────────────

print("\n=== DATE RANGE (posts) ===")
with pg.cursor() as cur:
    cur.execute("SELECT MIN(created_date), MAX(created_date) FROM posts")
    lo, hi = cur.fetchone()
    print(f"  {lo}  →  {hi}")

# ── Posts: by subreddit ───────────────────────────────────────────────────────

print("\n=== POSTS BY SUBREDDIT ===")
df_subs = pd.read_sql(
    "SELECT subreddit, COUNT(*) AS posts FROM posts GROUP BY subreddit ORDER BY posts DESC",
    pg,
)
print(df_subs.to_string(index=False))

# ── Posts: by year ────────────────────────────────────────────────────────────

print("\n=== POSTS BY YEAR ===")
df_years = pd.read_sql(
    "SELECT LEFT(created_date, 4) AS year, COUNT(*) AS posts "
    "FROM posts GROUP BY year ORDER BY year",
    pg,
)
print(df_years.to_string(index=False))

# ── Sample rows ───────────────────────────────────────────────────────────────

print("\n=== SAMPLE POSTS (5 rows) ===")
df_sample = pd.read_sql(
    "SELECT post_id, subreddit, created_date, score, num_comments, "
    "LEFT(title, 80) AS title FROM posts ORDER BY RANDOM() LIMIT 5",
    pg,
)
pd.set_option("display.max_colwidth", 80)
pd.set_option("display.width", 200)
print(df_sample.to_string(index=False))

# ── Posts with most comments ──────────────────────────────────────────────────

print("\n=== TOP 10 POSTS BY COMMENT COUNT ===")
df_top = pd.read_sql(
    "SELECT subreddit, created_date, num_comments, score, LEFT(title, 70) AS title "
    "FROM posts ORDER BY num_comments DESC LIMIT 10",
    pg,
)
print(df_top.to_string(index=False))

pg.close()
