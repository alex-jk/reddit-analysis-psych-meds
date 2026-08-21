"""
Debug: check post counts for target subreddits across all of 2025,
plus lamotrigine keyword matches in depressionregimens.

Two lightweight queries per month:
  1. Total post counts per subreddit (no text columns read)
  2. Keyword matches in depressionregimens only (~100 posts/month, no OOM risk)
Sleeps 5s between months to avoid rate limiting.
"""
import os
import time
import duckdb
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

conn = duckdb.connect()
hf_token = os.getenv("HF_TOKEN")
conn.execute("INSTALL httpfs; LOAD httpfs;")
conn.execute(f"CREATE OR REPLACE SECRET hf_secret (TYPE HUGGINGFACE, TOKEN '{hf_token}')")

SUBREDDITS = ('ocd', 'anxiety', 'depressionregimens', 'lamotrigine', 'lamictal')
MONTHS = [f"{m:02d}" for m in range(1, 13)]

count_frames = []
kw_frames = []

for month in MONTHS:
    path = f"hf://datasets/open-index/arctic/data/submissions/2025/{month}/*.parquet"
    print(f"  Scanning 2025/{month} ...", end=" ", flush=True)
    try:
        # Query 1: post counts only - DuckDB column pruning skips selftext automatically
        df_counts = conn.execute(f"""
            SELECT
                subreddit,
                '2025-{month}' AS month,
                count(*) AS total_posts
            FROM read_parquet('{path}')
            WHERE lower(subreddit) IN {SUBREDDITS}
            GROUP BY subreddit
        """).fetchdf()
        count_frames.append(df_counts)

        # Query 2: keyword matches, depressionregimens only (~100 posts - tiny)
        df_kw = conn.execute(f"""
            SELECT
                '2025-{month}' AS month,
                count(*) AS kw_posts
            FROM read_parquet('{path}')
            WHERE lower(subreddit) = 'depressionregimens'
              AND (lower(title)    LIKE '%lamotrigine%'
                OR lower(selftext) LIKE '%lamotrigine%'
                OR lower(title)    LIKE '%lamictal%'
                OR lower(selftext) LIKE '%lamictal%')
        """).fetchdf()
        kw_frames.append(df_kw)

        counts = df_counts.set_index('subreddit')['total_posts'].to_dict()
        kw = df_kw['kw_posts'].iloc[0] if not df_kw.empty else 0
        print(", ".join(f"{k}:{v}" for k, v in counts.items()) + f"  | dr_kw:{kw}")
    except Exception as e:
        print(f"ERROR: {e}")
    time.sleep(20)

if not count_frames:
    print("No data collected.")
    raise SystemExit(1)

counts_data = pd.concat(count_frames, ignore_index=True)
kw_data = pd.concat(kw_frames, ignore_index=True) if kw_frames else pd.DataFrame()
counts_data['subreddit_lower'] = counts_data['subreddit'].str.lower()

# 1. depressionregimens monthly counts
print("\n=== depressionregimens monthly post counts (full 2025) ===")
dr = counts_data[counts_data['subreddit_lower'] == 'depressionregimens'].sort_values('month')
print(dr[['month', 'total_posts']].to_string(index=False))
print(f"Total: {dr['total_posts'].sum()}")

# 2. All target subreddits totals
print("\n=== All target subreddits: total posts in 2025 ===")
totals = (counts_data.groupby('subreddit')
                     .agg(posts=('total_posts', 'sum'))
                     .reset_index()
                     .sort_values('subreddit'))
print(totals.to_string(index=False))

# 3. Keyword matches in depressionregimens
if not kw_data.empty:
    print("\n=== Lamotrigine/lamictal keyword matches in depressionregimens (2025) ===")
    print(kw_data.to_string(index=False))
    print(f"Total keyword matches: {kw_data['kw_posts'].sum()}")
