"""
filter.py - Filter raw Reddit posts/comments for lamotrigine-relevant content.

Reads from data/raw/, writes filtered output to data/processed/.
"""

import os
import re
import pandas as pd

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")

# All common names/spellings for lamotrigine
LAMOTRIGINE_TERMS = [
    r"\blamotrigine\b",
    r"\blamictal\b",
    r"\blamictin\b",
    r"\blamotrin\b",
]

PATTERN = re.compile("|".join(LAMOTRIGINE_TERMS), re.IGNORECASE)


def text_mentions_lamotrigine(text: str) -> bool:
    if not isinstance(text, str):
        return False
    return bool(PATTERN.search(text))


def filter_posts(posts_df: pd.DataFrame) -> pd.DataFrame:
    mask = (
        posts_df["title"].apply(text_mentions_lamotrigine)
        | posts_df["selftext"].apply(text_mentions_lamotrigine)
    )
    filtered = posts_df[mask].copy()
    print(f"  Posts: {len(posts_df)} total -> {len(filtered)} mention lamotrigine")
    return filtered


def filter_comments(comments_df: pd.DataFrame, valid_post_ids: set) -> pd.DataFrame:
    """
    Keep comments that either:
    - belong to a lamotrigine post, OR
    - directly mention lamotrigine themselves
    """
    mask = (
        comments_df["post_id"].isin(valid_post_ids)
        | comments_df["body"].apply(text_mentions_lamotrigine)
    )
    filtered = comments_df[mask].copy()
    print(f"  Comments: {len(comments_df)} total -> {len(filtered)} relevant")
    return filtered


def save(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"    Saved -> {path}")


def main():
    posts_path = os.path.join(RAW_DIR, "posts_raw.csv")
    comments_path = os.path.join(RAW_DIR, "comments_raw.csv")

    if not os.path.exists(posts_path):
        print("No raw data found. Run collect.py first.")
        return

    print("Loading raw data ...")
    posts_df = pd.read_csv(posts_path)
    comments_df = pd.read_csv(comments_path) if os.path.exists(comments_path) else pd.DataFrame()

    print("Filtering for lamotrigine ...")
    filtered_posts = filter_posts(posts_df)
    valid_post_ids = set(filtered_posts["post_id"])

    filtered_comments = pd.DataFrame()
    if not comments_df.empty:
        filtered_comments = filter_comments(comments_df, valid_post_ids)

    save(filtered_posts, os.path.join(PROCESSED_DIR, "posts_lamotrigine.csv"))
    if not filtered_comments.empty:
        save(filtered_comments, os.path.join(PROCESSED_DIR, "comments_lamotrigine.csv"))

    print(f"\nDone. Ready for analysis in data/processed/")


if __name__ == "__main__":
    main()
