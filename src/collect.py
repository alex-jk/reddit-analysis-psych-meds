"""
collect.py - Fetch posts and comments from target subreddits.

Saves raw data to data/raw/ as CSV files, one per subreddit.
Does not filter by medication at this stage - that's handled by filter.py.
"""

import os
import time
import pandas as pd
import praw
from dotenv import load_dotenv

load_dotenv()

# --- Configuration -----------------------------------------------------------

SUBREDDITS = [
    "depressionregimens",
    "OCD",
    "Anxiety",
    "bipolar",
    "bipolar2",
    "mentalhealth",
    "psychology",
]

# How many posts to fetch per subreddit (Reddit API max per request: 100)
POST_LIMIT = 500

# Search terms to cast a wide net - filter.py narrows this down
SEARCH_QUERY = "lamotrigine OR lamictal"

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")

# -----------------------------------------------------------------------------


def get_reddit_client() -> praw.Reddit:
    client_id = os.getenv("REDDIT_CLIENT_ID")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET")
    user_agent = os.getenv("REDDIT_USER_AGENT")

    if not all([client_id, client_secret, user_agent]):
        raise EnvironmentError(
            "Missing Reddit API credentials. "
            "Copy .env.example to .env and fill in your credentials."
        )

    return praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
    )


def fetch_posts(reddit: praw.Reddit, subreddit_name: str) -> list[dict]:
    """Search a subreddit for posts matching SEARCH_QUERY."""
    print(f"  Fetching r/{subreddit_name} ...")
    subreddit = reddit.subreddit(subreddit_name)
    posts = []

    try:
        results = subreddit.search(SEARCH_QUERY, limit=POST_LIMIT, sort="new")
        for post in results:
            posts.append({
                "post_id": post.id,
                "subreddit": subreddit_name,
                "title": post.title,
                "selftext": post.selftext,
                "score": post.score,
                "num_comments": post.num_comments,
                "created_utc": post.created_utc,
                "url": post.url,
                "author": str(post.author),
            })
        print(f"    -> {len(posts)} posts found")
    except Exception as e:
        print(f"    -> ERROR fetching r/{subreddit_name}: {e}")

    # Be polite to the API
    time.sleep(1)
    return posts


def fetch_comments(reddit: praw.Reddit, post_id: str, max_comments: int = 50) -> list[dict]:
    """Fetch top-level comments for a given post."""
    submission = reddit.submission(id=post_id)
    submission.comments.replace_more(limit=0)  # skip MoreComments objects

    comments = []
    for comment in list(submission.comments)[:max_comments]:
        comments.append({
            "comment_id": comment.id,
            "post_id": post_id,
            "body": comment.body,
            "score": comment.score,
            "created_utc": comment.created_utc,
            "author": str(comment.author),
        })
    return comments


def save(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"    Saved {len(df)} rows -> {path}")


def main():
    print("Connecting to Reddit API ...")
    reddit = get_reddit_client()

    all_posts = []
    all_comments = []

    for sub in SUBREDDITS:
        posts = fetch_posts(reddit, sub)
        all_posts.extend(posts)

        # Fetch comments for each post
        print(f"  Fetching comments for {len(posts)} posts in r/{sub} ...")
        for post in posts:
            comments = fetch_comments(reddit, post["post_id"])
            all_comments.extend(comments)
            time.sleep(0.5)

    posts_df = pd.DataFrame(all_posts)
    comments_df = pd.DataFrame(all_comments)

    save(posts_df, os.path.join(RAW_DIR, "posts_raw.csv"))
    save(comments_df, os.path.join(RAW_DIR, "comments_raw.csv"))

    print(f"\nDone. {len(posts_df)} posts, {len(comments_df)} comments collected.")


if __name__ == "__main__":
    main()
