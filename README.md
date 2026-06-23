# Reddit Psych Med Analysis

Analyzes Reddit posts about psychiatric medications to extract insights on user experiences — benefits, side effects, sleep effects, mood, and more.

## Starting focus: Lamotrigine

Subreddits: r/depressionregimens, r/OCD, r/anxiety (and others)

## Project structure

```
data/
  raw/         # raw Reddit posts (gitignored)
  processed/   # cleaned/filtered data (gitignored)
  output/      # analysis results
src/
  collect.py   # Reddit data collection
  filter.py    # filter posts for target medications
  analyze.py   # text summarization & analysis
notebooks/     # exploratory analysis
```

## Setup

1. Copy `.env.example` to `.env` and fill in your Reddit API credentials
2. `pip install -r requirements.txt`
3. Run `python src/collect.py` to fetch posts
