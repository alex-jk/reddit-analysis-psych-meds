"""
med_combos.py - Normalize co_medications and analyze/filter lamotrigine combinations.

Reads data/output/positive_highlights.csv (produced by extract_highlights.py),
maps brand names/typos/generics to a single canonical name per medication,
drops non-medication entries GPT sometimes includes (e.g. "CBT", "trauma"),
and lets you:

  - see the most common single co-medications
  - see the most common 2-drug combinations
  - filter to posts mentioning a specific medication (matches brand or generic)

co_medications entries carry a sentiment ("positive"/"negative"/"unclear") for
whether the post credits THAT specific medication with helping -- a post can be
"positive" overall for lamotrigine while explicitly saying a co-medication made
things worse (e.g. someone who's had years of lamotrigine success but just
started buspirone and had a bad reaction to it). By default this script only
counts and ranks co-medications with sentiment="positive", so "combo" always
means "this pairing was reported as helping," not just "was mentioned."
Pass --all-sentiments to include negative/unclear mentions too.

Run (summary):            venv/Scripts/python src/analysis/med_combos.py
Filter for one med:       venv/Scripts/python src/analysis/med_combos.py --filter wellbutrin
Write normalized column:  venv/Scripts/python src/analysis/med_combos.py --save
Sorted combo CSV:         venv/Scripts/python src/analysis/med_combos.py --save-sorted
"""

import argparse
import ast
from collections import Counter, defaultdict
from itertools import combinations

import pandas as pd

CSV_PATH = "data/output/positive_highlights.csv"

# canonical name -> aliases (brand names, generics, misspellings, alt casings)
# canonical form used = generic name, except for stimulants/antipsychotics
# where the brand name is what people actually say.
CANONICAL_MAP = {
    "bupropion":       ["wellbutrin", "bupropion"],
    "sertraline":      ["zoloft", "sertraline"],
    "escitalopram":    ["lexapro", "cipralex", "escitalopram"],
    "venlafaxine":     ["effexor", "venlafaxine"],
    "desvenlafaxine":  ["pristiq", "desvenlafaxine"],
    "buspirone":       ["buspar", "buspirone"],
    "duloxetine":      ["cymbalta", "duloxetine"],
    "clonazepam":      ["klonopin", "clonazepam"],
    "quetiapine":      ["seroquel", "quetiapine", "quetiapina"],
    "pregabalin":      ["lyrica", "pregabalin"],
    "olanzapine":      ["zyprexa", "olanzapine"],
    "clomipramine":    ["anafranil", "clomipramine"],
    "trazodone":       ["trazodone"],
    "hydroxyzine":     ["hydroxyzine", "hydroxizine"],
    "fluoxetine":      ["prozac", "fluoxetine"],
    "lithium":         ["lithium", "lithium orotate"],
    "levetiracetam":   ["keppra", "levetiracetam"],
    "mirtazapine":     ["mirtazapine", "remeron"],
    "topiramate":      ["topamax", "topiramate"],
    "alprazolam":      ["xanax", "alprazolam"],
    "vortioxetine":    ["trintellix", "vortioxetine"],
    "valproate":       ["depakin", "depakote", "valproate", "valproic acid"],
    "amitriptyline":   ["amitriptyline"],
    "guanfacine":      ["intuniv", "guanfacine"],
    "clonidine":       ["catapres", "clonidine"],
    "aripiprazole":    ["abilify", "aripiprazole"],
    "methylphenidate": ["ritalin", "attex", "concerta", "methylphenidate"],
    "amphetamine salts (adderall)": ["adderall"],
    "lisdexamfetamine (vyvanse)":   ["vyvanse", "lisdexamfetamine"],
    "lorazepam":       ["ativan", "lorazepam"],
    "risperidone":     ["risperidone", "respiridone"],
    "propranolol":     ["propranolol"],
    "prazosin":        ["prazosin"],
    "ketamine":        ["ketamine"],
    "etifoxine":       ["etifoxine"],
    "oxybutynin":      ["oxybutynin", "oxybutaline"],
    "lurasidone":      ["latuda", "lurasidone"],
    "cariprazine":     ["vrylar", "vraylar", "cariprazine"],
    "diphenhydramine (zzzquil)": ["zquil", "zzzquil"],
    "melatonin":       ["melatonin"],
    "cbd":             ["cbd"],
    # adjunct / non-psych meds, kept but easy to exclude via --psych-only
    "metoprolol":      ["metoprolol"],
    "candesartan":     ["candesartan"],
    "midodrine":       ["midodrine"],
    "cetirizine":      ["cetirizine"],
    "clindamycin":     ["clindamycin"],
    "doxycycline":     ["doxycycline"],
    # supplements
    "magnesium":       ["magnesium"],
    "omega3":          ["omega3", "omega-3"],
    "methylfolate":    ["methylfolate"],
    "folic acid":      ["folic acid"],
    "vitamin d":       ["vitamin d"],
}

# not a medication at all -- drop these outright
DROP_TERMS = {"trauma", "cbt", "ssri", "adhd medication", "stimulant adhd medication", "benzodiazepine"}

ALIAS_TO_CANONICAL = {
    alias: canonical
    for canonical, aliases in CANONICAL_MAP.items()
    for alias in aliases
}

NON_PSYCH = {
    "metoprolol", "candesartan", "midodrine", "cetirizine", "clindamycin",
    "doxycycline", "magnesium", "omega3", "methylfolate", "folic acid",
    "vitamin d", "cbd", "melatonin", "diphenhydramine (zzzquil)",
}


def normalize_med(raw: str) -> str | None:
    key = raw.strip().lower()
    if key in DROP_TERMS:
        return None
    return ALIAS_TO_CANONICAL.get(key, key)  # fall back to lowercased raw if unmapped


def parse_med_entry(entry) -> tuple[str, str]:
    """Returns (raw_name, sentiment). Older rows (pre-sentiment extraction) are
    plain strings and get sentiment='unclear' since we don't know."""
    if isinstance(entry, dict):
        return entry.get("name", ""), entry.get("sentiment", "unclear")
    return str(entry), "unclear"


def resolve_sentiment_per_med(entries: list) -> dict:
    """Normalizes names and collapses duplicate mentions of the same drug in one
    post to a single sentiment (positive wins over negative wins over unclear)."""
    by_name = defaultdict(list)
    for raw_name, sentiment in entries:
        norm = normalize_med(raw_name)
        if norm:
            by_name[norm].append(sentiment)
    resolved = {}
    for name, sentiments in by_name.items():
        if "positive" in sentiments:
            resolved[name] = "positive"
        elif "negative" in sentiments:
            resolved[name] = "negative"
        else:
            resolved[name] = "unclear"
    return resolved


def load_normalized(include_bipolar: bool = False) -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    df["co_medications"] = df["co_medications"].apply(
        lambda x: ast.literal_eval(x) if pd.notna(x) and str(x) not in ("", "[]") else []
    )
    df["co_meds_resolved"] = df["co_medications"].apply(
        lambda lst: resolve_sentiment_per_med(parse_med_entry(e) for e in lst)
    )
    # all mentioned co-meds regardless of sentiment
    df["co_meds_normalized"] = df["co_meds_resolved"].apply(lambda d: sorted(d.keys()))
    # only co-meds the post explicitly credits with helping
    df["co_meds_positive"] = df["co_meds_resolved"].apply(
        lambda d: sorted(n for n, s in d.items() if s == "positive")
    )
    df["co_meds_display"] = df["co_meds_resolved"].apply(
        lambda d: ", ".join(f"{n} ({s})" for n, s in sorted(d.items())) if d else ""
    )

    if not include_bipolar:
        before = len(df)
        df = df[df["has_bipolar"] == False].copy()  # noqa: E712
        print(f"Filtered to unipolar-only posts (has_bipolar=False): {before} -> {len(df)}")
    return df


def get_meds_lists(df: pd.DataFrame, psych_only: bool, all_sentiments: bool) -> pd.Series:
    meds_lists = df["co_meds_normalized"] if all_sentiments else df["co_meds_positive"]
    if psych_only:
        meds_lists = meds_lists.apply(lambda lst: [m for m in lst if m not in NON_PSYCH])
    return meds_lists


def print_summary(df: pd.DataFrame, psych_only: bool, all_sentiments: bool):
    meds_lists = get_meds_lists(df, psych_only, all_sentiments)
    scope = "all mentions" if all_sentiments else "positive-sentiment only"

    singles = Counter(m for lst in meds_lists for m in lst)
    print(f"=== Most common co-medications ({scope}{', psych only' if psych_only else ''}) ===")
    for med, count in singles.most_common(25):
        print(f"  {count:3d}  {med}")

    pairs = Counter(
        pair for lst in meds_lists for pair in combinations(sorted(lst), 2)
    )
    print(f"\n=== Most common 2-drug combinations with lamotrigine ({scope}) ===")
    for pair, count in pairs.most_common(15):
        print(f"  {count:3d}  lamotrigine + {pair[0]} + {pair[1]}")


def filter_med(df: pd.DataFrame, med: str, psych_only: bool, all_sentiments: bool):
    med_norm = normalize_med(med) or med.lower()
    meds_lists = get_meds_lists(df, psych_only, all_sentiments)
    scope = "any sentiment" if all_sentiments else "reported as helping"
    match = df[meds_lists.apply(lambda lst: med_norm in lst)]
    match = match.sort_values("text_length", ascending=False)
    print(f"=== {len(match)} posts where '{med_norm}' ({scope}) is taken alongside lamotrigine ===\n")
    for row in match.itertuples():
        print(f"[{row.post_id}] {row.title}  (len={row.text_length}, co-meds={row.co_meds_display or 'none'})")
        print(f"  {row.highlights}\n")


SORTED_CSV_PATH = "data/output/positive_highlights_by_combo.csv"


def save_sorted_csv(df: pd.DataFrame, psych_only: bool, include_no_combo: bool, all_sentiments: bool):
    meds_lists = get_meds_lists(df, psych_only, all_sentiments)

    # exact combo = the full set of (positive, unless --all-sentiments) co-meds for that post
    combo_keys = meds_lists.apply(lambda lst: tuple(sorted(set(lst))))
    combo_freq = Counter(combo_keys)

    df_out = df.copy()
    df_out["co_meds_ranked_on"] = meds_lists
    df_out["combo_key"] = combo_keys.apply(lambda k: " + ".join(k) if k else "(none)")
    df_out["combo_freq"] = combo_keys.map(combo_freq)
    df_out["combo_size"] = combo_keys.apply(len)  # number of co-meds (i.e. drugs besides lamotrigine)

    if not include_no_combo:
        keep = combo_keys.apply(lambda k: len(k) > 0)
        df_out = df_out[keep.values]

    # rank by: how often this exact combo occurs, then simplest combos first (fewer
    # added drugs), then alphabetically to group identical combos, then story length
    df_out = df_out.sort_values(
        ["combo_freq", "combo_size", "combo_key", "text_length"],
        ascending=[False, True, True, False],
    )
    df_out.to_csv(SORTED_CSV_PATH, index=False)
    scope = "any sentiment" if all_sentiments else "positive-sentiment co-meds only"
    print(f"Saved {len(df_out):,} rows to {SORTED_CSV_PATH} ({scope}), grouped by exact medication combo (most frequent combos first)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--filter", help="Show posts mentioning this medication (brand or generic name)")
    parser.add_argument("--psych-only", action="store_true", help="Exclude supplements/non-psych adjunct meds from summary/sort")
    parser.add_argument("--all-sentiments", action="store_true",
                         help="Include co-meds regardless of sentiment (default: only co-meds explicitly reported as helping)")
    parser.add_argument("--save", action="store_true", help="Write co_meds_normalized/co_meds_positive columns back to the CSV")
    parser.add_argument("--save-sorted", action="store_true",
                         help=f"Write a new CSV ({SORTED_CSV_PATH}) sorted so posts with the most common medication combos come first")
    parser.add_argument("--include-no-combo", action="store_true",
                         help="Include lamotrigine-only posts (no co-medication) in --save-sorted output")
    parser.add_argument("--include-bipolar", action="store_true",
                         help="Include posts with comorbid bipolar (default: unipolar depression only, has_bipolar=False)")
    args = parser.parse_args()

    if args.save:
        # writes the columns back onto the full CSV, so always operate on all rows
        df = load_normalized(include_bipolar=True)
        df_out = pd.read_csv(CSV_PATH)
        df_out["co_meds_normalized"] = df["co_meds_normalized"]
        df_out["co_meds_positive"] = df["co_meds_positive"]
        df_out["co_meds_display"] = df["co_meds_display"]
        df_out.to_csv(CSV_PATH, index=False)
        print(f"Saved co_meds_normalized / co_meds_positive / co_meds_display columns to {CSV_PATH}")
        return

    df = load_normalized(include_bipolar=args.include_bipolar)

    if args.save_sorted:
        save_sorted_csv(df, args.psych_only, args.include_no_combo, args.all_sentiments)
        return

    if args.filter:
        filter_med(df, args.filter, args.psych_only, args.all_sentiments)
    else:
        print_summary(df, args.psych_only, args.all_sentiments)


if __name__ == "__main__":
    main()
