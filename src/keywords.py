"""Keyword search over LibriSpeech transcripts, for keyword miss rate (KMR) experiments.

Builds a text-only index of a split (no audio is decoded), then finds every
utterance whose normalised reference contains each keyword as a whole word.
Audio for the matching utterances is loaded afterwards with
`data.load_librispeech_by_ids`.

Usage:
    python src/keywords.py                      # default keyword list
    python src/keywords.py --keywords fire gas  # custom list
    python src/keywords.py --rebuild            # regenerate the cached index
"""

import argparse
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
# Must run before importing metrics, which downloads the Whisper tokenizer at
# import time using HF_TOKEN from the environment (same order as run_baseline.py).
load_dotenv(REPO_ROOT / ".env")

import pandas as pd  # noqa: E402

from metrics import normalise  # noqa: E402

DATA_DIR = REPO_ROOT / "data"
RESULTS_DIR = REPO_ROOT / "results"

# Single-word mining-safety terms. Multi-word phrases (e.g. "rock fall",
# "man down") and hyphenated terms that normalise to two words
# ("self-rescuer" -> "self rescuer") are not supported yet.
DEFAULT_KEYWORDS = [
    "fire", "gas", "fumes", "explosion", "inrush", "evacuate", "withdraw",
    "isolate", "refuge", "surface", "rescue", "emergency", "radio",
]


def prepare_keywords(words):
    """Normalise keywords the same way as references, and drop duplicates.

    Raises ValueError for a keyword that is empty or becomes more than one
    word after normalisation, since only single-word matching is supported.
    """
    prepared = []
    for word in words:
        tokens = normalise(word).split()
        if len(tokens) != 1:
            raise ValueError(
                f"keyword {word!r} normalises to {tokens}; only single words are supported"
            )
        if tokens[0] not in prepared:
            prepared.append(tokens[0])
    return prepared


def build_index(config="clean", split="test", rebuild=False):
    """Return a DataFrame of every utterance in the split: id, speaker_id, text, ref_norm.

    Only the transcript columns are read, so no audio is decoded. The result is
    cached in data/index_<config>_<split>.csv and reused unless `rebuild` is set.
    """
    cache_path = DATA_DIR / f"index_{config}_{split}.csv"
    if cache_path.exists() and not rebuild:
        return pd.read_csv(cache_path, keep_default_na=False)

    # Imported here so the rest of this module does not depend on HF `datasets`.
    from datasets import load_dataset

    ds = load_dataset("openslr/librispeech_asr", config, split=split, streaming=True)
    ds = ds.select_columns(["id", "speaker_id", "text"])
    index = pd.DataFrame(list(ds))
    index["ref_norm"] = index["text"].map(normalise)
    index = index.sort_values("id").reset_index(drop=True)

    DATA_DIR.mkdir(exist_ok=True)
    index.to_csv(cache_path, index=False)
    return index


def find_keyword_hits(index, keywords):
    """Count whole-word matches of each keyword in each utterance's ref_norm.

    `keywords` must already be prepared with `prepare_keywords`. Returns one row
    per (utterance, keyword) pair with count > 0: id, speaker_id, keyword, count.
    """
    rows = []
    for utt in index.itertuples(index=False):
        tokens = utt.ref_norm.split()
        for keyword in keywords:
            count = tokens.count(keyword)
            if count:
                rows.append({
                    "id": utt.id,
                    "speaker_id": utt.speaker_id,
                    "keyword": keyword,
                    "count": count,
                })
    return pd.DataFrame(rows, columns=["id", "speaker_id", "keyword", "count"])


def summarise_hits(hits, keywords):
    """One row per keyword (zero-hit keywords included): occurrences, utterances, speakers."""
    summary = hits.groupby("keyword").agg(
        occurrences=("count", "sum"),
        utterances=("id", "nunique"),
        speakers=("speaker_id", "nunique"),
    )
    summary = summary.reindex(keywords, fill_value=0)
    return summary.sort_values("occurrences", ascending=False).reset_index()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keywords", nargs="+", default=DEFAULT_KEYWORDS)
    parser.add_argument("--rebuild", action="store_true", help="regenerate the cached index")
    args = parser.parse_args()

    config, split = "clean", "test"
    keywords = prepare_keywords(args.keywords)

    print(f"Building transcript index for LibriSpeech {split}-{config}...")
    index = build_index(config, split, rebuild=args.rebuild)
    print(f"  {len(index)} utterances")

    hits = find_keyword_hits(index, keywords)
    summary = summarise_hits(hits, keywords)
    print(f"\nKeyword frequencies ({len(keywords)} keywords):")
    print(summary.to_string(index=False))
    print(f"\n{hits['id'].nunique()} utterances contain at least one keyword, "
          f"{hits['count'].sum()} keyword occurrences in total")

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"keyword_hits_{config}_{split}.csv"
    hits.to_csv(out_path, index=False)
    print(f"Saved hit table -> {out_path}")


if __name__ == "__main__":
    main()
