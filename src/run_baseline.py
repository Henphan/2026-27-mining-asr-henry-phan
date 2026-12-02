"""Baseline: LibriSpeech test-clean subset -> Whisper -> normalise -> WER.

Usage:
    python src/run_baseline.py --model openai/whisper-base --n 50
"""

import argparse
import time
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
# Load HF_TOKEN (and any other secrets) from <repo>/.env into the environment.
# Must run before the imports below: metrics.py downloads from the Hub at import
# time, and huggingface_hub reads HF_TOKEN from the environment automatically.
load_dotenv(REPO_ROOT / ".env")

import jiwer  # noqa: E402
import pandas as pd  # noqa: E402

from asr import ASRModel  # noqa: E402
from data import load_librispeech_subset  # noqa: E402
from metrics import compute_wer, normalise  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="openai/whisper-base")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    # Step 2: data
    print(f"Loading {args.n} LibriSpeech test-clean utterances (seed={args.seed})...")
    samples = load_librispeech_subset(n=args.n, seed=args.seed)
    audio_s = sum(s["duration_s"] for s in samples)
    print(f"  {len(samples)} clips, {audio_s / 60:.1f} min of audio")

    # Step 3: transcription (warm-up call excluded from timing)
    print(f"Loading model {args.model}...")
    asr = ASRModel(args.model, batch_size=args.batch_size)
    asr.transcribe(samples[:1])
    start = time.perf_counter()
    hyps = asr.transcribe(samples)
    runtime = time.perf_counter() - start

    # Step 4: normalisation + WER
    rows = []
    for s, hyp in zip(samples, hyps):
        ref_norm, hyp_norm = normalise(s["reference"]), normalise(hyp)
        if not ref_norm.strip():
            print(f"  skipping {s['id']}: empty reference after normalisation")
            continue
        u = jiwer.process_words(ref_norm, hyp_norm)
        rows.append({
            "id": s["id"],
            "speaker_id": s["speaker_id"],
            "duration_s": round(s["duration_s"], 2),
            "reference": s["reference"],
            "hypothesis": hyp,
            "ref_norm": ref_norm,
            "hyp_norm": hyp_norm,
            "wer": u.wer,
            "substitutions": u.substitutions,
            "deletions": u.deletions,
            "insertions": u.insertions,
        })
    df = pd.DataFrame(rows)
    corpus = compute_wer(df["ref_norm"].tolist(), df["hyp_norm"].tolist())

    # Step 5: save + inspect
    RESULTS_DIR.mkdir(exist_ok=True)
    # n and seed in the name so runs with different settings never overwrite each other.
    model_name = args.model.split("/")[-1]
    out_path = RESULTS_DIR / f"baseline_{model_name}_n{args.n}_seed{args.seed}.csv"
    df.to_csv(out_path, index=False)

    print(f"\n=== {args.model} on {len(df)} test-clean clips ===")
    print(f"Corpus WER:       {corpus['wer']:.2%}  "
          f"(S={corpus['substitutions']} D={corpus['deletions']} "
          f"I={corpus['insertions']} / N={corpus['ref_words']} ref words)")
    print(f"Mean utt. WER:    {df['wer'].mean():.2%}  (for comparison only)")
    print(f"Runtime:          {runtime:.1f} s  (RTF {runtime / audio_s:.3f})")
    print(f"Saved:            {out_path}")

    print("\n=== 5 worst utterances ===")
    for _, r in df.sort_values("wer", ascending=False).head(5).iterrows():
        print(f"\n[{r['id']}] WER {r['wer']:.1%}")
        print(f"  REF: {r['ref_norm']}")
        print(f"  HYP: {r['hyp_norm']}")


if __name__ == "__main__":
    main()
