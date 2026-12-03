# AGENTS.md

Guidance for coding agents (Claude Code, Codex and others) working in this repository.

## Project context

Research workspace (student: Henry Phan) studying ASR robustness for mining-industry audio: machinery noise, radio degradation, PPE-muffled speech, diverse accents, and safety-critical terminology. It is at an early stage. The current code is a clean-speech baseline (LibriSpeech → Whisper → WER) that later noise and domain experiments will build on. Research questions, datasets and models are not finalised. `README.md` describes the research scope. `Learning_Documentation.md` is the student's running notes, experiment log and plans for next steps. Planned model access: Whisper and wav2vec2 via HF Transformers, LibriSpeech via HF Datasets.

## Setup and commands

Python 3.12 virtualenv at `.venv/` (WSL/Linux; GPU used automatically if CUDA is available, with fp16). From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env   # then set HF_TOKEN (read-only Hugging Face token)
```

Keep `.env` out of Git.

Run the baseline (from repo root; the script puts `src/` on the import path implicitly because it lives there):

```bash
python src/run_baseline.py --model openai/whisper-base --n 50 --seed 42
```

`--batch-size` (default 8) is optional. Output goes to `results/baseline_<model-name>_n<n>_seed<seed>.csv`, e.g. `results/baseline_whisper-base_n50_seed42.csv` (one row per scored utterance), with corpus WER, RTF and the 5 worst utterances printed to stdout. Re-running with the same model, `--n` and `--seed` overwrites that file. There is no build step.

Find the test-clean utterances that contain keywords (for keyword miss rate experiments):

```bash
python src/keywords.py                       # default mining-safety keyword list
python src/keywords.py --keywords fire gas   # custom list; --rebuild regenerates the cached index
```

This prints per-keyword occurrence, utterance and speaker counts and writes `results/keyword_hits_clean_test.csv` (one row per utterance and keyword, with the occurrence count). The first run builds a transcript index at `data/index_clean_test.csv`; later runs reuse it.

## Architecture

`src/` is a staged pipeline where each stage passes plain Python values and NumPy arrays, so stages can be swapped independently:

- `data.py`: streams LibriSpeech (`openslr/librispeech_asr`, test-clean by default) from the HF Hub, shuffles with a fixed seed and buffer, drops clips over 30 s (Whisper's window), and returns dicts `{id, speaker_id, array (float32), sampling_rate, duration_s, reference}`. Later stages must not depend on HF `datasets`. Noise mixing is meant to slot in between data and ASR, working on these arrays.
- `keywords.py`: keyword search for keyword miss rate (KMR) experiments. `build_index()` reads only the transcript columns of a split (no audio) and caches `id, speaker_id, text, ref_norm`. `prepare_keywords()` normalises keywords with `metrics.normalise()` and rejects any that are empty or become more than one word (multi-word phrases are not supported yet). `find_keyword_hits()` counts exact whole-word matches in `ref_norm` (so "fire" does not match "fires"). Audio for the hits is loaded with `data.load_librispeech_by_ids()`, which returns the same dicts as `load_librispeech_subset()`, sorted by id, and drops clips over 30 s. Like `run_baseline.py`, it calls `load_dotenv` before importing `metrics`.
- `asr.py`: `ASRModel` wraps a HF `pipeline("automatic-speech-recognition")`; `transcribe(samples) -> list[str]`. Swapping models should only touch this file. Defaults force English transcription (`language="en", task="transcribe"`) rather than language detection or translation. These are Whisper-style generation arguments, so `--model` currently assumes a Whisper-family model; other architectures (e.g. wav2vec2/CTC) need changes in this wrapper. Keep the sample-in, transcript-out interface when doing so.
- `metrics.py`: `normalise()` uses Whisper's `EnglishTextNormalizer` (via `WhisperTokenizer("openai/whisper-base").normalize`) and is applied to **both** references and hypotheses for **every** model, including non-Whisper ones, so WERs are comparable. `compute_wer()` gives corpus-level WER via `jiwer`. Importing this module loads the Whisper tokenizer, which contacts the Hugging Face Hub if its files are not already cached.
- `run_baseline.py`: orchestrates the stages. It calls `load_dotenv` *before* importing the other modules so `HF_TOKEN` is set when `metrics.py` loads the tokenizer at import; keep that order. A one-clip warm-up transcription is excluded from timing. Utterances with an empty normalised reference are skipped. **Corpus WER** (pooled S/D/I over all reference words) is the headline metric; mean per-utterance WER is printed only for comparison.

`data/` (local datasets) and `results/` (run outputs) are gitignored.

## Coding conventions

Use four spaces for indentation, `snake_case` for functions and variables, and `PascalCase` for classes. There is no configured formatter or linter.

## Testing and validation

Unit tests for keyword matching live in `tests/` and use the standard-library `unittest` (no extra dependencies): `python -m unittest discover tests`. They need the Whisper tokenizer, which is downloaded on first use. There is no coverage target. For a smoke test of the baseline, run the baseline with `--n 5 --seed 42` and check the reported corpus WER and CSV rows. Because the filename includes `n` and `seed`, this writes to a separate `..._n5_seed42.csv` and does not touch full-run results. For comparisons, use the same model, sample count, seed and dataset split unless one is the variable under study, and check that the runs' CSVs list the same utterance `id`s, so you know they scored the same clips.

## Git conventions

Use short, action-led commit subjects, following the history's "Add LibriSpeech -> Whisper -> WER baseline". In pull requests, explain the change, link a related issue if one exists, and include the validation command and any relevant WER results.

Do not add AI-assistant attribution to commits or pull requests: no `Co-Authored-By: Claude ...` (or other agent) trailers and no "Generated with ..." lines.
