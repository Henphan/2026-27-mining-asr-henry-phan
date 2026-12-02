# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project context

Research workspace (student: Henry Phan) studying ASR robustness for mining-industry audio: machinery noise, radio degradation, PPE-muffled speech, diverse accents, and safety-critical terminology. It is at an early stage. The current code is a clean-speech baseline (LibriSpeech → Whisper → WER) that later noise and domain experiments will build on. Research questions, datasets and models are not finalised. `Learning_Documentation.md` is the student's running notes and experiment log; planned next step there is a keyword-search function over utterances. Planned model access: Whisper and wav2vec2 via HF Transformers, LibriSpeech via HF Datasets.

## Setup and commands

Python 3.12 virtualenv at `.venv/` (WSL/Linux; GPU used automatically if CUDA is available, with fp16).

```bash
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then set HF_TOKEN (read-only Hugging Face token)
```

Run the baseline (from repo root; the script puts `src/` on the import path implicitly because it lives there):

```bash
python src/run_baseline.py --model openai/whisper-base --n 50 [--seed 42] [--batch-size 8]
```

Output goes to `results/baseline_<model-name>.csv` (one row per utterance), with corpus WER, RTF and the 5 worst utterances printed to stdout. There is no test suite, linter config or build step.

## Architecture

`src/` is a staged pipeline where each stage passes plain Python/numpy data, so stages can be swapped independently:

- `data.py`: streams LibriSpeech (`openslr/librispeech_asr`, test-clean by default) from the HF Hub, shuffles with a fixed seed and buffer, drops clips over 30 s (Whisper's window), and returns dicts `{id, speaker_id, array (float32), sampling_rate, duration_s, reference}`. Later stages must not depend on HF `datasets`. Noise mixing is meant to slot in between data and ASR, working on these arrays.
- `asr.py`: `ASRModel` wraps a HF `pipeline("automatic-speech-recognition")`; `transcribe(samples) -> list[str]`. Swapping models should only touch this file. Defaults force English transcription (`language="en", task="transcribe"`) rather than language detection or translation.
- `metrics.py`: `normalise()` uses Whisper's `EnglishTextNormalizer` (via `WhisperTokenizer("openai/whisper-base").normalize`) and is applied to **both** references and hypotheses for **every** model, including non-Whisper ones, so WERs are comparable. `compute_wer()` gives corpus-level WER via `jiwer`. Note that this module downloads from the Hub at import time.
- `run_baseline.py`: orchestrates the stages. It calls `load_dotenv` *before* importing the other modules so `HF_TOKEN` is set when `metrics.py` downloads at import; keep that order. A one-clip warm-up transcription is excluded from timing. Utterances with an empty normalised reference are skipped. **Corpus WER** (pooled S/D/I over all reference words) is the headline metric; mean per-utterance WER is printed only for comparison.

`data/` (local datasets) and `results/` (run outputs) are gitignored.

## Git conventions

Do not add Claude as a co-author on any commit: no `Co-Authored-By: Claude ...` trailer or other Claude attribution lines in commit messages or pull request descriptions.
