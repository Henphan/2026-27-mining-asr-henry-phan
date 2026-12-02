"""Text normalisation and WER scoring."""

import jiwer
from transformers import WhisperTokenizer

# Whisper's EnglishTextNormalizer (with the British->American spelling map),
# exposed through the tokenizer's `normalize` method. The normaliser is the same
# across Whisper sizes, so load it once and use it for *every* model's output.
_tokenizer = WhisperTokenizer.from_pretrained("openai/whisper-base")


def normalise(text: str) -> str:
    return _tokenizer.normalize(text)


def compute_wer(refs_norm, hyps_norm):
    """Corpus-level WER and error counts over already-normalised texts."""
    out = jiwer.process_words(refs_norm, hyps_norm)
    return {
        "wer": out.wer,
        "substitutions": out.substitutions,
        "deletions": out.deletions,
        "insertions": out.insertions,
        "hits": out.hits,
        "ref_words": out.hits + out.substitutions + out.deletions,
    }
