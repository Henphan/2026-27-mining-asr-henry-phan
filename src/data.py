"""Dataset loading. Returns plain numpy arrays + strings so later stages
(noise mixing, ASR, scoring) never depend on Hugging Face `datasets`."""

from datasets import load_dataset

TARGET_SR = 16_000      # Whisper expects 16 kHz audio
MAX_DURATION_S = 30.0   # Whisper's encoder window; longer clips would be truncated


def load_librispeech_subset(n=50, seed=42, config="clean", split="test", buffer_size=1000):
    """Return `n` reproducibly shuffled LibriSpeech utterances of <= 30 s.

    Each item: {id, speaker_id, array (float32), sampling_rate, duration_s, reference}.
    """
    ds = load_dataset("openslr/librispeech_asr", config, split=split, streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=buffer_size)

    samples = []
    for row in ds:
        audio = row["audio"]
        array, sr = audio["array"], audio["sampling_rate"]
        if sr != TARGET_SR:
            raise ValueError(f"{row['id']}: expected {TARGET_SR} Hz, got {sr}")

        duration = len(array) / sr
        if duration > MAX_DURATION_S:
            continue

        samples.append({
            "id": row["id"],
            "speaker_id": row["speaker_id"],
            "array": array.astype("float32"),
            "sampling_rate": sr,
            "duration_s": duration,
            "reference": row["text"],
        })
        if len(samples) == n:
            break
    return samples
