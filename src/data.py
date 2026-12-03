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
        sample = _row_to_sample(row)
        if sample is None:
            continue
        samples.append(sample)
        if len(samples) == n:
            break
    return samples


def load_librispeech_by_ids(ids, config="clean", split="test"):
    """Return the LibriSpeech utterances with the given ids, sorted by id.

    Same item format and <= 30 s limit as `load_librispeech_subset`. Audio is
    only decoded for the requested rows. Ids that are not in the split, or whose
    clip is over 30 s, are reported and left out.
    """
    wanted = set(ids)
    ds = load_dataset("openslr/librispeech_asr", config, split=split, streaming=True)

    samples, too_long, found = [], [], set()
    for row in ds:
        if row["id"] not in wanted:
            continue  # file is opened lazily, but its samples are never decoded
        found.add(row["id"])
        sample = _row_to_sample(row)
        if sample is None:
            too_long.append(row["id"])
        else:
            samples.append(sample)
        if found == wanted:
            break

    missing = sorted(wanted - found)
    if missing:
        print(f"  warning: {len(missing)} id(s) not found in {split}-{config}: {missing}")
    if too_long:
        print(f"  warning: skipped {len(too_long)} clip(s) over {MAX_DURATION_S:.0f} s: {sorted(too_long)}")
    return sorted(samples, key=lambda s: s["id"])


def _row_to_sample(row):
    """Convert a dataset row to a sample dict, or None if the clip is over 30 s."""
    audio = row["audio"]
    array, sr = audio["array"], audio["sampling_rate"]
    if sr != TARGET_SR:
        raise ValueError(f"{row['id']}: expected {TARGET_SR} Hz, got {sr}")

    duration = len(array) / sr
    if duration > MAX_DURATION_S:
        return None

    return {
        "id": row["id"],
        "speaker_id": row["speaker_id"],
        "array": array.astype("float32"),
        "sampling_rate": sr,
        "duration_s": duration,
        "reference": row["text"],
    }
