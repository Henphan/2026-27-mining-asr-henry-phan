"""ASR model wrapper. Takes the sample dicts from data.py, returns plain strings.
Swapping models should only require changes in this file."""

import torch
from transformers import pipeline


class ASRModel:
    def __init__(self, model_id="openai/whisper-base", batch_size=8, generate_kwargs=None):
        use_cuda = torch.cuda.is_available()
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model_id,
            dtype=torch.float16 if use_cuda else torch.float32,  # half precision on GPU
            device="cuda:0" if use_cuda else "cpu",
        )
        self.batch_size = batch_size
        # Passed straight to model.generate(): force English transcription
        # instead of automatic language detection / translation.
        self.generate_kwargs = generate_kwargs or {"language": "en", "task": "transcribe"}

    def transcribe(self, samples):
        inputs = [{"raw": s["array"], "sampling_rate": s["sampling_rate"]} for s in samples]
        outputs = self.pipe(inputs, batch_size=self.batch_size, generate_kwargs=self.generate_kwargs)
        return [o["text"].strip() for o in outputs]
