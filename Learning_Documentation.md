## Hugging Face vs. Python libraries:
- Hugging Face (HF) can be seen as GitHub for machine learning, where instead of providing source code, it provides pretrained model weights, configs, tokenisers, datasets, and documentation.
- HF also provides a standardised interface to different models.
- Additionally, HF also enables for interactions at a lower-level.
- Some things that HF makes easier:
    1. Switching ASR architectures
    2. Fine-tuning
    3. Batch inference
    4. Access to logits and tensors
    5. Custom decoding
- **Interesting**: although the underlying models are the same, the two implementations can lead to different transcription accuracy.

## Hugging Face vs. dataset downloads:
- HF handles most of the downloading, caching, and dataset organisation for you.
- HF provides you structured access to the data, as opposed to the more raw format from manual downloads.
- A useful feature that HF provides is **data streaming*, which allows for data to be retrieved as needed. This can be useful for very large datasets.
- However, advantages from manual downloads include but not limited to:
    1. Complete control over the data
    2. Easy to inspection of individual files
    3. Works offline 
    4. No dependency to the hosting platform
    5. Preserves original dataset structure

## Interface setup for this research:
| Dataset/model | Access method |
|---|---|
|Whisper|HF Transformers|
|wav2vec2|HF Transformers|
|LibriSpeech|HF Datasets|

## Initial experiment (2/12/2026)
Goal:
- Implement a basic pipeline for audio transcription to gain a basic understanding of what the eventual pipeline will look line.
- To gain an understanding on how Hugging Face can be used to interfaced models and datasets.
- Additionally, create a simple function which will find all relevant utterances that contain keywords.
