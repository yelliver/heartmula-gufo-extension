# Accuracy

How the extension compares with the official code. The GPU results are from
Windows 11, gfx1151 (Strix Halo), and ROCm 10.1.

## Tokenizer

`heartmula_tokenizer_test` compares 27 texts and 8 prompts with Hugging Face
`tokenizers` 0.22.1 and with heartlib's `preprocess`: all ids are equal. A
separate run over 24,000 random Unicode strings, 4,000 of them as lyrics, also
gave equal ids.

## GPU operators

`heartmula_hip_ops_test` passes: every GPU operator matches its CPU twin on
random data.

## Language model

`heartmula_lm_oracle_test` replays the recorded tokens of an upstream export,
so the comparison never depends on a random draw.

Tiny random checkpoint (released layout and vocabularies, three backbone and
two decoder layers of width 256), upstream in FP32:

| Stage | CPU operators | GPU (gfx1151) | Limit |
| --- | ---: | ---: | ---: |
| Prompt embeddings | 0 | 0 | 0 |
| Backbone output, both branches | 4.5e-7 | 5.2e-7 | 1e-4 |
| Guided logits, all eight codebooks | 9.3e-7 | 7.5e-7 | 1e-4 |

The released 3B weights against `run_official.py --stages lm` on CPU
(heartlib 4.57.0, torch 2.8.0+cpu, BF16, seed 0, 32 steps, 227 prompt rows),
the extension on the GPU:

| Stage | Relative error | Limit |
| --- | ---: | ---: |
| Prompt embeddings | 0 | 1e-2 |
| Backbone output | 9.5e-3 | 5e-2 |
| Guided logits | 1.1e-2 | 5e-2 |

The limit is wider here because upstream rounds activations to BF16 and this
extension does not.

## HeartCodec

The reference is `reference/run_official.py` with torch 2.8.0 on CPU in FP32,
heartlib's code and the locked weights: 400 random code frames, seed 0. That
is 32 s of audio in two segments, so the context carried between segments and
the crossfade are covered. Each stage reads upstream's recorded inputs; "whole
song" runs from the codes and the recorded noise to the samples.

CPU operators (`tests/support/cpu_ops.cpp`, Apple Accelerate, FP32):

| Stage | Relative error, segment 0 | Segment 1 | Limit |
| --- | ---: | ---: | ---: |
| Conditioning | 6.0e-7 | 6.0e-7 | 1e-5 |
| Estimator, first step | 2.4e-6 | 2.5e-6 | 1e-3 |
| Latents after 10 steps | 1.8e-6 | 2.0e-6 | 1e-2 |
| Waveform | 2.0e-6 | 1.5e-6 | 1e-3 |
| Whole song | 2.0e-6 | | 5e-2 |

GPU (gfx1151), `heartmula_codec_oracle_test`:

| Stage | Relative error, segment 0 | Segment 1 | Limit |
| --- | ---: | ---: | ---: |
| Conditioning | 4.6e-7 | 4.6e-7 | 1e-5 |
| Estimator, first step | 1.8e-6 | 1.8e-6 | 1e-3 |
| Latents after 10 steps | 1.4e-6 | 1.5e-6 | 1e-2 |
| Waveform | 8.7e-7 | 7.9e-7 | 1e-3 |
| Whole song | 8.6e-7 | | 5e-2 |

The GPU and CPU errors are of the same magnitude.

## Songs

The tables above are numerical and do not say how a song sounds. Songs of 14.6 s
and 34.3 s, generated from style tags and lyrics on the GPU, were also checked
by listening. The same request and seed give byte-identical output.
