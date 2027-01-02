# HeartMuLa for gufo

A source extension for [gufo](https://github.com/gufo-org/gufo) that turns style
tags and lyrics into a complete song with vocals in 48 kHz stereo. It runs
[HeartMuLa 3B](https://huggingface.co/HeartMuLa/HeartMuLa-oss-3B-happy-new-year)
and the [HeartCodec](https://huggingface.co/HeartMuLa/HeartCodec-oss-20260123)
decoder on AMD Strix Halo.

## Requirements

- AMD Strix Halo (gfx1151) with Windows 11. Tested with ROCm 10.1.
- About 14 GiB of free GPU memory, enough for the longest song.
- 22.4 GB of disk space for the model files.
- gufo 0.46.0 or newer, built from source as its `BUILD-WINDOWS.md` describes.
  Its audio generation API is experimental and may change in any release.

## Install

From the gufo checkout, in the build environment that `vs-env.cmd` sets up:

```powershell
tools/windows/vs-env.cmd gufo extension install heartmula
```

Without that environment the install stops while configuring, because it does not
find the Windows resource compiler (`rc.exe`).

To build the extension into `gufo.exe` instead, use the path of this repository:

```powershell
python tools/windows/check_extension_packages.py --extension-dir C:/src/heartmula-gufo-extension
tools/windows/vs-env.cmd cmake --preset windows-release -DGUFO_EXTENSION_DIRS=C:/src/heartmula-gufo-extension
tools/windows/vs-env.cmd cmake --build --preset windows-release --target gufo
```

## Use

```sh
gufo model install heartmula-3b
gufo serve audio-generation --model heartmula-3b
curl -s http://127.0.0.1:8080/v1/audio/music -H "Prefer: wait" \
  -H "Content-Type: application/json" -o song.wav \
  -d '{"model":"heartmula-3b","prompt":"piano,happy,romantic","lyrics":"[Verse]\nMorning light across the floor","duration":60}'
```

| Field | Meaning |
| --- | --- |
| `prompt` | Comma-separated style tags, such as `piano,happy,romantic`; required |
| `lyrics` | Lyrics with `[Verse]`, `[Chorus]`, and similar lines; may be empty |
| `duration` | The longest song, at most 240 s (the default); the model may end it earlier |
| `guidance` | Guidance of the language model, 1 to 20, default 1.5 |
| `steps` | Steps of the codec, 1 to 100, default 10 |
| `seed` | Default 0; not comparable with the official program's seeds |
| `gufo.top_k`, `gufo.temperature` | Sampling, default 50 and 1.0 |

To use files you already have, pass a directory laid out like the official `ckpt`,
or its `HeartMuLa-oss-3B`, as `--model`. Name other places with
`--heartcodec-model` and `--heartmula-tokenizer`.

## Performance

A 34.3 s song on Strix Halo (Radeon 8060S), the median of three runs:

| Stage | Time |
| --- | ---: |
| Prompt | 0.3 s |
| Language model | 21.8 s |
| Audio decoder | 19.7 s |
| **Total** | **41.8 s** |

That is about 1.2 times the song's length. Loading the model takes 12.6 s. See
[docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the method and memory use.

## Accuracy

Each part, run on the GPU, is compared with the official code:

| Part | Result |
| --- | --- |
| Prompts, token IDs | Identical |
| Language model | Relative error of about 1e-2; the official code rounds to BF16 |
| Audio decoder, in FP32 | Relative error within 2e-6 |

Songs are made with the same numerics. The language model's weights are packed
to 12 bits without loss. The same request and seed give the same audio. See
[docs/QUALITY.md](docs/QUALITY.md) for details.

## Limitations

- The songs were checked by listening only, without a formal quality evaluation.
- Testing covered songs of up to 34 s. The API accepts up to 240 s, but longer
  songs have not been tested.
- The model card names Chinese, English, Japanese, Korean, and Spanish. Listen
  before relying on the result in another language.

## Differences from the official program

- The language model's activations stay in FP32; the official program rounds them
  to BF16. The weights have the same precision in both: BF16 in the language
  model and FP32 in the audio decoder.
- Audio token 8192, which is neither a code nor an end token, is never drawn.
- Guidance below 1 is refused.
- A literal special token in the tags or lyrics, such as `<|end_of_text|>`, is
  plain text here. The official program turns it into the special token.

## Development

See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) for tests, profiling, and
reference data.

## License

Apache 2.0, like the HeartMuLa code and weights. See `LICENSE` and
`THIRD_PARTY_NOTICES.md`.
