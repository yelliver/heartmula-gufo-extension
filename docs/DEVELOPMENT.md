# Development

## Layout

The model graphs (`language_model.cpp`, `codec.cpp`) are written once, on the
operators of `ops.hpp`. `hip/` implements them for the GPU and
`tests/support/cpu_ops.cpp` for the host, so the graphs can be checked without
a GPU.

## Tests

- `heartmula_cpu_test`: the split pattern, the prompt wrapping, the frame
  budget, and the model directory and config checks. Needs no model files.
- `heartmula_tokenizer_test`: token ids and prompt rows against
  `reference/prompt_cases.json`. Set `HEARTMULA_TOKENIZER_DIR` to the
  HeartMuLaGen directory; without it the test exits with 77 (skip).
- `heartmula_hip_ops_test`: every GPU operator against its CPU twin on random
  data. Needs a GPU but no model files, so run it first on a new machine.
- `heartmula_lm_oracle_test`: the language model against an export of the
  official code. Set `HEARTMULA_LM_DIR` to the checkpoint and
  `HEARTMULA_LM_ORACLE_DIR` to the export; for the tiny one these are
  `oracle/tiny_lm/model` and `oracle/tiny_lm`.
- `heartmula_codec_oracle_test`: the codec, stage by stage, against an export
  of the official code (below). Set `HEARTMULA_CODEC_DIR` to the HeartCodec
  directory and `HEARTMULA_CODEC_ORACLE_DIR` to the export. Results are in
  [QUALITY.md](QUALITY.md).

To build and run them, configure gufo with HIP and tests:

```powershell
tools/windows/vs-env.cmd cmake --preset windows-release -DBUILD_TESTING=ON -DGUFO_EXTENSION_DIRS=C:/src/heartmula-gufo-extension
tools/windows/vs-env.cmd cmake --build --preset windows-release --target heartmula_cpu_test heartmula_tokenizer_test heartmula_hip_ops_test heartmula_lm_oracle_test heartmula_codec_oracle_test
ctest --test-dir build/windows-release -R "^heartmula" --output-on-failure
```

On Windows the GPU tests need the HIP runtime DLLs on `PATH`. TheRock stages
them next to `gufo.exe` in the build root while the test exes live in
subdirectories, so `extension.cmake` adds the build root to the three GPU
tests' `PATH` for `ctest`.

On a machine without a GPU, `dev/` builds the first and the
third test with the HIP kernels emulated on the CPU, without any model:

```sh
cmake -S dev -B build/dev -G Ninja -DGUFO_SOURCE_DIR=<gufo checkout>
cmake --build build/dev && ctest --test-dir build/dev
```

## Profiling

Set `HEARTMULA_PROFILE=1` to add the calls and time of every operator to the
job's telemetry. It waits after each operator, so use it for the shares, not for
the total.

## Reference data

Both scripts run the unmodified
[heartlib](https://github.com/HeartMuLa/heartlib) code; install it as its
README describes.

- `reference/generate_prompt_cases.py` writes the tokenizer fixture.
- `reference/run_official.py` records what each stage of the model reads and
  writes: prompt embeddings, hidden states, guided logits, sampled tokens,
  noise, latents and audio. Sampling is random, so the test replays the
  recorded tokens and noise instead of comparing by seed.
- `reference/run_tiny_language_model.py` makes a tiny random checkpoint and
  runs the language model export on it, without the 15.8 GB of weights.

The codec needs only its own 6.6 GB:

```sh
python reference/run_official.py --heartlib <heartlib> --codec <HeartCodec dir> \
    --stages codec --random-codes 400 --out oracle/codec
```
