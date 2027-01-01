# Third-party notices

## HeartMuLa code and weights

- Code: https://github.com/HeartMuLa/heartlib, Apache License 2.0. The prompt
  layout, the model shapes and the oracle export follow it.
- Weights: `HeartMuLa/HeartMuLa-oss-3B-happy-new-year`,
  `HeartMuLa/HeartCodec-oss-20260123` and `HeartMuLa/HeartMuLaGen` on Hugging
  Face, tagged Apache 2.0. They are not part of this repository;
  `gufo model install heartmula-3b` downloads the pinned snapshots.
- `reference/prompt_cases.json` holds token ids that the released
  `tokenizer.json` gives for texts written for this repository.

## Tokenizer

`gufo model install` downloads `tokenizer.json` from `HeartMuLa/HeartMuLaGen`,
which is tagged Apache 2.0. Its vocabulary and merges are those of the Llama 3
tokenizer, which Meta publishes under the Meta Llama 3 Community License. The
file is not part of this repository.

## gufo

The split pattern in `tokenizer.cpp` is adapted from the YuE2 tokenizer of
https://github.com/gufo-org/gufo, and the 12-bit weight format (`packed.hpp`
and the packed kernels in `hip/kernels.hip`) follows its packed rows:

    MIT License

    Copyright (c) 2026 gufo contributors

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
