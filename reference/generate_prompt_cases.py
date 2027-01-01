#!/usr/bin/env python3
"""Write prompt_cases.json: token ids from the official Python path.

`texts` holds the ids Hugging Face `tokenizers` gives each text without its
begin token; `prompts` holds the rows the unmodified
`HeartMuLaGenPipeline.preprocess` builds from tags and lyrics. No weights are
needed, only a heartlib checkout and the released tokenizer directory.

Usage:
  python generate_prompt_cases.py --heartlib <heartlib checkout> \
      --tokenizer <HeartMuLaGen dir> --out reference/prompt_cases.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TEXTS = [
    "",
    " ",
    "a",
    "The sun creeps in across the floor",
    "it's i'm we'll they'd you've don't we're 'tis rock 'n' roll",
    "IT'S I'M WE'LL THEY'D YOU'VE DON'T WE'RE it'\u017f",
    "1 12 123 1234 12345 1234567 3.14159 2027-01-01",
    "a  b   c    d \t e\t\tf",
    "trailing spaces   ",
    "   leading spaces",
    "line\nline\n\nline\n\n\n  indented\r\nwindows\r\n\r\n",
    "\n\n  \n x",
    "wait... what?! (really) -- yes/no; [verse] <tag>piano</tag>",
    "!!!\n\n???\r\n",
    "M\u1ed9t ng\u00e0y m\u1edbi l\u1ea1i \u0111\u1ebfn, n\u1eafng v\u1ec1 tr\u00ean ph\u1ed1",
    # The same words decomposed: Llama 3 does not normalize.
    "Mo\u0323\u0302t nga\u0300y mo\u031b\u0301i",
    "\u6708\u4eae\u4ee3\u8868\u6211\u7684\u5fc3\uff0c\u4f60\u95ee\u6211\u7231\u4f60\u6709\u591a\u6df1\u3002",
    "\u591c\u306b\u99c6\u3051\u308b\u3001\u541b\u306e\u58f0\u304c\u805e\u3053\u3048\u308b",
    "\ubcc4 \ud5e4\ub294 \ubc24, \ub178\ub798\ub97c \ubd80\ub974\uc790",
    "\u064a\u0627 \u0644\u064a\u0644 \u064a\u0627 \u0639\u064a\u0646 \u0661\u0662\u0663\u0664",
    "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e",
    "\u041f\u0435\u0441\u043d\u044f \u043e \u043b\u044e\u0431\u0432\u0438",
    "\U0001f3b5\U0001f3b6 la la \U0001f468\u200d\U0001f469\u200d\U0001f467 \u2764\ufe0f",
    "nbsp\u00a0here\u3000ideographic\u2028separator\u200bzero",
    "\u00bd \u2167 \u00b2 \u0e53\u0e54\u0e55\u0e56",
    "la" * 40 + " " + "o" * 70,
    "\x00\x01\x7f",
]

LYRICS = """[Intro]

[Verse]
Street lights hum above the RAIN
I count the 24 windows of a passing train

[Chorus]
Don't let the morning find us here
We're singing till the skies are clear

[Outro]
"""

PROMPTS = [
    ("piano,happy", LYRICS),
    ("Piano,HAPPY,Wedding,Synthesizer,Romantic", LYRICS.strip()),
    ("<tag>rock,male vocal</tag>", "[Verse]\nOne line"),
    ("<TAG>jazz", "[Verse]\r\nWindows line\r\n"),
    ("instrumental", ""),
    ("", "[verse]\nno tags"),
    # Unicode lowercase: final sigma, dotted capital I, sharp S, titlecase.
    ("\u0394\u0399\u03a3\u039a\u039f\u03a3,\u0130stanbul",
     "\u039f\u0394\u039f\u03a3 \u03a3\u0391\u03a3. STRASSE \u1e9e \u01c5 \u212a"),
    ("v-pop,ballad", "[Verse]\nM\u01afA R\u01a0I \u0110\u00caM NAY\n[Chorus]\nEm \u01a1i"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--heartlib", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    sys.path.insert(0, str(args.heartlib.resolve() / "src"))
    import tokenizers
    import torch
    from heartlib.pipelines.music_generation import (
        HeartMuLaGenConfig, HeartMuLaGenPipeline)

    tokenizer = tokenizers.Tokenizer.from_file(
        str(args.tokenizer / "tokenizer.json"))
    # Lazy loading: the constructor touches no checkpoint.
    pipeline = HeartMuLaGenPipeline(
        heartmula_path="", heartcodec_path="",
        heartmula_device=torch.device("cpu"),
        heartcodec_device=torch.device("cpu"),
        heartmula_dtype=torch.float32, heartcodec_dtype=torch.float32,
        lazy_load=True, muq_mulan=None, text_tokenizer=tokenizer,
        config=HeartMuLaGenConfig.from_file(
            str(args.tokenizer / "gen_config.json")))

    prompts = []
    for tags, lyrics in PROMPTS:
        rows = pipeline.preprocess({"tags": tags, "lyrics": lyrics}, 1.0)
        tokens = rows["tokens"][0]
        assert not tokens[:, :-1].any(), "audio columns must stay empty"
        prompts.append(dict(tags=tags, lyrics=lyrics,
                            style_row=rows["muq_idx"][0],
                            ids=tokens[:, -1].tolist()))
    texts = [dict(text=text, ids=tokenizer.encode(
        text, add_special_tokens=False).ids) for text in TEXTS]

    # One case per line; ASCII, so no editor or checkout changes the bytes.
    def lines(cases):
        return ",\n".join("    " + json.dumps(case) for case in cases)

    args.out.write_text(
        f'{{\n  "tokenizers": "{tokenizers.__version__}",\n'
        f'  "texts": [\n{lines(texts)}\n  ],\n'
        f'  "prompts": [\n{lines(prompts)}\n  ]\n}}\n', encoding="ascii")
    print(f"wrote {args.out}: {len(texts)} texts, {len(prompts)} prompts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
