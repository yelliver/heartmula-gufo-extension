#!/usr/bin/env python3
"""Export language model oracles from a tiny random HeartMuLa.

The checkpoint has the released layout and vocabularies but three backbone and
two decoder layers of width 256, so the port's graph can be checked without
loading the 3B model. Its weights are rounded to BF16 and upstream runs in
FP32, so the port, which stores BF16 and computes in FP32, should agree to
rounding.

Usage:
  python run_tiny_language_model.py --heartlib <checkout> \
      --tokenizer <HeartMuLaGen dir> --out oracle/tiny_lm

It writes the checkpoint to <out>/model and what run_official.py writes to
<out>.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import run_official


def main() -> int:
    parser = argparse.ArgumentParser(description="tiny HeartMuLa oracles")
    parser.add_argument("--heartlib", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--frames", type=int, default=24)
    args = parser.parse_args()

    sys.path.insert(0, str(args.heartlib.resolve() / "src"))
    import heartlib.heartmula.modeling_heartmula as modeling
    import torch
    from heartlib.heartmula.configuration_heartmula import HeartMuLaConfig
    from torchtune.models import llama3_2

    def flavor(layers, heads, kv_heads, max_seq_len):
        return lambda: llama3_2.llama3_2(
            vocab_size=128, num_layers=layers, num_heads=heads,
            num_kv_heads=kv_heads, embed_dim=256, max_seq_len=max_seq_len,
            intermediate_dim=512, attn_dropout=0.0, norm_eps=1e-5,
            rope_base=500_000, scale_factor=32)

    modeling.FLAVORS["tiny-backbone"] = flavor(3, 4, 2, 8192)
    modeling.FLAVORS["tiny-decoder"] = flavor(2, 2, 1, 2048)
    torch.manual_seed(0)
    model = modeling.HeartMuLa(HeartMuLaConfig(
        backbone_flavor="tiny-backbone", decoder_flavor="tiny-decoder"))
    with torch.no_grad():
        # Upstream leaves this parameter uninitialized.
        model.audio_head.normal_(std=0.05)
        for parameter in model.parameters():
            parameter.copy_(parameter.to(torch.bfloat16).float())
    model.save_pretrained(args.out / "model", max_shard_size="100MB")
    del model
    return run_official.main([
        "--heartlib", str(args.heartlib), "--model", str(args.out / "model"),
        "--tokenizer", str(args.tokenizer), "--out", str(args.out),
        "--stages", "lm", "--lm-dtype", "float32",
        "--frames", str(args.frames)])


if __name__ == "__main__":
    raise SystemExit(main())
