#!/usr/bin/env python3
"""Export the HeartMuLa oracles from the official Python path.

Runs the unmodified heartlib code and records what each stage reads and
writes, so the port can be staged against it piece by piece. Sampling and
noise are random, so nothing here compares by seed: the port replays the
recorded tokens and noise and compares the numbers in between.

  prompt.json            tags, lyrics, the text ids and the style row
  lm_prompt_embeds.npy   [branch, rows, 3072] backbone input of the prompt
  lm_hidden.npy          [step, branch, 3072] backbone output, last row
  lm_logits.npy          [step, codebook, 8197] guided logits, before top-k
  lm_tokens.npy          [step, codebook] what upstream sampled from them
  codes.npy              [codebook, frame] the song, without the end step
  codec_codes.npy        [codebook, frame] the codes the codec decoded
  codec_segment<i>_*.npy mu, noise, context, latents, wave of each segment
  codec_segment<i>_estimator_{input,output}.npy
                         the first Euler step, [branch, latent frame, dim]
  codec_audio.npy        [channel, sample] the assembled 48 kHz song
  meta.json              versions, settings, and each segment's context length

Branch 0 of the language model is conditional and branch 1 unconditional; the
codec's estimator has them the other way round. All arrays are float32.

Usage:
  python run_official.py --heartlib <checkout> --model <HeartMuLa-oss-3B dir> \
      --codec <HeartCodec dir> --tokenizer <HeartMuLaGen dir> --out <dir>

The codec alone needs neither the language model nor a prompt:
  python run_official.py --heartlib <checkout> --codec <HeartCodec dir> \
      --stages codec --random-codes 400 --out <dir>
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch

STAGES = ("lm", "codec")


def save(path: Path, tensor: torch.Tensor) -> None:
    array = tensor.detach().cpu()
    np.save(path, (array.float() if array.is_floating_point()
                   else array.to(torch.int32)).numpy())


def run_language_model(args, meta) -> torch.Tensor:
    import heartlib.heartmula.modeling_heartmula as modeling
    from heartlib.pipelines.music_generation import (
        HeartMuLaGenConfig, HeartMuLaGenPipeline)
    from tokenizers import Tokenizer

    dtype = getattr(torch, args.lm_dtype)
    device = torch.device(args.device)
    pipeline = HeartMuLaGenPipeline(
        heartmula_path=str(args.model), heartcodec_path="",
        heartmula_device=device, heartcodec_device=device,
        heartmula_dtype=dtype, heartcodec_dtype=torch.float32,
        lazy_load=True, muq_mulan=None,
        text_tokenizer=Tokenizer.from_file(
            str(args.tokenizer / "tokenizer.json")),
        config=HeartMuLaGenConfig.from_file(
            str(args.tokenizer / "gen_config.json")))
    # Loaded here, so the pipeline neither compiles nor unloads the model.
    model, info = modeling.HeartMuLa.from_pretrained(
        str(args.model), device_map=device, dtype=dtype,
        output_loading_info=True)
    if any(info[key] for key in ("missing_keys", "unexpected_keys",
                                 "mismatched_keys")):
        raise SystemExit(f"the checkpoint does not match upstream: {info}")
    pipeline._mula = model.eval()
    pipeline.lazy_load = False

    tags = args.tags.read_text(encoding="utf-8")
    lyrics = args.lyrics.read_text(encoding="utf-8")
    inputs = pipeline.preprocess(dict(tags=tags, lyrics=lyrics),
                                 args.cfg_scale)
    (args.out / "prompt.json").write_text(json.dumps(dict(
        tags=tags, lyrics=lyrics, style_row=inputs["muq_idx"][0],
        ids=inputs["tokens"][0, :, -1].tolist()), indent=1) + "\n")

    embeds, hidden, logits, tokens = [], [], [], []

    def on_input(_module, positional):
        if not embeds:
            embeds.append(positional[0].detach().float().cpu())

    def on_output(_module, _positional, output):
        hidden.append(output[:, -1].detach().float().cpu())

    official_sample = modeling.sample_topk

    def recording_sample(guided, topk, temperature):
        sample = official_sample(guided, topk, temperature)
        logits.append(guided[0].detach().float().cpu())
        tokens.append(int(sample[0, 0]))
        return sample

    hooks = [model.backbone.register_forward_pre_hook(on_input),
             model.backbone.register_forward_hook(on_output)]
    modeling.sample_topk = recording_sample
    try:
        torch.manual_seed(args.seed)
        with torch.inference_mode():
            # Upstream draws one frame from the prompt and then this many.
            codes = pipeline._forward(
                inputs, max_audio_length_ms=(args.frames - 1) * 80,
                temperature=args.temperature, topk=args.topk,
                cfg_scale=args.cfg_scale)["frames"]
    finally:
        modeling.sample_topk = official_sample
        for hook in hooks:
            hook.remove()

    codebooks = model.config.audio_num_codebooks
    save(args.out / "lm_prompt_embeds.npy", embeds[0])
    save(args.out / "lm_hidden.npy", torch.stack(hidden))
    save(args.out / "lm_logits.npy",
         torch.stack(logits).view(-1, codebooks, logits[0].numel()))
    save(args.out / "lm_tokens.npy", torch.tensor(tokens).view(-1, codebooks))
    save(args.out / "codes.npy", codes)
    meta["lm"] = dict(
        dtype=args.lm_dtype, seed=args.seed, cfg_scale=args.cfg_scale,
        topk=args.topk, temperature=args.temperature,
        prompt_rows=inputs["tokens"].shape[1], steps=len(hidden),
        frames=codes.shape[-1], ended=len(hidden) > codes.shape[-1])
    return codes.cpu()


def codec_codes(args, codes, config) -> torch.Tensor:
    if args.random_codes:
        generator = torch.Generator().manual_seed(args.seed)
        return torch.randint(config.codebook_size,
                             (config.num_quantizers, args.random_codes),
                             generator=generator)
    if codes is None:
        path = args.codes or args.out / "codes.npy"
        if not path.is_file():
            raise SystemExit(f"{path} not found: run the lm stage first, or "
                             "pass --codes or --random-codes")
        codes = torch.from_numpy(np.load(path))
    return codes.long()


def run_codec(args, codes, meta) -> None:
    from heartlib.heartcodec.modeling_heartcodec import HeartCodec

    device = torch.device(args.device)
    # FP32, as upstream recommends for the codec.
    codec, info = HeartCodec.from_pretrained(
        str(args.codec), device_map=device, dtype=torch.float32,
        output_loading_info=True)
    if any(info[key] for key in ("missing_keys", "unexpected_keys",
                                 "mismatched_keys")):
        raise SystemExit(f"the checkpoint does not match upstream: {info}")
    codec.eval()
    codes = codec_codes(args, codes, codec.config)
    save(args.out / "codec_codes.npy", codes)

    flow = codec.flow_matching
    scalar = codec.scalar_model
    segments, waves = [], 0
    first_step = False

    def write(index, name, tensor):
        save(args.out / f"codec_segment{index}_{name}.npy", tensor)

    official_solve = flow.solve_euler

    def recording_solve(x, incontext_x, incontext_length, t_span, mu,
                        guidance_scale):
        nonlocal first_step
        index = len(segments)
        # Written before the solver runs: it overwrites `x` in place.
        write(index, "noise", x[0])
        write(index, "context", incontext_x[0])
        write(index, "mu", mu[0])
        segments.append(dict(context_length=int(incontext_length),
                             steps=len(t_span) - 1,
                             guidance_scale=guidance_scale))
        first_step = True
        latents = official_solve(x, incontext_x, incontext_length, t_span, mu,
                                 guidance_scale)
        # Before the caller restores the context frames.
        write(index, "latents", latents[0])
        return latents

    def on_estimator(_module, positional, output):
        nonlocal first_step
        if first_step:
            first_step = False
            write(len(segments) - 1, "estimator_input", positional[0])
            write(len(segments) - 1, "estimator_output", output)

    official_decode = scalar.decode

    def recording_decode(latent):
        nonlocal waves
        wave = official_decode(latent)
        write(waves, "wave", wave.squeeze(1))
        waves += 1
        return wave

    flow.solve_euler = recording_solve
    scalar.decode = recording_decode
    hook = flow.estimator.register_forward_hook(on_estimator)
    try:
        torch.manual_seed(args.seed)
        audio = codec.detokenize(codes, disable_progress=True)
    finally:
        del flow.solve_euler, scalar.decode
        hook.remove()
    save(args.out / "codec_audio.npy", audio)
    meta["codec"] = dict(seed=args.seed, frames=codes.shape[-1],
                         random_codes=bool(args.random_codes),
                         samples=audio.shape[-1], segments=segments)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="HeartMuLa oracle export")
    parser.add_argument("--heartlib", required=True, type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--codec", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--stages", nargs="+", choices=STAGES,
                        default=list(STAGES))
    parser.add_argument("--tags", type=Path,
                        help="default: heartlib's assets/tags.txt")
    parser.add_argument("--lyrics", type=Path,
                        help="default: heartlib's assets/lyrics.txt")
    parser.add_argument("--frames", type=int, default=32,
                        help="audio frames to generate, 12.5 per second")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--codes", type=Path,
                        help="codec stage: codes to decode instead of the "
                             "language model's")
    source.add_argument("--random-codes", type=int, default=0, metavar="N",
                        help="codec stage: decode N random frames; more than "
                             "372 make a second segment with context")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--lm-dtype", default="bfloat16",
                        choices=("bfloat16", "float32"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cfg-scale", type=float, default=1.5)
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args(argv)

    needed = [name for stage, names in (("lm", ("model", "tokenizer")),
                                        ("codec", ("codec",)))
              if stage in args.stages for name in names]
    for name in needed:
        path = getattr(args, name)
        if path is None or not path.is_dir():
            parser.error(f"--{name} must name a directory")
    if args.frames < 1:
        parser.error("--frames must be positive")
    if args.cfg_scale <= 1.0:
        parser.error("--cfg-scale must be above 1: both branches are recorded")
    assets = args.heartlib / "assets"
    args.tags = args.tags or assets / "tags.txt"
    args.lyrics = args.lyrics or assets / "lyrics.txt"
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.heartlib.resolve() / "src"))

    import transformers
    # A codec-only run keeps the language model's half of an earlier export.
    meta_path = args.out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    meta.update(torch=torch.__version__, transformers=transformers.__version__,
                python=platform.python_version(), device=args.device)
    codes = None
    if "lm" in args.stages:
        codes = run_language_model(args, meta)
        gc.collect()
    if "codec" in args.stages:
        run_codec(args, None if args.codes else codes, meta)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {', '.join(args.stages)} oracles to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
