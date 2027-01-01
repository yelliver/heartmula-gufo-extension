# Benchmarks

Measured on Strix Halo (gfx1151, Radeon 8060S) with Windows 11, ROCm 10.1, and
a release build of gufo. [benchmarks.json](benchmarks.json) has the full
results, versions, and hardware details in gufo's `gufo-benchmarks/2` format.

## One song

The request is `POST /v1/audio/music` with the prompt `piano,happy,romantic`,
`[Verse]` lyrics (36 prompt tokens in total), `duration: 240`, and `seed: 42`.
The model ends the song after 34.32 s of audio, or 429 frames.

| Stage | Median of three |
| --- | ---: |
| Prompt | 0.28 s |
| Language model | 21.76 s |
| Audio decoder | 19.70 s |
| **Total** | **41.82 s** |

The total is 1.22 times the song's length, with a standard deviation of 0.02 s.
It is the client's time until the job is finished, polled every 100 ms, after
one discarded warm-up request. The stage times come from the job's telemetry.
All requests returned identical audio.

## Loading and memory

| Measurement | Result |
| --- | ---: |
| Loading, median of three starts | 12.60 s |
| GPU memory after loading | 11,954 MiB |
| GPU memory after the song | 13,444 MiB |

Loading ends when `/ready` returns HTTP 200; the page cache was not dropped
between starts. Memory is what the server reads from `hipMemGetInfo`, which
counts the whole device.

## Reproduce

Build gufo with the extension as described in the [README](../README.md), start
the server, and repeat the request. Other lyrics give a song of another length.
