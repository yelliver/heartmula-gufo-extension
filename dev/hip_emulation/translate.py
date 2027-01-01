#!/usr/bin/env python3
"""Turn `Kernel<<<grid>>>(arguments);` into calls the CPU emulation runs."""

import re
import sys

source = open(sys.argv[1], encoding="utf-8").read()
source, launches = re.subn(
    r"(\w+(?:<\d+>)?)<<<(.*?)>>>\((.*?)\);",
    r"hip_emulation::Launch(\2, [&] { \1(\3); });",
    source,
    flags=re.S,
)
source = source.replace("extern __shared__ float shared[];", "float* shared = hip_emulation::dynamic_shared;")
if not launches or "<<<" in source:
    sys.exit("a kernel launch was not translated")
open(sys.argv[2], "w", encoding="utf-8").write(source)
