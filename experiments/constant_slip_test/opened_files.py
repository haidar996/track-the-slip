#!/usr/bin/env python3
"""Is the lock list complete?  Compares every file of the project that a rehearsal really opened (recorded with strace) with the two lists of checksums.
  strace -f -qq -e trace=openat,open -o LOG python3 experiments/constant_slip_test/locked_test.py run dry        (the same for "errors dry")
  python3 experiments/constant_slip_test/opened_files.py LOG [LOG ...]"""
import re, sys
from pathlib import Path
import locked_test as T
logs, REPO = T.ARGV, T.ROOT.parents[2]; seen = set()
for l in logs:
    for m in re.finditer(r'open(?:at)?\((?:AT_FDCWD, )?"([^"]+)", ([A-Z_|]+)[^)]*\)\s+= (\d+)', Path(l).read_text(errors="replace")):
        p = Path(m[1]) if m[1].startswith("/") else T.ROOT / m[1]
        try: p = p.resolve()
        except OSError: continue
        if REPO in p.parents and p.is_file(): seen.add(p)
locked = {(T.ROOT / x).resolve() for x in T.files()} | {(T.ROOT / x.split("  ", 1)[1]).resolve() for x in (T.ROOT / "docs/protocol_v2_files.txt").read_text().splitlines()}
own = [p for p in seen if T.OUT in p.parents or p == T.LOCK]; free = sorted(p for p in seen - locked - set(own)); print(f"{len(seen)} files of the project opened, {len(own)} of them written by the test itself, {len(seen & locked)} in the lists, not in a list: {len(free)}"); [print("  ", p.relative_to(REPO)) for p in free]
