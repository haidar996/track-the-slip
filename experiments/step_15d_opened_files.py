#!/usr/bin/env python3
"""Step 8: is the freeze list (step_15c_freeze.py) complete?  strace records every file that a rehearsal of the final test opens; here each of them must be in the list.
  strace -f --seccomp-bpf -qq -e trace=openat,open,creat,execve -e signal=none -o trace.txt bash rehearsal.sh      (rehearsal: every command of docs/protocol_v2.md, section 6, with --name dry)
  python3 experiments/step_15d_opened_files.py trace.txt
Not counted: the system (/usr, /tmp ...), the Python packages, files that the rehearsal itself wrote, and OTHER below with its reasons."""
import os, re, sys
from collections import Counter
from pathlib import Path
root = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(root), str(root / "experiments")]; TRACE, sys.argv = sys.argv[1], sys.argv[:1]
import step_15c_freeze as F
HOME, SYSTEM = str(Path.home()), ("/usr/", "/etc/", "/proc/", "/sys/", "/dev/", "/lib", "/bin", "/tmp/", "/run/", "/var/", "/opt/")
OTHER = {f"{HOME}/.cache/mesa_shader_cache/": "compiled shaders of the graphics driver (its version is in the list of versions)",
         f"{HOME}/.config/pooltool/": "settings of pooltool: opened, but not used for the physics (tested 2026-12-24: with another wall model in this file our launches stay the same)"}


def main():
    listed = {os.path.realpath(p) for p in F.files()}; opened, wrote = Counter(), set()
    for l in open(TRACE, errors="replace"):
        m = re.search(r'(openat|open|creat|execve)\((?:AT_FDCWD, |\d+[^,]*, )?"([^"]+)"(.*)$', l)
        if not m or re.search(r"= -1 ", m[3]) or "O_DIRECTORY" in m[3]: continue
        q = os.path.realpath(m[2] if m[2].startswith("/") else root / m[2])
        if m[1] == "creat" or re.search("O_WRONLY|O_RDWR|O_CREAT", m[3]): wrote.add(q)
        else: c = re.match(r"(.*)/__pycache__/([^/]+?)\.cpython-\d+(\.opt-\d)?\.pyc$", q); opened[f"{c[1]}/{c[2]}.py" if c else q] += 1                     # compiled Python file -> its source
    use = [q for q in opened if not q.startswith(SYSTEM) and "site-packages" not in q and "/.venvs/" not in q and os.path.isfile(q)]; rel = lambda q: os.path.relpath(q, root) if q.startswith(str(root.parents[2])) else q
    own = lambda q: q in wrote or re.search(r"outputs/(raw_60hz_[abcd]|truth_[cd])_dry/", q); rest = [q for q in use if q not in listed and not own(q)]; known = {k: sum(q.startswith(k) for q in rest) for k in OTHER}; bad = sorted(rel(q) for q in rest if not q.startswith(tuple(OTHER)))
    print(f"{len(use)} files opened: {sum(q in listed for q in use)} are in the freeze list ({len(listed)} files), {sum(q not in listed and bool(own(q)) for q in use)} were made by the rehearsal"); [print(f"  {n:3d} x {k}: {OTHER[k]}") for k, n in known.items() if n]
    print(f"  NOT IN THE LIST: {len(bad)}" + "".join(f"\n    {q}" for q in bad)); return bool(bad)


if __name__ == "__main__": sys.exit(main())
