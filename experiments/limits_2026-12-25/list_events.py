"""Only names and sizes of the public match files, no match is downloaded. Prints no token."""
import json, sys, time, urllib.parse, urllib.request
t = open(sys.argv[1]).read().strip(); out = {}
def ls(p):
    u = f"https://seafile.tigers-mannheim.de/api/v2.1/share-links/{t}/dirents/?" + urllib.parse.urlencode({"path": p}); time.sleep(0.25)
    with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "curl/8"}), timeout=20) as r: return json.loads(r.read(5_000_000))["dirent_list"]
def walk(p, top, depth):
    for d in ls(p):
        if d["is_dir"]:
            if depth < 4: walk(d["folder_path"], top, depth + 1)
        elif str(d.get("file_name", "")).endswith((".log.gz", ".log")): out.setdefault(top, []).append([d["file_path"], d["size"]])
t0 = time.time()
for y in ("2026", "2025", "2024", "2023", "2022", "2021", "2019", "2018"):
    if time.time() - t0 > 85: print("time limit before", y); break
    try:
        for e in ls(f"/gamelogs/{y}/"):
            if e["is_dir"]: walk(e["folder_path"], f"{y} {e['folder_name']}", 1)
            elif str(e.get("file_name", "")).endswith((".log.gz", ".log")): out.setdefault(f"{y} (top)", []).append([e["file_path"], e["size"]])
    except Exception as x: print(y, "problem:", type(x).__name__, str(x).replace(t, "TOKEN")[:120])
json.dump(out, open(sys.argv[2], "w"))
for k, v in out.items(): s = sorted(x[1] for x in v); print(f"{k:32s} {len(v):4d} files  {sum(s) / 1e9:6.1f} GB   middle {s[len(s) // 2] / 1e6:5.0f} MB")
print(f"{time.time() - t0:.0f} s")
