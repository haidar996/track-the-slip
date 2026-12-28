"""Test of batches.read with a small local server: limit of the batch, broken line, missing file, unreadable file, restart after a crash."""
import sys, threading, http.server, urllib.parse, json, shutil, tempfile
from pathlib import Path
sys.dont_write_bytecode = True; R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / 'experiments/corner_balls'))
import batches as B, numpy as np, os, glob
T = Path(tempfile.mkdtemp()); B.OUT = T / 'out'; tok = T / 'tok'; tok.write_text('x'); SRC = sorted(glob.glob(str(R / 'outputs/real_ball_2025/20*.npz')))[0]; HITS, mode = {}, {}
class H(http.server.BaseHTTPRequestHandler):
    def log_message(s, *a): pass
    def do_GET(s):
        p = urllib.parse.parse_qs(urllib.parse.urlparse(s.path).query)['p'][0]; HITS[p] = HITS.get(p, 0) + 1; m = mode.get(p, 'ok'); size = 100_000
        if m == '404': s.send_error(404); return
        s.send_response(200); s.send_header('Content-Length', str(size)); s.end_headers(); s.wfile.write(b'x' * (size // 2 if m == 'cut' else size))
srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start(); B.BASE = f'http://127.0.0.1:{srv.server_port}/{{token}}/?'
def fake(src, name, dst):
    n = 0
    while (b := src.read(65536)): n += len(b)
    if 'bad' in name: print(name, 'cannot be read'); return False
    shutil.copy(SRC, dst); return n == 100_000
B.process = fake; P = [('2026 robocup', f'/a/{n}.log.gz', 100_000) for n in ('2026-a', '2026-b', '2026-bad', '2026-cut', '2026-e', '2026-f', '2026-g')]; B.order = lambda: P; B.problem = lambda: None
mode['/a/2026-cut.log.gz'] = 'cut'
print('--- batch of 0.35 MB'); B.read(tok, 0.00035); S = B.load(); assert S['batch']['closed'] and S['batch']['spent'] <= 350_000, S['batch']
print('--- crash inside a file: the open file counts'); S['batch'] |= {'closed': False, 'open': 100_000, 'spent': 0}; B.save(S); B.read(tok, 0.00035); S = B.load(); assert S['batch']['spent'] <= 350_000
mode.clear(); print('--- the rest'); B.read(tok, 1); S = B.load(); done = {k: v.get('damaged', False) for k, v in S['files'].items() if v.get('done')}; print(done); assert len(done) == 7 and done['2026-bad'] and sum(done.values()) == 1, done
assert all(HITS[p] == 1 for p in ('/a/2026-a.log.gz', '/a/2026-b.log.gz')), HITS; assert not list(B.OUT.glob('*.part*'))
for p in P: mode[p[1]] = '404'
shutil.rmtree(B.OUT); print('--- no line'); B.read(tok, 1); S = B.load(); assert not any(v.get('done') for v in S['files'].values()) and sum(HITS.values()) and S['batch']['closed'] is False
shutil.rmtree(T); print('ALL OK')
