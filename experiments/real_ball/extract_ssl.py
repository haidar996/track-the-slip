"""Read a public RoboCup Small Size League log (untrusted data) and keep only ball positions, robot positions and the field size.
Run with: python3 -I extract_ssl.py match.log.gz out.npz      (format: https://ssl.robocup.org/game-logs/)"""
import sys, gzip, struct, time
from array import array
sys.path.insert(0, "/home/haidar/.local/lib/python3.10/site-packages")                       # -I hides the user packages; this folder is our own, newer than the system one
import numpy as np
from google.protobuf import descriptor_pb2 as dp, descriptor_pool, message_factory
DBL, FLT, I32, STR, MSG, U32 = 1, 2, 5, 9, 11, 13; ONE, REP = 1, 3
SPEC = {  # only the fields we need; everything else is skipped by the parser
    "Ball": [("confidence", 1, FLT), ("area", 2, U32), ("x", 3, FLT), ("y", 4, FLT), ("z", 5, FLT)],
    "Robot": [("robot_id", 2, U32), ("x", 3, FLT), ("y", 4, FLT)],
    "Frame": [("frame_number", 1, U32), ("t_capture", 2, DBL), ("t_sent", 3, DBL), ("camera_id", 4, U32), ("balls", 5, "Ball", REP), ("yellow", 6, "Robot", REP), ("blue", 7, "Robot", REP)],
    "Field": [("length", 1, I32), ("width", 2, I32), ("goal_width", 3, I32), ("goal_depth", 4, I32), ("boundary", 5, I32), ("ball_radius", 14, FLT), ("robot_radius", 15, FLT), ("boundary_goal_line", 16, I32)],
    "TwoPhase": [("acc_slide", 1, DBL), ("acc_roll", 2, DBL), ("k_switch", 3, DBL)],
    "Models": [("straight", 1, "TwoPhase")],
    "Calib": [("camera_id", 1, U32), ("x", 13, FLT), ("y", 14, FLT), ("z", 15, FLT), ("w", 16, U32), ("h", 17, U32)],
    "Geometry": [("field", 1, "Field"), ("calib", 2, "Calib", REP), ("models", 3, "Models")],
    "Wrapper": [("detection", 1, "Frame"), ("geometry", 2, "Geometry")],
    "V3": [("x", 1, FLT), ("y", 2, FLT), ("z", 3, FLT)],
    "TBall": [("pos", 1, "V3"), ("vel", 2, "V3"), ("visibility", 3, FLT)],
    "TRobot": [("pos", 2, "V3")],
    "TFrame": [("frame_number", 1, U32), ("timestamp", 2, DBL), ("balls", 3, "TBall", REP), ("robots", 4, "TRobot", REP)],
    "TWrapper": [("source", 2, STR), ("frame", 3, "TFrame")],
}


def classes():
    f = dp.FileDescriptorProto(name="ssl_min.proto", package="m", syntax="proto2")
    for name, fields in SPEC.items():
        m = f.message_type.add(name=name)
        for n, k, t, *rep in fields:
            g = m.field.add(name=n, number=k, label=REP if rep else ONE, type=MSG if isinstance(t, str) else t)
            if isinstance(t, str): g.type_name = f".m.{t}"
    pool = descriptor_pool.DescriptorPool(); pool.Add(f) if hasattr(pool, "Add") else pool.AddSerializedFile(f.SerializeToString())
    return {n: message_factory.GetMessageClass(pool.FindMessageTypeByName(f"m.{n}")) for n in SPEC}


def read_log(src, limit=0):
    """src: path of a packed log, or an open file (for example a running download). Returns the rows of balls, robots and tracked balls, and a dict with the facts."""
    C = classes(); W, T = C["Wrapper"], C["TWrapper"]; t0 = time.time(); balls, robots, tball = array("d"), array("d"), array("d"); count, src_count, geo, frames, bad, total, whole = {}, {}, None, {}, 0, 0, True
    with gzip.open(src, "rb") as f:
        assert f.read(12) == b"SSL_LOG_FILE", "not a RoboCup log"; version = struct.unpack(">i", f.read(4))[0]
        while True:
            try: h = f.read(16); total += 1
            except EOFError: whole = False; break                                              # the download stopped too early
            if len(h) < 16 or total == limit: break
            ts, kind, size = struct.unpack(">qii", h)
            if not 0 <= size < 200_000_000: print("strange message size, stop", kind, size); whole = False; break
            if kind == 6:                                                                      # table of contents at the end of a log: 8 bytes per message, not needed
                while size > 0 and (d := f.read(min(size, 1 << 20))): size -= len(d)
                count[kind] = count.get(kind, 0) + 1; continue
            try: d = f.read(size); count[kind] = count.get(kind, 0) + 1
            except EOFError: whole = False; break
            if len(d) < size: break
            try:
                if kind == 4:
                    w = W.FromString(d)
                    if w.HasField("detection"):
                        q = w.detection; c = q.camera_id; frames[c] = frames.get(c, 0) + 1
                        for b in q.balls: balls.extend((q.t_capture, c, b.x, b.y, b.confidence, b.area, q.frame_number))
                        if frames[c] % 4 == 0:
                            for team, R in ((0, q.yellow), (1, q.blue)):
                                for r in R: robots.extend((q.t_capture, c, r.x, r.y, 16 * team + r.robot_id))
                    if w.HasField("geometry"):
                        geo = w.geometry
                        for k in geo.calib: CAL[k.camera_id] = tuple(round(v) for v in (k.x, k.y, k.z, k.w, k.h))
                elif kind == 5:
                    i = 2 + d[1]; s = d[i + 2:i + 2 + d[i + 1]].decode("utf8", "replace") if d[i] == 0x12 else "?"; n = src_count[s] = src_count.get(s, 0) + 1   # cheap look at the name of the program
                    if "TIGERs" not in s and n % 8: continue                                                       # the second program is only needed as a control
                    w = T.FromString(d)
                    if len(w.frame.balls): b = w.frame.balls[0]; p, v = b.pos, b.vel; tball.extend((w.frame.timestamp, hash_id(s), p.x, p.y, p.z, v.x, v.y, v.z))
            except Exception as e: bad += 1
    g = geo.field if geo is not None else None
    info = dict(version=version, whole=whole, messages=str(count), cameras=str(frames), camera_xyz_and_pixels=str(CAL),trackers=str({s: (hash_id(s), n) for s, n in src_count.items()}), unreadable=bad)
    if g is not None: info |= dict(length=g.length, width=g.width, boundary=g.boundary, boundary_goal_line=g.boundary_goal_line, goal_width=g.goal_width, goal_depth=g.goal_depth, ball_radius=g.ball_radius, robot_radius=g.robot_radius)
    if geo is not None and geo.HasField("models"): m = geo.models.straight; info |= dict(acc_slide=m.acc_slide, acc_roll=m.acc_roll, k_switch=m.k_switch)
    B, R, K = (np.frombuffer(a, float).reshape(-1, n) for a, n in ((balls, 7), (robots, 5), (tball, 8)))
    return B, R, K, info


def main(src, dst, limit="0"):
    t0 = time.time(); B, R, K, info = read_log(src, int(limit)); np.savez(dst, balls=B, robots=R, tball=K, info=np.array(list(map(str, info.items()))))
    print(f"{time.time() - t0:.0f} s"); [print("  ", k, v) for k, v in info.items()]; print("   balls", len(B), "robots", len(R), "tracked balls", len(K), f"   time covered {np.ptp(B[:, 0]):.0f} s" if len(B) else "")


IDS, CAL = {}, {}
def hash_id(s): return IDS.setdefault(s, len(IDS))


if __name__ == "__main__": main(*sys.argv[1:4])
