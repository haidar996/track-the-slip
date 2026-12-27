// KalmanNet training (plan step 4): loss and exact gradient of a mini-batch.  Same equations as run_batch in estimators/knet.py (frozen file, not changed), but launch
// by launch in C++; the derivative is written by hand (backward through time).  Used and checked by knet_cpp.py: loss and gradient against the original torch code.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

constexpr int NI = 14, NH = 32, G3 = 3 * NH, NM = 32, NO = 8;                      // features, hidden size, three gates, head
struct D4 { double v, d[4]; };                                                     // a number with its derivative by the 4 start values of the state
inline D4 con(double x) { return {x, {0, 0, 0, 0}}; }
#define EACH(e) for (int i = 0; i < 4; i++) r.d[i] = e
inline D4 lin(double a, const D4& x, double b) { D4 r; r.v = a * x.v + b; EACH(a * x.d[i]); return r; }                                     // a x + b
inline D4 add(const D4& x, const D4& y, double h) { D4 r; r.v = x.v + y.v * h; EACH(x.d[i] + y.d[i] * h); return r; }                       // x + h y

struct Geo { double L, cx, cy, hx, hy; };

// estimators.knet.propagate_t for one state; returns "bounce"
inline bool propagate(D4* S, double h, double c, double E, const Geo& g) {
    D4 &x = S[0], &y = S[1], &vx = S[2], &vy = S[3]; double sp = std::hypot(vx.v, vy.v);
    if (sp > 0) {
        if (c * h >= sp) vx = vy = con(0.0);
        else {                                                                      // v = v - f v,  f = c h / sp
            double f = c * h / sp, k = 1.0 - f, q = f / (sp * sp); D4 a = vx, b = vy; vx.v = a.v - f * a.v; vy.v = b.v - f * b.v;
            for (int i = 0; i < 4; i++) { double s = q * (a.v * a.d[i] + b.v * b.d[i]); vx.d[i] = k * a.d[i] + a.v * s; vy.d[i] = k * b.d[i] + b.v * s; }
        }
    }
    double xo = x.v, yo = y.v; x = add(x, vx, h); y = add(y, vy, h); double vx0 = vx.v, vy0 = vy.v;
    if (x.v > g.L) { x = lin(-E, x, g.L + E * g.L); vx = lin(-E, vx, 0); } else if (x.v < -g.L) { x = lin(-E, x, -g.L - E * g.L); vx = lin(-E, vx, 0); }
    if (y.v > g.L) { y = lin(-E, y, g.L + E * g.L); vy = lin(-E, vy, 0); } else if (y.v < -g.L) { y = lin(-E, y, -g.L - E * g.L); vy = lin(-E, vy, 0); }
    if (std::fabs(xo - g.cx) < g.hx && std::fabs(yo - g.cy) < g.hy) {               // started inside the box: out through the nearest face
        double px = g.hx - std::fabs(x.v - g.cx), py = g.hy - std::fabs(y.v - g.cy), sx = x.v >= g.cx ? 1 : -1, sy = y.v >= g.cy ? 1 : -1;
        if (px <= py) { x = con(g.cx + sx * g.hx); if (vx.v * sx < 0) vx = lin(-E, vx, 0); } else { y = con(g.cy + sy * g.hy); if (vy.v * sy < 0) vy = lin(-E, vy, 0); }
    } else {                                                                        // path against the box
        double dx = x.v - xo, dy = y.v - yo, inf = std::numeric_limits<double>::infinity(), t1x = -inf, t2x = inf, t1y = -inf, t2y = inf; bool zx = dx == 0, zy = dy == 0;
        if (!zx) { double a = (g.cx - g.hx - xo) / dx, b = (g.cx + g.hx - xo) / dx; t1x = std::min(a, b); t2x = std::max(a, b); }
        if (!zy) { double a = (g.cy - g.hy - yo) / dy, b = (g.cy + g.hy - yo) / dy; t1y = std::min(a, b); t2y = std::max(a, b); }
        bool miss = (zx && std::fabs(xo - g.cx) >= g.hx) || (zy && std::fabs(yo - g.cy) >= g.hy), ay = t1y > t1x && t1y > 0, ax = !ay && t1x > 0;
        if (!miss && std::max(std::max(t1x, t1y), 0.0) < std::min(std::min(t2x, t2y), 1.0) && (ax || ay)) {
            if (ax) { double f = g.cx + (xo >= g.cx ? g.hx : -g.hx); x = lin(-E, x, f + E * f); vx = lin(-E, vx, 0); }
            else { double f = g.cy + (yo >= g.cy ? g.hy : -g.hy); y = lin(-E, y, f + E * f); vy = lin(-E, vy, 0); }
        }
    }
    return vx.v * vx0 < 0 || vy.v * vy0 < 0;
}
inline void unit(D4* S, const double* s) { for (int i = 0; i < 4; i++) { S[i] = con(s[i]); S[i].d[i] = 1.0; } }

// network weights and their gradient, stored by columns
struct Net { double Wi[NI][G3], Wh[NH][G3], bi[G3], bh[G3], W1[NH][NM], b1[NM], W2[NM][NO], b2[NO]; };
struct Up { double f[NI], h[NH], r[NH], z[NH], n[NH], q[NH], hn[NH], a[NM], K[4][2], y[2]; };                  // one measurement update
struct Frame { bool prop, upd, init; double J[4][4]; int u, s; };
struct Score { double Jn[2][4], Jh[2][4], en[2], eh[2]; };
const double SC[NI] = {1 / .05, 1 / .05, 1 / .1, 1 / .1, 1, 1, 1 / .1, 1 / .1, 1, 1, 1 / .05, 1 / .05, 1 / .1, 1};    // 1 / scale of every feature
const double DIV[NI] = {.05, .05, .1, .1, 1, 1, .1, .1, 1, 1, .05, .05, .1, 1}, K0[4][2] = {{.6f, 0}, {0, .6f}, {6, 0}, {0, 6}};       // the original keeps its start gain in single precision

template <int R, int C> inline void mul(double* out, const double (&W)[C][R], const double* x) { for (int j = 0; j < C; j++) { const double* w = W[j]; double a = x[j];
#pragma omp simd
    for (int i = 0; i < R; i++) out[i] += w[i] * a; } }
template <int R, int C> inline void tmul(double* out, const double (&W)[C][R], const double* g) { for (int j = 0; j < C; j++) { const double* w = W[j]; double s = 0;
#pragma omp simd reduction(+ : s)
    for (int i = 0; i < R; i++) s += w[i] * g[i]; out[j] += s; } }
template <int R, int C> inline void outer(double (&W)[C][R], const double* g, const double* x) { for (int j = 0; j < C; j++) { double* w = W[j]; double a = x[j];
#pragma omp simd
    for (int i = 0; i < R; i++) w[i] += g[i] * a; } }

inline void forward(const Net& N, Up& u) {
    double a[G3], b[G3]; std::memcpy(a, N.bi, sizeof a); std::memcpy(b, N.bh, sizeof b); mul<G3, NI>(a, N.Wi, u.f); mul<G3, NH>(b, N.Wh, u.h);
    for (int i = 0; i < NH; i++) { u.r[i] = 1 / (1 + std::exp(-(a[i] + b[i]))); u.z[i] = 1 / (1 + std::exp(-(a[NH + i] + b[NH + i]))); u.q[i] = b[2 * NH + i]; u.n[i] = std::tanh(a[2 * NH + i] + u.q[i] * u.r[i]); u.hn[i] = (u.h[i] - u.n[i]) * u.z[i] + u.n[i]; }
    double m[NM], o[NO]; std::memcpy(m, N.b1, sizeof m); mul<NM, NH>(m, N.W1, u.hn); for (int i = 0; i < NM; i++) u.a[i] = m[i] > 0 ? m[i] : 0; std::memcpy(o, N.b2, sizeof o); mul<NO, NM>(o, N.W2, u.a);
    for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) u.K[i][j] = K0[i][j] + o[2 * i + j];
}
// go: gradient by the 8 outputs, gh: by the new hidden state (in), by the old one (out), gf: by the features
inline void backward(const Net& N, const Up& u, Net& d, const double* go, double* gh, double* gf) {
    double ga[NM] = {}; tmul<NO, NM>(ga, N.W2, go); outer<NO, NM>(d.W2, go, u.a); for (int i = 0; i < NO; i++) d.b2[i] += go[i];
    for (int i = 0; i < NM; i++) { if (!(u.a[i] > 0)) ga[i] = 0; d.b1[i] += ga[i]; } outer<NM, NH>(d.W1, ga, u.hn); tmul<NM, NH>(gh, N.W1, ga);
    double gi[G3], gg[G3], old[NH];
    for (int i = 0; i < NH; i++) {
        double n = gh[i] * (1 - u.z[i]) * (1 - u.n[i] * u.n[i]), z = gh[i] * (u.h[i] - u.n[i]) * u.z[i] * (1 - u.z[i]), r = n * u.q[i] * u.r[i] * (1 - u.r[i]);
        gi[i] = gg[i] = r; gi[NH + i] = gg[NH + i] = z; gi[2 * NH + i] = n; gg[2 * NH + i] = n * u.r[i]; old[i] = gh[i] * u.z[i];
    }
    for (int i = 0; i < G3; i++) { d.bi[i] += gi[i]; d.bh[i] += gg[i]; }
    outer<G3, NI>(d.Wi, gi, u.f); outer<G3, NH>(d.Wh, gg, u.h); tmul<G3, NH>(old, N.Wh, gg); std::memcpy(gh, old, sizeof old); std::memset(gf, 0, NI * sizeof(double)); tmul<G3, NI>(gf, N.Wi, gi);
}

static void read_net(Net& N, const double* const* p) {                              // torch stores weights by rows: weight_ih, weight_hh, bias_ih, bias_hh, head 0 (w, b), head 2 (w, b)
    for (int i = 0; i < G3; i++) { for (int j = 0; j < NI; j++) N.Wi[j][i] = p[0][i * NI + j]; for (int j = 0; j < NH; j++) N.Wh[j][i] = p[1][i * NH + j]; N.bi[i] = p[2][i]; N.bh[i] = p[3][i]; }
    for (int i = 0; i < NM; i++) { for (int j = 0; j < NH; j++) N.W1[j][i] = p[4][i * NH + j]; N.b1[i] = p[5][i]; }
    for (int i = 0; i < NO; i++) { for (int j = 0; j < NM; j++) N.W2[j][i] = p[6][i * NM + j]; N.b2[i] = p[7][i]; }
}
static void write_net(const Net& N, double* const* p) {
    for (int i = 0; i < G3; i++) { for (int j = 0; j < NI; j++) p[0][i * NI + j] = N.Wi[j][i]; for (int j = 0; j < NH; j++) p[1][i * NH + j] = N.Wh[j][i]; p[2][i] = N.bi[i]; p[3][i] = N.bh[i]; }
    for (int i = 0; i < NM; i++) { for (int j = 0; j < NH; j++) p[4][i * NH + j] = N.W1[j][i]; p[5][i] = N.b1[i]; }
    for (int i = 0; i < NO; i++) { for (int j = 0; j < NM; j++) p[6][i * NM + j] = N.W2[j][i]; p[7][i] = N.b2[i]; }
}

extern "C" double knet_batch(int B, int T, const double* t, const double* ta, const double* Z, const unsigned char* V, const unsigned char* ok, const double* target, const double* target_now, const double* const* par,
                             double c, double E, const double* geo, double horizon, int every, double warmup, double max_h, double w_now, double* rms_h, double* rms_n, double* const* grad) {
    static thread_local Net N, d; read_net(N, par); std::memset(&d, 0, sizeof d); Geo g{geo[0], geo[1], geo[2], geo[3], geo[4]}; std::vector<Frame> F(T); std::vector<Up> U; std::vector<Score> Q; int has = 0; double loss_h = 0, loss_n = 0;
    std::vector<int> cnt(B, 0), first(B, T);
    auto scored = [&](int b, int k) { return k % every == 0 && k >= first[b] && t[k] - t[first[b]] >= warmup && ok[b * T + k]; };
    for (int b = 0; b < B; b++) { for (int k = 0; k < T; k++) if (V[b * T + k]) { first[b] = k; break; } if (first[b] < T) for (int k = 0; k < T; k += every) cnt[b] += scored(b, k); has += cnt[b] > 0; }
    for (int b = 0; b < B; b++) {
        rms_h[b] = rms_n[b] = std::nan(""); if (!cnt[b]) continue;
        int end = 0; for (int k = 0; k < T; k += every) if (scored(b, k)) end = k;
        double S[4] = {}, Sp[4] = {}, ds[4] = {}, yp[2] = {}, h[NH] = {}, tv = 0, lx = std::nan(""), ly = lx, sh = 0, sn = 0; bool ready = false; U.clear(); Q.clear();
        for (int k = 0; k <= end; k++) {
            const double* z = Z + 2 * (b * T + k); bool v = V[b * T + k], same = v && z[0] == lx && z[1] == ly, bounce = false; if (v) { lx = z[0]; ly = z[1]; } v = v && !same; Frame& f = F[k]; f.prop = f.upd = f.init = false; f.s = -1;
            if (k > 0 && ready) {
                double dt = t[k] - t[k - 1]; int n = std::max(1, (int)std::ceil(dt / max_h - 1e-9)); D4 X[4]; unit(X, S); for (int i = 0; i < n; i++) bounce |= propagate(X, dt / n, c, E, g);
                f.prop = true; for (int i = 0; i < 4; i++) { S[i] = X[i].v; std::memcpy(f.J[i], X[i].d, sizeof X[i].d); }
            }
            if (v && ready) {
                U.emplace_back(); Up& u = U.back(); f.upd = true; f.u = (int)U.size() - 1; for (int i = 0; i < 2; i++) u.y[i] = z[i] - S[i];
                double x[NI] = {u.y[0], u.y[1], S[0] - Sp[0], S[1] - Sp[1], S[2] - Sp[2], S[3] - Sp[3], ds[0], ds[1], ds[2], ds[3], yp[0], yp[1], t[k] - tv, bounce ? 1.0 : 0.0}; for (int i = 0; i < NI; i++) u.f[i] = x[i] / DIV[i];
                std::memcpy(u.h, h, sizeof h); forward(N, u); std::memcpy(h, u.hn, sizeof h);
                for (int i = 0; i < 4; i++) { double s = S[i] + (u.K[i][0] * u.y[0] + u.K[i][1] * u.y[1]); ds[i] = s - S[i]; S[i] = Sp[i] = s; } yp[0] = u.y[0]; yp[1] = u.y[1]; tv = t[k];
            } else if (v) { f.init = true; ready = true; S[0] = Sp[0] = z[0]; S[1] = Sp[1] = z[1]; S[2] = S[3] = Sp[2] = Sp[3] = 0; tv = t[k]; }
            if (scored(b, k)) {
                Q.emplace_back(); Score& q = Q.back(); f.s = (int)Q.size() - 1; D4 X[4]; unit(X, S); double d0 = ta[k] - t[k];
                auto go = [&](double dt) { if (dt <= 0) return; int n = std::max(1, (int)std::ceil(dt / 0.01)); for (int i = 0; i < n; i++) propagate(X, dt / n, c, E, g); };
                go(d0); for (int i = 0; i < 2; i++) { q.en[i] = X[i].v - target_now[2 * (b * T + k) + i]; std::memcpy(q.Jn[i], X[i].d, sizeof X[i].d); }
                go(horizon); for (int i = 0; i < 2; i++) { q.eh[i] = X[i].v - target[2 * (b * T + k) + i]; std::memcpy(q.Jh[i], X[i].d, sizeof X[i].d); }
                sn += q.en[0] * q.en[0] + q.en[1] * q.en[1]; sh += q.eh[0] * q.eh[0] + q.eh[1] * q.eh[1];
            }
        }
        rms_h[b] = std::sqrt(sh / cnt[b]); rms_n[b] = std::sqrt(sn / cnt[b]); loss_h += rms_h[b]; loss_n += rms_n[b]; if (!grad) continue;
        double wh = 1 / (rms_h[b] * cnt[b] * has), wn = w_now / (rms_n[b] * cnt[b] * has), aS[4] = {}, aP[4] = {}, aD[4] = {}, aY[2] = {}, aH[NH] = {};      // backward through time
        for (int k = end; k >= 0; k--) {
            const Frame& f = F[k];
            if (f.s >= 0) { const Score& q = Q[f.s]; for (int j = 0; j < 4; j++) for (int i = 0; i < 2; i++) aS[j] += wh * q.eh[i] * q.Jh[i][j] + wn * q.en[i] * q.Jn[i][j]; }
            if (f.init) break;                                                      // the first state is the measurement itself
            if (f.upd) {
                const Up& u = U[f.u]; double go[NO], gf[NI], gu[4], gy[2] = {aY[0], aY[1]};
                for (int i = 0; i < 4; i++) { aS[i] += aP[i]; gu[i] = aS[i] + aD[i]; for (int j = 0; j < 2; j++) { go[2 * i + j] = gu[i] * u.y[j]; gy[j] += u.K[i][j] * gu[i]; } }
                backward(N, u, d, go, aH, gf); for (int i = 0; i < NI; i++) gf[i] *= SC[i];
                for (int i = 0; i < 4; i++) { aS[i] += gf[2 + i]; aP[i] = -gf[2 + i]; aD[i] = gf[6 + i]; } for (int j = 0; j < 2; j++) { aS[j] -= gy[j] + gf[j]; aY[j] = gf[10 + j]; }
            }
            if (f.prop) { double a[4] = {}; for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) a[j] += f.J[i][j] * aS[i]; std::memcpy(aS, a, sizeof a); }
        }
    }
    if (grad) write_net(d, grad);
    return loss_h / has + w_now * loss_n / has;
}

// estimators.model.forecast: the state s after dt seconds (used by the catch test, where the planner asks for thousands of forecasts)
extern "C" void knet_forecast(const double* s, double dt, double c, double E, const double* geo, double max_h, double* out) {
    for (int i = 0; i < 4; i++) out[i] = s[i];
    if (dt <= 0) return;
    Geo g{geo[0], geo[1], geo[2], geo[3], geo[4]}; D4 S[4]; unit(S, s); int n = std::max(1, (int)std::ceil(dt / max_h)); double h = dt / n;
    for (int k = 0; k < n; k++) propagate(S, h, c, E, g);
    for (int i = 0; i < 4; i++) out[i] = S[i].v;
}
