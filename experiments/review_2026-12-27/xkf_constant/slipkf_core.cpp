// EXTENDED COPY (2026-12-25, docs/plan_limits_2026-12-25.md) of slipkf_core.cpp, which is locked and stays unchanged.  Every addition is switched off by the number 0:
//   LAM   share of the bounce after which the ball rolls at once (0 = keeps its spin, 1 = the rolling filter)          KAP  inertia of the ball / (m r^2), 0 = solid ball (0.4)
//   HOP   hop after a wall: the ball goes up with HOP * (vertical speed that the wall friction gives to the spinning ball; rolling filter: 2/7 of the speed towards the wall), EF = share of the vertical speed after a landing;
//         in the air the floor does not act, at a landing its friction acts at once; a camera at a known place sees a ball in the air shifted (Data::cam)               GRIP elastic wall: the contact slip is not stopped but reversed by this share
//   CN    three starts side by side (rolls, half, no spin); CN = common factor of the noise numbers when the pictures decide between them; B0, B1 = log odds of 'rolls' and 'no spin' against 'half'
//   FZ    1 = the belief in the three starts is frozen at the first bounce (no number is learned): around a bounce the pictures judge the bounce, not the spin (found 2026-12-25, limits_results 2g)
//   TB    after a bounce the pictures count less for the choice between the three starts: factor 1 - exp(-(time since the bounce) / TB); the first pictures say more about the bounce than about the spin
//   FG    old evidence is forgotten with this rate (1/s), back to the odds of the start;  SH2, SH3  shares of sliding of the second and third start (0 = the fixed values 0.5 and 1; more than 1 = the ball spins backwards)
//   BV    a fast ball was probably just kicked: the log odds of the third start grow by BV per m/s of the first speed above 2 m/s
//   VB, PB  the bounce gets weaker with the speed v normal to the wall: e = e0 (1 + (v / VB)^2)^(-PB / 2)  (VB = 0: off).  Slow balls keep e0, fast ones follow v^-PB.  For the rolling filter too; beta is then off.
// State 9 = height above the floor (m), state 10 = vertical speed (m/s).  Both are exactly 0 while the ball is on the floor.
// Fast core of the slip-aware Kalman filter and its rolling-only twin.  Used through slipkf.py; the equations are explained there.
// slipkf_jax.py is an independent implementation of the same equations and serves as the check (experiments/step_10a_check_slipkf.py).
//
// All derivatives are exact (forward differentiation).  Dual<B, N> is a number with N derivatives:
//   Jacobian of the motion for the covariance          Dual<P, 9>       (P = double, or Dual<double, NP> while learning)
//   error with respect to the NP learned numbers       Dual<double, NP>
// Built by slipkf.py on first use:  g++ -O3 -march=native -std=c++17 -fopenmp ...
#include <cmath>
#include <cstdint>
#include <type_traits>

enum { SIGMA, Q_, SIG_B, A0, K_, E_WALL, E_ARM, BETA, C_T, MU_S, MU_W, Q_W, SIG_W, S0_, S_M, S_L, Q_MU, S_E, Q_E, LAM, KAP, HOP, GRIP, CN, B0, B1, VB, PB, EF, TB, FG, SH2, SH3, BV, FZ, RHO_N, RHO_T, NTH };      // order of slipkf.SPEC
constexpr double G = 9.81;
constexpr int NX = 11, EVERY = 6;                          // state: x y vx vy wx wy wz l d (w = radius * spin); a forecast every 6th frame

template <class B, int N> struct Dual {
    B v; B d[N];
    Dual() {}
    Dual(double x) : v(x) { for (int i = 0; i < N; i++) d[i] = B(0.0); }
};
inline double val(double x) { return x; }
template <class B, int N> inline double val(const Dual<B, N>& x) { return val(x.v); }

#define TPL template <class B, int N> inline Dual<B, N>
#define DD Dual<B, N>
#define NOTDOUBLE template <class B, int N, class = std::enable_if_t<!std::is_same<B, double>::value>> inline Dual<B, N>
#define EACH(e) for (int i = 0; i < N; i++) r.d[i] = e
TPL operator-(const DD& a) { DD r; r.v = -a.v; EACH(-a.d[i]); return r; }
TPL operator+(const DD& a, const DD& b) { DD r; r.v = a.v + b.v; EACH(a.d[i] + b.d[i]); return r; }
TPL operator-(const DD& a, const DD& b) { DD r; r.v = a.v - b.v; EACH(a.d[i] - b.d[i]); return r; }
TPL operator*(const DD& a, const DD& b) { DD r; r.v = a.v * b.v; EACH(a.d[i] * b.v + a.v * b.d[i]); return r; }
TPL operator/(const DD& a, const DD& b) { DD r; B k = 1.0 / b.v; r.v = a.v * k; EACH((a.d[i] - r.v * b.d[i]) * k); return r; }
// with a number of the base type (a learned number: it does not depend on the state)
TPL operator+(const DD& a, const B& b) { DD r; r.v = a.v + b; EACH(a.d[i]); return r; }
TPL operator-(const DD& a, const B& b) { DD r; r.v = a.v - b; EACH(a.d[i]); return r; }
TPL operator*(const DD& a, const B& b) { DD r; r.v = a.v * b; EACH(a.d[i] * b); return r; }
TPL operator+(const B& b, const DD& a) { return a + b; }
TPL operator-(const B& b, const DD& a) { DD r; r.v = b - a.v; EACH(-a.d[i]); return r; }
TPL operator/(const B& b, const DD& a) { DD r; B k = 1.0 / a.v; r.v = b * k; B m = -(r.v * k); EACH(a.d[i] * m); return r; }
// with a plain constant
NOTDOUBLE operator+(const DD& a, double b) { DD r; r.v = a.v + b; EACH(a.d[i]); return r; }
NOTDOUBLE operator-(const DD& a, double b) { DD r; r.v = a.v - b; EACH(a.d[i]); return r; }
NOTDOUBLE operator*(const DD& a, double b) { DD r; r.v = a.v * b; EACH(a.d[i] * b); return r; }
NOTDOUBLE operator+(double b, const DD& a) { return a + b; }
NOTDOUBLE operator-(double b, const DD& a) { DD r; r.v = b - a.v; EACH(-a.d[i]); return r; }
NOTDOUBLE operator/(double b, const DD& a) { DD r; B k = 1.0 / a.v; r.v = k * b; B m = -(r.v * k); EACH(a.d[i] * m); return r; }
inline double sqrt_(double x) { return std::sqrt(x); }
inline double exp_(double x) { return std::exp(x); }
TPL sqrt_(const DD& a) { DD r; r.v = sqrt_(a.v); B k = 0.5 / r.v; EACH(a.d[i] * k); return r; }
TPL exp_(const DD& a) { DD r; r.v = exp_(a.v); EACH(a.d[i] * r.v); return r; }
inline double log_(double x) { return std::log(x); }
template <int N> inline Dual<double, N> log_(const Dual<double, N>& a) { Dual<double, N> r; r.v = std::log(a.v); for (int i = 0; i < N; i++) r.d[i] = a.d[i] / a.v; return r; }
NOTDOUBLE log_(const DD& a) { DD r; r.v = log_(a.v); B k = 1.0 / a.v; EACH(a.d[i] * k); return r; }
// r += a * b without a temporary, and "is it exactly zero with all derivatives"
inline void addmul(double& r, double a, double b) { r += a * b; }
template <int N> inline void addmul(Dual<double, N>& r, const Dual<double, N>& a, const Dual<double, N>& b) { r.v += a.v * b.v; for (int i = 0; i < N; i++) r.d[i] += a.d[i] * b.v + a.v * b.d[i]; }
inline bool zero(double x) { return x == 0.0; }
template <int N> inline bool zero(const Dual<double, N>& x) { if (x.v != 0.0) return false; double s = 0; for (int i = 0; i < N; i++) s += std::fabs(x.d[i]); return s == 0.0; }

template <class T, class P> inline T lift(const P& p) { if constexpr (std::is_same<T, P>::value) return p; else { T r(0.0); r.v = p; return r; } }
template <class P> inline P inv_inertia(const P* th) { if (val(th[KAP]) > 0) return 1.0 / th[KAP]; return P(2.5); }

static int MODE = 0;       // 0: the extended filter as tested.  1: constant slip after a bounce (rho_n, rho_t, c_t learned; the spin before is not used), hop = learned share of the speed towards the wall as in the rolling filter with hops
struct Geo { double L, cx, cy, hx, hy; bool box; };

// Exact motion on the floor for a time h (no walls): slide until the slip is gone, then roll.  H = double, or T when the time depends on the state (rest of a step after a hop).
template <class T, class P, class H> inline void floor_motion(T* s, const H& h, const P* th, bool slip) {
    T &x = s[0], &y = s[1], &vx = s[2], &vy = s[3]; T t2(h);
    if (slip) {
        P IB = inv_inertia(th), rr = 1.0 / (IB + 1.0);
        T ux = vx - s[5], uy = vy + s[4];
        if (val(ux) * val(ux) + val(uy) * val(uy) > 1e-20) {
            P mg = th[MU_S] * G; T su = sqrt_(ux * ux + uy * uy), t1 = su * (1.0 / (mg * (IB + 1.0)));
            if (!(val(t1) < val(h))) {                    // it slides during the whole step
                T ax = ux / su * mg, ay = uy / su * mg;
                x = x + vx * h - ax * h * h * 0.5; y = y + vy * h - ay * h * h * 0.5; vx = vx - ax * h; vy = vy - ay * h;
                s[4] = s[4] - ay * h * IB; s[5] = s[5] + ax * h * IB; return;
            }
            P hr = rr * 0.5; x = x + (vx - ux * hr) * t1; y = y + (vy - uy * hr) * t1; t2 = t2 - t1;
        }
        vx = vx - ux * rr; vy = vy - uy * rr;             // total impulse until the slip is gone (also carries the derivative while rolling)
    }
    if (val(vx) * val(vx) + val(vy) * val(vy) > 1e-20) {
        T sp = sqrt_(vx * vx + vy * vy), a = exp_(s[7]) * (1.0 + sp * th[K_]), ts = sp / a, t3 = val(t2) <= val(ts) ? t2 : ts, q = a * t3, bx = vx / sp * q, by = vy / sp * q;
        x = x + (vx - bx * 0.5) * t3; y = y + (vy - by * 0.5) * t3; vx = vx - bx; vy = vy - by;
    }
    if (slip) { s[4] = -vy; s[5] = vx; }
}

// The same for a ball that may be in the air: fly, land (the friction of the landing acts at once, like sliding for the time (1 + EF) v / g without moving on), perhaps hop again.
template <class T, class P> inline void free_motion(T* s, double h, const P* th, bool slip) {
    if (!(val(s[9]) > 0 || val(s[10]) > 0)) { floor_motion(s, h, th, slip); return; }
    T rest(h);
    for (int n = 0; n < 4; n++) {
        T vl = sqrt_(s[10] * s[10] + s[9] * (2 * G)), tl = (s[10] + vl) * (1.0 / G);
        if (!(val(tl) < val(rest))) { s[0] = s[0] + s[2] * rest; s[1] = s[1] + s[3] * rest; s[9] = s[9] + s[10] * rest - rest * rest * (0.5 * G); s[10] = s[10] - rest * G; if (val(s[9]) <= 0) s[9] = s[10] = T(0.0); return; }
        s[0] = s[0] + s[2] * tl; s[1] = s[1] + s[3] * tl; rest = rest - tl; T x = s[0], y = s[1], te = vl * ((th[EF] + 1.0) * (1.0 / G)); floor_motion(s, te, th, slip); s[0] = x; s[1] = y; s[9] = T(0.0); s[10] = vl * th[EF];
        if (val(s[10]) < 0.06) break;                     // the next hop would be shorter than 12 ms
    }
    s[9] = s[10] = T(0.0); floor_motion(s, rest, th, slip);
}

// State right after hitting a vertical face.  (mx, my): unit vector from the ball to the face (along x or y).
template <class T, class P> inline void impact(T* s, double mx, double my, const P& e0, const P* th, bool slip) {
    T vn = s[2] * mx + s[3] * my, vt = s[3] * mx - s[2] * my, vp = val(vn) > 0 ? vn : T(0.0), e = s[8] - vp * th[BETA];
    if (val(th[VB]) > 0) { T r = vp * (1.0 / th[VB]); e = e + exp_(log_(r * r + 1.0) * (th[PB] * -0.5)) * e0; } else e = e + e0;
    if (val(e) < 0.05) e = T(0.05); else if (val(e) > 0.99) e = T(0.99);
    if (slip && MODE == 1) {
        vt = vt * th[C_T]; vn = e * vn; T ax = -(vn * mx), ay = -(vn * my), bx = -(vt * my), by = vt * mx; s[2] = ax + bx; s[3] = ay + by;
        T ux = ax * th[RHO_N] + bx * th[RHO_T], uy = ay * th[RHO_N] + by * th[RHO_T]; s[5] = s[2] - ux; s[4] = uy - s[3]; s[6] = T(0.0);
        if (val(th[HOP]) > 0 && val(vp) > 0) s[10] = s[10] + vp * (th[HOP] * (2.0 / 7.0)); return;
    }
    if (slip) {                                           // contact slip along the face and vertical; Coulomb friction, at most what stops the slip (2/7)
        P IB = inv_inertia(th), fm = 1.0 / (IB + 1.0) * (th[GRIP] + 1.0);
        T st = vt + s[6], sz = s[4] * my - s[5] * mx, f = lift<T, P>(fm);
        if (val(st) * val(st) + val(sz) * val(sz) > 1e-20) {
            T ss = sqrt_(st * st + sz * sz), lim = (1.0 + e) * vp * th[MU_W]; if (val(lim) < val(ss) * val(fm)) f = lim / ss;
        }
        T jt = -(f * st), jz = -(f * sz); vt = vt + jt; s[4] = s[4] + jz * IB * my; s[5] = s[5] - jz * IB * mx; s[6] = s[6] + jt * IB;
        if (val(th[HOP]) > 0) { T up = s[10] + jz * th[HOP]; if (val(up) > 0) s[10] = up; }      // the wall friction throws the ball up
    } else { vt = vt * th[C_T]; if (val(th[HOP]) > 0 && val(vp) > 0) s[10] = s[10] + vp * (th[HOP] * (2.0 / 7.0)); }
    vn = e * vn; s[2] = -(vn * mx) - vt * my; s[3] = vt * mx - vn * my;
    if (slip && val(th[LAM]) > 0) { s[4] = s[4] - (s[4] + s[3]) * th[LAM]; s[5] = s[5] + (s[2] - s[5]) * th[LAM]; }      // this share of the spin fits to the new velocity at once
}

// Motion for one time step h (<= ~20 ms), at most one impact per wall axis and one on the box.  Returns true if something was hit.
template <class T, class P> inline bool step(T* s, double h, const P* th, const Geo& g, bool slip) {
    T ox = s[0], oy = s[1]; free_motion(s, h, th, slip); bool hit = false;
    for (int a = 0; a < 2; a++) {
        double sig = val(s[a]) >= 0 ? 1.0 : -1.0;
        if (val(s[a]) * sig - g.L > 0 && val(s[2 + a]) * sig > 0) {
            T tau = (s[a] * sig - g.L) / (s[2 + a] * sig); s[0] = s[0] - s[2] * tau; s[1] = s[1] - s[3] * tau;
            impact(s, a == 0 ? sig : 0.0, a == 1 ? sig : 0.0, th[E_WALL], th, slip); s[0] = s[0] + s[2] * tau; s[1] = s[1] + s[3] * tau; hit = true;
            if (val(s[10]) > 0) { s[9] = s[9] + s[10] * tau - tau * tau * (0.5 * G); s[10] = s[10] - tau * G; if (val(s[9]) <= 0) s[9] = s[10] = T(0.0); }
        }
    }
    if (!g.box) return hit;
    double x = val(s[0]), y = val(s[1]), px = val(ox), py = val(oy);
    if (std::fabs(px - g.cx) < g.hx && std::fabs(py - g.cy) < g.hy) {          // the estimate is inside the box: leave through the nearest face
        double qx = g.hx - std::fabs(x - g.cx), qy = g.hy - std::fabs(y - g.cy); if (!(qx > 0 && qy > 0)) return hit;
        bool ax = qx <= qy; double sx = x >= g.cx ? 1.0 : -1.0, sy = y >= g.cy ? 1.0 : -1.0, mx = ax ? -sx : 0.0, my = ax ? 0.0 : -sy;
        if (val(s[2]) * mx + val(s[3]) * my > 0) { impact(s, mx, my, th[E_ARM], th, slip); hit = true; }
        if (ax) s[0] = T(g.cx + sx * g.hx); else s[1] = T(g.cy + sy * g.hy);
        return hit;
    }
    double dx = x - px, dy = y - py; if (std::fabs(dx) < 1e-12) dx = 1e-12; if (std::fabs(dy) < 1e-12) dy = 1e-12;
    double a1 = (g.cx - g.hx - px) / dx, a2 = (g.cx + g.hx - px) / dx, b1 = (g.cy - g.hy - py) / dy, b2 = (g.cy + g.hy - py) / dy;
    double tx = std::fmin(a1, a2), ty = std::fmin(b1, b2), in = std::fmax(tx, ty), out = std::fmin(std::fmax(a1, a2), std::fmax(b1, b2));
    if (!(in > 0 && in < 1 && in < out)) return hit;
    bool ax = tx >= ty; double sx = px >= g.cx ? 1.0 : -1.0, sy = py >= g.cy ? 1.0 : -1.0;          // enter from outside at the fraction t of the step
    T t = ax ? ((dx > 0 ? g.cx - g.hx : g.cx + g.hx) - ox) / (s[0] - ox) : ((dy > 0 ? g.cy - g.hy : g.cy + g.hy) - oy) / (s[1] - oy);
    T hx = ox + (s[0] - ox) * t, hy = oy + (s[1] - oy) * t, rest = (1.0 - t) * h;
    impact(s, ax ? -sx : 0.0, ax ? 0.0 : -sy, th[E_ARM], th, slip); s[0] = hx + s[2] * rest; s[1] = hy + s[3] * rest; return true;
}

template <class P> inline bool predict(P* S, P (*C)[NX], double dt, const P* th, const Geo& g, bool slip, int nsub) {
    typedef Dual<P, NX> J; double h = dt / nsub; bool any = false;
    for (int k = 0; k < nsub; k++) {
        J s[NX]; for (int i = 0; i < NX; i++) { s[i] = J(0.0); s[i].v = S[i]; s[i].d[i] = P(1.0); }
        bool hit = step(s, h, th, g, slip); any = any || hit; P FC[NX][NX]; int nz[NX][NX], nn[NX];
        for (int i = 0; i < NX; i++) { nn[i] = 0; for (int j = 0; j < NX; j++) if (!zero(s[i].d[j])) nz[i][nn[i]++] = j; }
        for (int i = 0; i < NX; i++) for (int j = 0; j < NX; j++) { P r(0.0); for (int m = 0; m < nn[i]; m++) addmul(r, s[i].d[nz[i][m]], C[nz[i][m]][j]); FC[i][j] = r; }
        for (int i = 0; i < NX; i++) for (int j = i; j < NX; j++) { P r(0.0); for (int m = 0; m < nn[j]; m++) addmul(r, FC[i][nz[j][m]], s[j].d[nz[j][m]]); C[i][j] = r; }
        P q = th[Q_] * h, qw = slip ? th[Q_W] * h : P(0.0), b(0.0), w(0.0);
        if (hit) { P v2 = S[2] * S[2] + S[3] * S[3]; b = th[SIG_B] * th[SIG_B] * v2; if (slip) w = th[SIG_W] * th[SIG_W] * v2; C[8][8] = C[8][8] + th[Q_E]; }
        for (int i = 0; i < 2; i++) { C[i][i] = C[i][i] + q * (h * h / 3); C[i][i + 2] = C[i][i + 2] + q * (h / 2); C[i + 2][i + 2] = C[i + 2][i + 2] + q + b; C[i + 4][i + 4] = C[i + 4][i + 4] + qw + w; }
        C[6][6] = C[6][6] + w; C[7][7] = C[7][7] + th[Q_MU] * h;
        for (int i = 0; i < NX; i++) { S[i] = s[i].v; for (int j = 0; j < i; j++) C[i][j] = C[j][i]; }
    }
    return any;
}

// What a camera at (cam[0], cam[1]), height cam[2] above the ball, sees: x + (x - cam) h / (cam[2] - h).  cam[2] = 0: no camera, the plain position.
template <class P> inline bool in_air(const P* S, const double* cam) { return cam && cam[2] > 0 && val(S[9]) > 0; }
template <class P> inline void look(const P* S, const double* cam, P* x) { x[0] = S[0]; x[1] = S[1]; if (in_air(S, cam)) { P q = S[9] / (cam[2] - S[9]); x[0] = x[0] + (S[0] - cam[0]) * q; x[1] = x[1] + (S[1] - cam[1]) * q; } }

// Innovation (y0, y1) and its covariance (a, b; b, c); F = covariance between the state and the measurement.
template <class P> inline void innovation(const P* S, P (*C)[NX], const double* z, const P& R, const double* cam, P* y, P& a, P& b, P& c, P (*F)[2]) {
    P m[2], d = cam[2] - S[9], g = S[9] / d + 1.0, k = cam[2] / (d * d), hx = (S[0] - cam[0]) * k, hy = (S[1] - cam[1]) * k; look(S, cam, m); y[0] = z[0] - m[0]; y[1] = z[1] - m[1];
    for (int i = 0; i < NX; i++) { F[i][0] = C[i][0] * g + C[i][9] * hx; F[i][1] = C[i][1] * g + C[i][9] * hy; }
    a = F[0][0] * g + F[9][0] * hx + R; b = F[0][1] * g + F[9][1] * hx; c = F[1][1] * g + F[9][1] * hy + R;
}
template <class P> inline void limits(P* S);
template <class P> inline void update_air(P* S, P (*C)[NX], const double* z, const P& R, const double* cam) {
    P y[2], a, b, c, F[NX][2], K[NX][2]; innovation(S, C, z, R, cam, y, a, b, c, F); P k = 1.0 / (a * c - b * b);
    for (int i = 0; i < NX; i++) { K[i][0] = (F[i][0] * c - F[i][1] * b) * k; K[i][1] = (F[i][1] * a - F[i][0] * b) * k; }
    for (int i = 0; i < NX; i++) { S[i] = S[i] + K[i][0] * y[0] + K[i][1] * y[1]; for (int j = i; j < NX; j++) { C[i][j] = C[i][j] - K[i][0] * F[j][0] - K[i][1] * F[j][1]; C[j][i] = C[i][j]; } }
    if (val(S[9]) <= 0) S[9] = P(1e-6); limits(S);
}

template <class P> inline void update(P* S, P (*C)[NX], const double* z, const P& R) {
    P a = C[0][0] + R, b = C[0][1], c = C[1][1] + R, k = 1.0 / (a * c - b * b), K[NX][2], H[2][NX], y0 = z[0] - S[0], y1 = z[1] - S[1];
    for (int i = 0; i < NX; i++) { K[i][0] = (C[i][0] * c - C[i][1] * b) * k; K[i][1] = (C[i][1] * a - C[i][0] * b) * k; H[0][i] = C[0][i]; H[1][i] = C[1][i]; }
    for (int i = 0; i < NX; i++) { S[i] = S[i] + K[i][0] * y0 + K[i][1] * y1; for (int j = i; j < NX; j++) { C[i][j] = C[i][j] - K[i][0] * H[0][j] - K[i][1] * H[1][j]; C[j][i] = C[i][j]; } }
    limits(S);
}
template <class P> inline void limits(P* S) {
    if (val(S[7]) < -4.0) S[7] = P(-4.0); else if (val(S[7]) > 1.5) S[7] = P(1.5);
    if (val(S[8]) < -0.45) S[8] = P(-0.45); else if (val(S[8]) > 0.3) S[8] = P(0.3);
}


// State and covariance from the first two detections; the spin starts as (1 - s_m) of rolling, with spread s0 |v|.
// share: share of sliding instead of the learned s_m (three starts side by side).
template <class P> inline void start(P* S, P (*C)[NX], const double* z1, const double* z2, double dt, const P* th, bool slip, const P* share = nullptr) {
    for (int i = 0; i < NX; i++) { S[i] = P(0.0); for (int j = 0; j < NX; j++) C[i][j] = P(0.0); }
    double v[2] = {(z2[0] - z1[0]) / dt, (z2[1] - z1[1]) / dt}; P R = th[SIGMA] * th[SIGMA], pv = R * (2.0 / (dt * dt)) + 0.0025, c = R * (1.0 / dt);
    S[7] = log_(th[A0]); C[7][7] = th[S_L] * th[S_L]; C[8][8] = th[S_E] * th[S_E];
    for (int i = 0; i < 2; i++) { S[i] = P(z2[i]); S[i + 2] = P(v[i]); C[i][i] = R; C[i][i + 2] = C[i + 2][i] = c; C[i + 2][i + 2] = pv; }
    if (!slip) return;
    P r = 1.0 - (share ? *share : th[S_M]); double sp = std::sqrt(v[0] * v[0] + v[1] * v[1]); P sd = th[S0_] * sp + 0.02; S[4] = -(r * v[1]); S[5] = r * v[0]; C[6][6] = P(0.0025);
    // w = r A v with A = (0 -1; 1 0): row 4 follows -vy, row 5 follows vx
    C[4][3] = C[3][4] = -(r * pv); C[5][2] = C[2][5] = r * pv; C[4][1] = C[1][4] = -(r * c); C[5][0] = C[0][5] = r * c; C[4][4] = C[5][5] = r * r * pv + sd * sd;
}

struct Data { const int *nb, *off, *k2; const double *z12, *dt12, *z; const uint8_t* use; const double* dt; const uint8_t* ok; const double *tg, *tau; int nh; const double* H; const int* nst; const double* cam; };

// One launch: sum of squared forecast errors for every horizon.
template <class P> void launch(int l, const Data& D, const P* th, const Geo& g, bool slip, int nsub, P* e) {
    const int M = slip && val(th[CN]) > 0 ? 3 : 1; P S[3][NX], C[3][NX][NX], lw[3], R = th[SIGMA] * th[SIGMA]; bool on[3] = {true, M > 1, M > 1}; const double* cam = D.cam ? D.cam + 3 * l : nullptr; for (int i = 0; i < D.nh; i++) e[i] = P(0.0);
    lw[0] = M > 1 ? th[B0] : P(0.0); lw[1] = P(0.0); lw[2] = th[B1]; P l0[3]; double since = 1e9; const bool forget = val(th[FG]) > 0, freeze = val(th[FZ]) > 0; bool frozen = false;
    P sh[3] = {P(0.0), val(th[SH2]) > 0 ? th[SH2] : P(0.5), val(th[SH3]) > 0 ? th[SH3] : P(1.0)};
    if (M > 1) { const double* q = D.z12 + 4 * l; lw[2] = lw[2] + th[BV] * (std::hypot(q[2] - q[0], q[3] - q[1]) / D.dt12[l] - 2.0); }
    for (int m = 0; m < 3; m++) l0[m] = lw[m];
    for (int k = 0; k < EVERY * D.nb[l]; k++) {
        int f = D.off[l] + k; if (k < D.k2[l]) continue;
        if (k == D.k2[l]) for (int m = 0; m < M; m++) start(S[m], C[m], D.z12 + 4 * l, D.z12 + 4 * l + 2, D.dt12[l], th, slip, M > 1 ? sh + m : nullptr);
        else {
            bool hit = false; since += D.dt[f]; for (int m = 0; m < M; m++) if (on[m] && predict(S[m], C[m], D.dt[f], th, g, slip, nsub)) hit = true;
            if (hit) { since = 0; frozen = freeze; } P ev(1.0); if (val(th[TB]) > 0) ev = 1.0 - exp_(P(-since) / th[TB]);
            if (M > 1 && forget) { P k = exp_(th[FG] * -D.dt[f]); for (int m = 0; m < M; m++) if (on[m]) lw[m] = l0[m] + (lw[m] - l0[m]) * k; }
            for (int m = 0; m < M; m++) if (on[m]) {
                if (!D.use[f]) continue; const double* z = D.z + 2 * f;
                const bool air = in_air(S[m], cam);
                if (M > 1 && !frozen) { P a = C[m][0][0] + R, b = C[m][0][1], c = C[m][1][1] + R, y0 = z[0] - S[m][0], y1 = z[1] - S[m][1]; if (air) { P y[2], F[NX][2]; innovation(S[m], C[m], z, R, cam, y, a, b, c, F); y0 = y[0]; y1 = y[1]; } P det = a * c - b * b, q = (y0 * y0 * c - y0 * y1 * b * 2.0 + y1 * y1 * a) / det; lw[m] = lw[m] - (q / th[CN] + log_(det)) * 0.5 * ev; }
                if (air) update_air(S[m], C[m], z, R, cam); else update(S[m], C[m], z, R);
            }
            if (M > 1 && D.use[f]) {                      // drop what is impossible (weight below 1/8000), join what is the same
                double top = -1e300; for (int m = 0; m < M; m++) if (on[m] && val(lw[m]) > top) top = val(lw[m]);
                for (int m = 0; m < M; m++) if (on[m] && val(lw[m]) < top - (forget ? 40.0 : 9.0)) on[m] = false;
                for (int m = 0; m < M; m++) for (int n = 0; n < M; n++) if (m != n && on[m] && on[n] && val(lw[m]) >= val(lw[n])) {
                    double dx = 0, dv = 0; for (int i = 0; i < 2; i++) dx = std::fmax(dx, std::fabs(val(S[m][i]) - val(S[n][i]))); for (int i = 2; i < 6; i++) dv = std::fmax(dv, std::fabs(val(S[m][i]) - val(S[n][i]))); dx = std::fmax(dx, std::fabs(val(S[m][9]) - val(S[n][9]))); dv = std::fmax(dv, std::fabs(val(S[m][10]) - val(S[n][10])) * 0.1);
                    if (dx < 1e-4 && dv < 1e-3 && std::fabs(val(S[m][7]) - val(S[n][7])) < 5e-3) { lw[m] = lw[m] + log_(exp_(lw[n] - lw[m]) + 1.0); l0[m] = l0[m] + log_(exp_(l0[n] - l0[m]) + 1.0); on[n] = false; }
                }
            }
        }
        if (k % EVERY) continue;
        int b = f / EVERY, last = -1; for (int i = 0; i < D.nh; i++) if (D.ok[b * D.nh + i]) last = i;
        if (last < 0) continue;
        P X[8][2], sum(0.0); for (int i = 0; i <= last; i++) X[i][0] = X[i][1] = P(0.0);
        double top = -1e300; for (int m = 0; m < M; m++) if (on[m] && val(lw[m]) > top) top = val(lw[m]);
        for (int m = 0; m < M; m++) if (on[m]) {
            P s[NX], w = M > 1 ? exp_(lw[m] - top) : P(1.0); for (int i = 0; i < NX; i++) s[i] = S[m][i]; sum = sum + w;
            for (int i = 0; i <= last; i++) {             // one pass through all horizons, steps of about 10 ms
                double h = (i ? D.H[i] - D.H[i - 1] : D.tau[b] + D.H[0]) / D.nst[i]; for (int q = 0; q < D.nst[i]; q++) step(s, h, th, g, slip);
                P x[2]; look(s, cam, x); X[i][0] = X[i][0] + x[0] * w; X[i][1] = X[i][1] + x[1] * w;
            }
        }
        for (int i = 0; i <= last; i++) if (D.ok[b * D.nh + i]) { const double* q = D.tg + 2 * (b * D.nh + i); P dx = X[i][0] / sum - q[0], dy = X[i][1] / sum - q[1]; e[i] = e[i] + dx * dx + dy * dy; }
    }
}

template <int NP> void batch_grad(int n, const int* ids, const Data& D, const double* th, const Geo& g, bool slip, int nsub, int na, const int* act, double* e, double* de, int threads) {
    typedef Dual<double, NP> P; P t[NTH]; for (int i = 0; i < NTH; i++) t[i] = P(th[i]); for (int i = 0; i < na; i++) t[act[i]].d[i] = 1.0;
    #pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (int q = 0; q < n; q++) { P r[8]; launch(ids[q], D, t, g, slip, nsub, r); for (int i = 0; i < D.nh; i++) e[q * D.nh + i] = r[i].v; for (int i = 0; i < na; i++) de[q * na + i] = r[0].d[i]; }
}

extern "C" {
void slipkf_mode(int m) { MODE = m; }
// e: (n, horizons) sums of squared errors; de: (n, na) derivative of the first horizon's sum with respect to the numbers act[] (NULL: values only)
int slipkf_batch(int n, const int* ids, const int* nb, const int* off, const int* k2, const double* z12, const double* dt12, const double* z, const uint8_t* use, const double* dt, const uint8_t* ok,
                 const double* tg, const double* tau, int nh, const double* H, const int* nst, const double* th, const double* geo, int slip, int nsub, int na, const int* act, double* e, double* de, int threads, const double* cam) {
    Data D{nb, off, k2, z12, dt12, z, use, dt, ok, tg, tau, nh, H, nst, cam}; Geo g{geo[0], geo[1], geo[2], geo[3], geo[4], geo[5] != 0}; if (nh > 8 || na > 28) return 1;
    if (!de) {
        #pragma omp parallel for schedule(dynamic) num_threads(threads)
        for (int q = 0; q < n; q++) launch(ids[q], D, th, g, slip != 0, nsub, e + q * nh);
    }
    else if (na <= 12) batch_grad<12>(n, ids, D, th, g, slip != 0, nsub, na, act, e, de, threads);
    else if (na <= 16) batch_grad<16>(n, ids, D, th, g, slip != 0, nsub, na, act, e, de, threads);
    else if (na <= 20) batch_grad<20>(n, ids, D, th, g, slip != 0, nsub, na, act, e, de, threads);
    else if (na <= 24) batch_grad<24>(n, ids, D, th, g, slip != 0, nsub, na, act, e, de, threads);
    else batch_grad<28>(n, ids, D, th, g, slip != 0, nsub, na, act, e, de, threads);
    return 0;
}
void slipkf_start(const double* z1, const double* z2, double dt, const double* th, int slip, double* S, double* C) { start(S, (double (*)[NX])C, z1, z2, dt, th, slip != 0); }
void slipkf_frame(double* S, double* C, double dt, const double* z, int use, const double* th, const double* geo, int slip, int nsub) {
    Geo g{geo[0], geo[1], geo[2], geo[3], geo[4], geo[5] != 0}; predict(S, (double (*)[NX])C, dt, th, g, slip != 0, nsub); if (use) update(S, (double (*)[NX])C, z, th[SIGMA] * th[SIGMA]); }
void slipkf_frame_cam(double* S, double* C, double dt, const double* z, int use, const double* th, const double* geo, int slip, int nsub, const double* cam) {
    Geo g{geo[0], geo[1], geo[2], geo[3], geo[4], geo[5] != 0}; predict(S, (double (*)[NX])C, dt, th, g, slip != 0, nsub); if (!use) return; double R = th[SIGMA] * th[SIGMA]; if (in_air(S, cam)) update_air(S, (double (*)[NX])C, z, R, cam); else update(S, (double (*)[NX])C, z, R); }
void slipkf_move(double* S, double tau, int n, const double* th, const double* geo, int slip) { Geo g{geo[0], geo[1], geo[2], geo[3], geo[4], geo[5] != 0}; for (int i = 0; i < n; i++) step(S, tau / n, th, g, slip != 0); }
}
