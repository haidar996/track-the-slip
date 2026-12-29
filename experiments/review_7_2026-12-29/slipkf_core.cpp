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

enum { SIGMA, Q_, SIG_B, A0, K_, E_WALL, E_ARM, BETA, C_T, MU_S, MU_W, Q_W, SIG_W, S0_, S_M, S_L, Q_MU, S_E, Q_E, RHO_N, RHO_T, SIG_P, NTH };      // order of slipkf.SPEC
constexpr double G = 9.81;
static int PLACE = 2;                                     // review 7: sig_p acts 1: only perpendicular to the face that was hit, times (1 + e): place of the wall not exact (Payne et al. 2022);  2: in both directions
static int MODE = 0;                                      // 0: our filter.  1: constant slip after a bounce (rho_n, rho_t, c_t learned, the spin before is not used).  2: before every bounce the ball is taken to roll, then our law
constexpr int NX = 9, EVERY = 6;                          // state: x y vx vy wx wy wz l d (w = radius * spin); a forecast every 6th frame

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
// r += a * b without a temporary, and "is it exactly zero with all derivatives"
inline void addmul(double& r, double a, double b) { r += a * b; }
template <int N> inline void addmul(Dual<double, N>& r, const Dual<double, N>& a, const Dual<double, N>& b) { r.v += a.v * b.v; for (int i = 0; i < N; i++) r.d[i] += a.d[i] * b.v + a.v * b.d[i]; }
inline bool zero(double x) { return x == 0.0; }
template <int N> inline bool zero(const Dual<double, N>& x) { if (x.v != 0.0) return false; double s = 0; for (int i = 0; i < N; i++) s += std::fabs(x.d[i]); return s == 0.0; }

struct Geo { double L, cx, cy, hx, hy; bool box; };

// Exact motion on the floor for a time h (no walls): slide until the slip is gone, then roll.
template <class T, class P> inline void free_motion(T* s, double h, const P* th, bool slip) {
    T &x = s[0], &y = s[1], &vx = s[2], &vy = s[3]; T t2(h);
    if (slip) {
        T ux = vx - s[5], uy = vy + s[4];
        if (val(ux) * val(ux) + val(uy) * val(uy) > 1e-20) {
            P mg = th[MU_S] * G; T su = sqrt_(ux * ux + uy * uy), t1 = su * (1.0 / (mg * 3.5));
            if (!(val(t1) < h)) {                         // it slides during the whole step
                T ax = ux / su * mg, ay = uy / su * mg;
                x = x + vx * h - ax * (0.5 * h * h); y = y + vy * h - ay * (0.5 * h * h); vx = vx - ax * h; vy = vy - ay * h;
                s[4] = s[4] - ay * (2.5 * h); s[5] = s[5] + ax * (2.5 * h); return;
            }
            x = x + (vx - ux * (1.0 / 7.0)) * t1; y = y + (vy - uy * (1.0 / 7.0)) * t1; t2 = h - t1;
        }
        vx = vx - ux * (1.0 / 3.5); vy = vy - uy * (1.0 / 3.5);       // total impulse until the slip is gone (also carries the derivative while rolling)
    }
    if (val(vx) * val(vx) + val(vy) * val(vy) > 1e-20) {
        T sp = sqrt_(vx * vx + vy * vy), a = exp_(s[7]) * (1.0 + sp * th[K_]), ts = sp / a, t3 = val(t2) <= val(ts) ? t2 : ts, q = a * t3, bx = vx / sp * q, by = vy / sp * q;
        x = x + (vx - bx * 0.5) * t3; y = y + (vy - by * 0.5) * t3; vx = vx - bx; vy = vy - by;
    }
    if (slip) { s[4] = -vy; s[5] = vx; }
}

// State right after hitting a vertical face.  (mx, my): unit vector from the ball to the face (along x or y).
template <class T, class P> inline void impact(T* s, double mx, double my, const P& e0, const P* th, bool slip) {
    T vn = s[2] * mx + s[3] * my, vt = s[3] * mx - s[2] * my, vp = val(vn) > 0 ? vn : T(0.0), e = s[8] - vp * th[BETA] + e0;
    if (val(e) < 0.05) e = T(0.05); else if (val(e) > 0.99) e = T(0.99);
    if (slip && MODE == 1) {
        vt = vt * th[C_T]; vn = e * vn; T ax = -(vn * mx), ay = -(vn * my), bx = -(vt * my), by = vt * mx; s[2] = ax + bx; s[3] = ay + by;      // new speed = part away from the face (a) + part along the face (b)
        T ux = ax * th[RHO_N] + bx * th[RHO_T], uy = ay * th[RHO_N] + by * th[RHO_T]; s[5] = s[2] - ux; s[4] = uy - s[3]; s[6] = T(0.0); return;
    }
    if (slip && MODE == 2) { s[4] = -s[3]; s[5] = s[2]; s[6] = T(0.0); }
    if (slip) {                                           // contact slip along the face and vertical; Coulomb friction, at most what stops the slip (2/7)
        T st = vt + s[6], sz = s[4] * my - s[5] * mx, f(2.0 / 7.0);
        if (val(st) * val(st) + val(sz) * val(sz) > 1e-20) {
            T ss = sqrt_(st * st + sz * sz), lim = (1.0 + e) * vp * th[MU_W]; if (val(lim) < val(ss) * (2.0 / 7.0)) f = lim / ss;
        }
        T jt = -(f * st), jz = -(f * sz); vt = vt + jt; s[4] = s[4] + jz * (2.5 * my); s[5] = s[5] - jz * (2.5 * mx); s[6] = s[6] + jt * 2.5;
    } else vt = vt * th[C_T];
    vn = e * vn; s[2] = -(vn * mx) - vt * my; s[3] = vt * mx - vn * my;
}

// Motion for one time step h (<= ~20 ms), at most one impact per wall axis and one on the box.  Returns true if something was hit.
template <class T, class P> inline int step(T* s, double h, const P* th, const Geo& g, bool slip) {
    T ox = s[0], oy = s[1]; free_motion(s, h, th, slip); int hit = 0;             // bit 1: a face along y was hit (motion in x turns), bit 2: the other direction
    for (int a = 0; a < 2; a++) {
        double sig = val(s[a]) >= 0 ? 1.0 : -1.0;
        if (val(s[a]) * sig - g.L > 0 && val(s[2 + a]) * sig > 0) {
            T tau = (s[a] * sig - g.L) / (s[2 + a] * sig); s[0] = s[0] - s[2] * tau; s[1] = s[1] - s[3] * tau;
            impact(s, a == 0 ? sig : 0.0, a == 1 ? sig : 0.0, th[E_WALL], th, slip); s[0] = s[0] + s[2] * tau; s[1] = s[1] + s[3] * tau; hit |= 1 << a;
        }
    }
    if (!g.box) return hit;
    double x = val(s[0]), y = val(s[1]), px = val(ox), py = val(oy);
    if (std::fabs(px - g.cx) < g.hx && std::fabs(py - g.cy) < g.hy) {          // the estimate is inside the box: leave through the nearest face
        double qx = g.hx - std::fabs(x - g.cx), qy = g.hy - std::fabs(y - g.cy); if (!(qx > 0 && qy > 0)) return hit;
        bool ax = qx <= qy; double sx = x >= g.cx ? 1.0 : -1.0, sy = y >= g.cy ? 1.0 : -1.0, mx = ax ? -sx : 0.0, my = ax ? 0.0 : -sy;
        if (val(s[2]) * mx + val(s[3]) * my > 0) { impact(s, mx, my, th[E_ARM], th, slip); hit |= ax ? 1 : 2; }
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
    impact(s, ax ? -sx : 0.0, ax ? 0.0 : -sy, th[E_ARM], th, slip); s[0] = hx + s[2] * rest; s[1] = hy + s[3] * rest; return hit | (ax ? 1 : 2);
}

template <class P> inline void predict(P* S, P (*C)[NX], double dt, const P* th, const Geo& g, bool slip, int nsub) {
    typedef Dual<P, NX> J; double h = dt / nsub;
    for (int k = 0; k < nsub; k++) {
        J s[NX]; for (int i = 0; i < NX; i++) { s[i] = J(0.0); s[i].v = S[i]; s[i].d[i] = P(1.0); }
        int hit = step(s, h, th, g, slip); P FC[NX][NX]; int nz[NX][NX], nn[NX];
        for (int i = 0; i < NX; i++) { nn[i] = 0; for (int j = 0; j < NX; j++) if (!zero(s[i].d[j])) nz[i][nn[i]++] = j; }
        for (int i = 0; i < NX; i++) for (int j = 0; j < NX; j++) { P r(0.0); for (int m = 0; m < nn[i]; m++) addmul(r, s[i].d[nz[i][m]], C[nz[i][m]][j]); FC[i][j] = r; }
        for (int i = 0; i < NX; i++) for (int j = i; j < NX; j++) { P r(0.0); for (int m = 0; m < nn[j]; m++) addmul(r, FC[i][nz[j][m]], s[j].d[nz[j][m]]); C[i][j] = r; }
        P q = th[Q_] * h, qw = slip ? th[Q_W] * h : P(0.0), b(0.0), w(0.0), pl(0.0);
        if (hit) { P v2 = S[2] * S[2] + S[3] * S[3]; b = th[SIG_B] * th[SIG_B] * v2; if (slip) w = th[SIG_W] * th[SIG_W] * v2; C[8][8] = C[8][8] + th[Q_E]; pl = th[SIG_P] * th[SIG_P]; if (PLACE == 1) pl = pl * (1.0 + th[E_WALL]) * (1.0 + th[E_WALL]); }          // pl: place of the wall and apparent shift of a hopping ball (review 7)
        for (int i = 0; i < 2; i++) { C[i][i] = C[i][i] + q * (h * h / 3); if (PLACE == 2 || (hit >> i & 1)) C[i][i] = C[i][i] + pl; C[i][i + 2] = C[i][i + 2] + q * (h / 2); C[i + 2][i + 2] = C[i + 2][i + 2] + q + b; C[i + 4][i + 4] = C[i + 4][i + 4] + qw + w; }
        C[6][6] = C[6][6] + w; C[7][7] = C[7][7] + th[Q_MU] * h;
        for (int i = 0; i < NX; i++) { S[i] = s[i].v; for (int j = 0; j < i; j++) C[i][j] = C[j][i]; }
    }
}

template <class P> inline void update(P* S, P (*C)[NX], const double* z, const P& R) {
    P a = C[0][0] + R, b = C[0][1], c = C[1][1] + R, k = 1.0 / (a * c - b * b), K[NX][2], H[2][NX], y0 = z[0] - S[0], y1 = z[1] - S[1];
    for (int i = 0; i < NX; i++) { K[i][0] = (C[i][0] * c - C[i][1] * b) * k; K[i][1] = (C[i][1] * a - C[i][0] * b) * k; H[0][i] = C[0][i]; H[1][i] = C[1][i]; }
    for (int i = 0; i < NX; i++) { S[i] = S[i] + K[i][0] * y0 + K[i][1] * y1; for (int j = i; j < NX; j++) { C[i][j] = C[i][j] - K[i][0] * H[0][j] - K[i][1] * H[1][j]; C[j][i] = C[i][j]; } }
    if (val(S[7]) < -4.0) S[7] = P(-4.0); else if (val(S[7]) > 1.5) S[7] = P(1.5);
    if (val(S[8]) < -0.45) S[8] = P(-0.45); else if (val(S[8]) > 0.3) S[8] = P(0.3);
}

inline double log_(double x) { return std::log(x); }
template <int N> inline Dual<double, N> log_(const Dual<double, N>& a) { Dual<double, N> r; r.v = std::log(a.v); for (int i = 0; i < N; i++) r.d[i] = a.d[i] / a.v; return r; }

// State and covariance from the first two detections; the spin starts as (1 - s_m) of rolling, with spread s0 |v|.
template <class P> inline void start(P* S, P (*C)[NX], const double* z1, const double* z2, double dt, const P* th, bool slip) {
    for (int i = 0; i < NX; i++) { S[i] = P(0.0); for (int j = 0; j < NX; j++) C[i][j] = P(0.0); }
    double v[2] = {(z2[0] - z1[0]) / dt, (z2[1] - z1[1]) / dt}; P R = th[SIGMA] * th[SIGMA], pv = R * (2.0 / (dt * dt)) + 0.0025, c = R * (1.0 / dt);
    S[7] = log_(th[A0]); C[7][7] = th[S_L] * th[S_L]; C[8][8] = th[S_E] * th[S_E];
    for (int i = 0; i < 2; i++) { S[i] = P(z2[i]); S[i + 2] = P(v[i]); C[i][i] = R; C[i][i + 2] = C[i + 2][i] = c; C[i + 2][i + 2] = pv; }
    if (!slip) return;
    P r = 1.0 - th[S_M]; double sp = std::sqrt(v[0] * v[0] + v[1] * v[1]); P sd = th[S0_] * sp + 0.02; S[4] = -(r * v[1]); S[5] = r * v[0]; C[6][6] = P(0.0025);
    // w = r A v with A = (0 -1; 1 0): row 4 follows -vy, row 5 follows vx
    C[4][3] = C[3][4] = -(r * pv); C[5][2] = C[2][5] = r * pv; C[4][1] = C[1][4] = -(r * c); C[5][0] = C[0][5] = r * c; C[4][4] = C[5][5] = r * r * pv + sd * sd;
}

struct Data { const int *nb, *off, *k2; const double *z12, *dt12, *z; const uint8_t* use; const double* dt; const uint8_t* ok; const double *tg, *tau; int nh; const double* H; const int* nst; };

// One launch: sum of squared forecast errors for every horizon.
template <class P> void launch(int l, const Data& D, const P* th, const Geo& g, bool slip, int nsub, P* e) {
    P S0[NX], C0[NX][NX], S[NX], C[NX][NX], R = th[SIGMA] * th[SIGMA]; for (int i = 0; i < D.nh; i++) e[i] = P(0.0);
    start(S0, C0, D.z12 + 4 * l, D.z12 + 4 * l + 2, D.dt12[l], th, slip);
    for (int k = 0; k < EVERY * D.nb[l]; k++) {
        int f = D.off[l] + k;
        if (k <= D.k2[l]) { if (k == D.k2[l]) { for (int i = 0; i < NX; i++) { S[i] = S0[i]; for (int j = 0; j < NX; j++) C[i][j] = C0[i][j]; } } else continue; }
        else { predict(S, C, D.dt[f], th, g, slip, nsub); if (D.use[f]) update(S, C, D.z + 2 * f, R); }
        if (k % EVERY) continue;
        int b = f / EVERY, last = -1; for (int i = 0; i < D.nh; i++) if (D.ok[b * D.nh + i]) last = i;
        P s[NX]; if (last >= 0) for (int i = 0; i < NX; i++) s[i] = S[i];
        for (int i = 0; i <= last; i++) {                 // one pass through all horizons, steps of about 10 ms
            double h = (i ? D.H[i] - D.H[i - 1] : D.tau[b] + D.H[0]) / D.nst[i]; for (int m = 0; m < D.nst[i]; m++) step(s, h, th, g, slip);
            if (D.ok[b * D.nh + i]) { const double* q = D.tg + 2 * (b * D.nh + i); P dx = s[0] - q[0], dy = s[1] - q[1]; e[i] = e[i] + dx * dx + dy * dy; }
        }
    }
}

template <int NP> void batch_grad(int n, const int* ids, const Data& D, const double* th, const Geo& g, bool slip, int nsub, int na, const int* act, double* e, double* de, int threads) {
    typedef Dual<double, NP> P; P t[NTH]; for (int i = 0; i < NTH; i++) t[i] = P(th[i]); for (int i = 0; i < na; i++) t[act[i]].d[i] = 1.0;
    #pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (int q = 0; q < n; q++) { P r[8]; launch(ids[q], D, t, g, slip, nsub, r); for (int i = 0; i < D.nh; i++) e[q * D.nh + i] = r[i].v; for (int i = 0; i < na; i++) de[q * na + i] = r[0].d[i]; }
}

extern "C" {
void slipkf_mode(int m) { MODE = m; }
void slipkf_place(int m) { PLACE = m; }
// e: (n, horizons) sums of squared errors; de: (n, na) derivative of the first horizon's sum with respect to the numbers act[] (NULL: values only)
int slipkf_batch(int n, const int* ids, const int* nb, const int* off, const int* k2, const double* z12, const double* dt12, const double* z, const uint8_t* use, const double* dt, const uint8_t* ok,
                 const double* tg, const double* tau, int nh, const double* H, const int* nst, const double* th, const double* geo, int slip, int nsub, int na, const int* act, double* e, double* de, int threads) {
    Data D{nb, off, k2, z12, dt12, z, use, dt, ok, tg, tau, nh, H, nst}; Geo g{geo[0], geo[1], geo[2], geo[3], geo[4], geo[5] != 0}; if (nh > 8 || na > 20) return 1;
    if (!de) {
        #pragma omp parallel for schedule(dynamic) num_threads(threads)
        for (int q = 0; q < n; q++) launch(ids[q], D, th, g, slip != 0, nsub, e + q * nh);
    }
    else if (na <= 12) batch_grad<12>(n, ids, D, th, g, slip != 0, nsub, na, act, e, de, threads);
    else if (na <= 16) batch_grad<16>(n, ids, D, th, g, slip != 0, nsub, na, act, e, de, threads);
    else batch_grad<20>(n, ids, D, th, g, slip != 0, nsub, na, act, e, de, threads);
    return 0;
}
void slipkf_start(const double* z1, const double* z2, double dt, const double* th, int slip, double* S, double* C) { start(S, (double (*)[NX])C, z1, z2, dt, th, slip != 0); }
void slipkf_frame(double* S, double* C, double dt, const double* z, int use, const double* th, const double* geo, int slip, int nsub) {
    Geo g{geo[0], geo[1], geo[2], geo[3], geo[4], geo[5] != 0}; predict(S, (double (*)[NX])C, dt, th, g, slip != 0, nsub); if (use) update(S, (double (*)[NX])C, z, th[SIGMA] * th[SIGMA]); }
void slipkf_move(double* S, double tau, int n, const double* th, const double* geo, int slip) { Geo g{geo[0], geo[1], geo[2], geo[3], geo[4], geo[5] != 0}; for (int i = 0; i < n; i++) step(S, tau / n, th, g, slip != 0); }
}
