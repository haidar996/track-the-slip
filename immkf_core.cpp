// Interacting-multiple-model (IMM) filter in the style of the RoboCup A-Team paper 2023, section 1.4, and a constant-velocity Kalman filter (floor).
// Used through immkf.py; the equations are explained there.  Number type with exact derivatives, walls, arm box and the rolling law are the ones
// of slipkf_core.cpp, so all filters differ only in the motion model.
#include "slipkf_core.cpp"

enum { A_SL = NTH, P0_, P_B, TAU_S, Q_SL, R_S, NALL };    // numbers of the IMM behind those of slipkf.SPEC (order of immkf.SPEC)
constexpr int NM = 5, AT[NM] = {0, 1, 2, 3, 7};           // state of one mode: x y vx vy l, and their places in the state of slipkf_core.cpp

template <class P> struct Mode { P s[NM], C[NM][NM]; };
template <class P> struct Imm { Mode<P> m[2]; P p; };     // mode 0 rolls, mode 1 slides; p = probability that the ball slides

template <class X> inline void set(X& t, const X& x) { t = x; }
template <class B, int N> inline void set(Dual<B, N>& t, const B& x) { t = Dual<B, N>(0.0); t.v = x; }

// Motion of one mode.  Sliding = straight motion with the constant deceleration a_sl g against the velocity (ths: same numbers with k = 0).
template <class T, class P> inline bool mode_step(T* s, double h, const P* th, const P* ths, const Geo& g, bool sliding) {
    T q[NX]; for (int i = 0; i < NX; i++) q[i] = T(0.0); for (int i = 0; i < NM; i++) q[AT[i]] = s[i];
    if (sliding) set(q[7], P(log_(ths[A_SL] * G)));
    bool hit = step(q, h, sliding ? ths : th, g, false); for (int i = 0; i < 4; i++) s[i] = q[i]; return hit;
}

template <class P> inline bool mode_predict(Mode<P>& m, double h, const P* th, const P* ths, const Geo& g, bool sliding) {
    typedef Dual<P, NM> J; J s[NM]; for (int i = 0; i < NM; i++) { s[i] = J(0.0); s[i].v = m.s[i]; s[i].d[i] = P(1.0); }
    bool hit = mode_step(s, h, th, ths, g, sliding); P FC[NM][NM];
    for (int i = 0; i < NM; i++) for (int j = 0; j < NM; j++) { P r(0.0); for (int k = 0; k < NM; k++) addmul(r, s[i].d[k], m.C[k][j]); FC[i][j] = r; }
    for (int i = 0; i < NM; i++) for (int j = i; j < NM; j++) { P r(0.0); for (int k = 0; k < NM; k++) addmul(r, FC[i][k], s[j].d[k]); m.C[i][j] = r; }
    P q = th[sliding ? (int)Q_SL : (int)Q_] * h, b(0.0); if (hit) b = th[SIG_B] * th[SIG_B] * (m.s[2] * m.s[2] + m.s[3] * m.s[3]);
    for (int i = 0; i < 2; i++) { m.C[i][i] = m.C[i][i] + q * (h * h / 3); m.C[i][i + 2] = m.C[i][i + 2] + q * (h / 2); m.C[i + 2][i + 2] = m.C[i + 2][i + 2] + q + b; }
    m.C[4][4] = m.C[4][4] + th[Q_MU] * h; for (int i = 0; i < NM; i++) { m.s[i] = s[i].v; for (int j = 0; j < i; j++) m.C[i][j] = m.C[j][i]; }
    return hit;
}

// Mixture of two estimates with the same mean and covariance; w = weight of B.
template <class P> inline void merge(Mode<P>& r, const Mode<P>& A, const Mode<P>& B, const P& w, bool cov) {
    if (zero(w)) { r = A; return; }
    P d[NM]; for (int i = 0; i < NM; i++) { d[i] = B.s[i] - A.s[i]; r.s[i] = A.s[i] + w * d[i]; }
    if (cov) { P q = w * (1.0 - w); for (int i = 0; i < NM; i++) for (int j = 0; j < NM; j++) r.C[i][j] = A.C[i][j] + w * (B.C[i][j] - A.C[i][j]) + q * d[i] * d[j]; }
}

// Change of mode after the motion: a mode that hit something slides with probability p_b; otherwise sliding ends at the rate 1 / tau and starts at
// the rate r_s.  stay / leave: probability to keep sliding / to start sliding within this step.  A mode without any probability copies the other one.
template <class P> inline void change(Imm<P>& F, bool hit0, bool hit1, const P* th, const P& stay, const P& leave, bool cov) {
    P from0 = (1.0 - F.p) * (hit0 ? th[P_B] : leave), from1 = F.p * (hit1 ? th[P_B] : stay), p1 = from0 + from1, p0 = 1.0 - p1; Imm<P> N;
    if (val(p0) > 1e-300) merge(N.m[0], F.m[0], F.m[1], (F.p - from1) / p0, cov); else N.m[0] = F.m[1];
    if (val(p1) > 1e-300) merge(N.m[1], F.m[1], F.m[0], from0 / p1, cov); else N.m[1] = F.m[0];
    N.p = p1; F = N;
}

template <class P> inline P mode_update(Mode<P>& m, const double* z, const P& R) {       // returns the log likelihood of the detection (without constant)
    P a = m.C[0][0] + R, b = m.C[0][1], c = m.C[1][1] + R, det = a * c - b * b, k = 1.0 / det, y0 = z[0] - m.s[0], y1 = z[1] - m.s[1], K[NM][2], H[2][NM];
    P ll = (c * y0 * y0 - b * y0 * y1 * 2.0 + a * y1 * y1) * k * -0.5 - log_(det) * 0.5;
    for (int i = 0; i < NM; i++) { K[i][0] = (m.C[i][0] * c - m.C[i][1] * b) * k; K[i][1] = (m.C[i][1] * a - m.C[i][0] * b) * k; H[0][i] = m.C[0][i]; H[1][i] = m.C[1][i]; }
    for (int i = 0; i < NM; i++) { m.s[i] = m.s[i] + K[i][0] * y0 + K[i][1] * y1; for (int j = i; j < NM; j++) { m.C[i][j] = m.C[i][j] - K[i][0] * H[0][j] - K[i][1] * H[1][j]; m.C[j][i] = m.C[i][j]; } }
    if (val(m.s[4]) < -4.0) m.s[4] = P(-4.0); else if (val(m.s[4]) > 1.5) m.s[4] = P(1.5);
    return ll;
}

template <class P> inline void imm_start(Imm<P>& F, const double* z1, const double* z2, double dt, const P* th) {
    P S[NX], C[NX][NX]; start(S, C, z1, z2, dt, th, false); F.p = th[P0_];
    for (int m = 0; m < 2; m++) for (int i = 0; i < NM; i++) { F.m[m].s[i] = S[AT[i]]; for (int j = 0; j < NM; j++) F.m[m].C[i][j] = C[AT[i]][AT[j]]; }
}
template <class P> inline void imm_frame(Imm<P>& F, double h, const double* z, bool use, const P* th, const P* ths, const Geo& g) {
    bool a = mode_predict(F.m[0], h, th, ths, g, false), b = mode_predict(F.m[1], h, th, ths, g, true); change(F, a, b, th, P(exp_(-h / th[TAU_S])), P(1.0 - exp_(th[R_S] * -h)), true);
    if (!use) return;
    P R = th[SIGMA] * th[SIGMA], l0 = mode_update(F.m[0], z, R), l1 = mode_update(F.m[1], z, R), d = l1 - l0; if (val(d) > 300) d = P(300.0); else if (val(d) < -300) d = P(-300.0);
    P w = F.p * exp_(d); F.p = w / (1.0 - F.p + w);
}
template <class P> inline void imm_move(Imm<P>& F, double tau, int n, const P* th, const P* ths, const Geo& g) {        // forecast: the modes keep changing, no detections
    double h = tau / n; P stay = exp_(-h / th[TAU_S]), leave = 1.0 - exp_(th[R_S] * -h);
    for (int k = 0; k < n; k++) { bool a = mode_step(F.m[0].s, h, th, ths, g, false), b = mode_step(F.m[1].s, h, th, ths, g, true); change(F, a, b, th, stay, leave, false); }
}
template <class P> inline P mean(const Imm<P>& F, int i) { return F.m[0].s[i] + F.p * (F.m[1].s[i] - F.m[0].s[i]); }

// Constant velocity, no walls: state x y vx vy.
template <class P> inline void cv_start(P* S, P (*C)[4], const double* z1, const double* z2, double dt, const P* th) {
    P s[NX], c[NX][NX], t[NTH]; for (int i = 0; i < NTH; i++) t[i] = th[i]; t[A0] = P(1.0); start(s, c, z1, z2, dt, t, false); for (int i = 0; i < 4; i++) { S[i] = s[i]; for (int j = 0; j < 4; j++) C[i][j] = c[i][j]; }
}
template <class P> inline void cv_frame(P* S, P (*C)[4], double h, const double* z, bool use, const P* th) {
    P q = th[Q_] * h, R = th[SIGMA] * th[SIGMA];
    for (int i = 0; i < 2; i++) { S[i] = S[i] + S[i + 2] * h; for (int j = 0; j < 4; j++) C[i][j] = C[i][j] + C[i + 2][j] * h; }
    for (int i = 0; i < 2; i++) for (int j = 0; j < 4; j++) C[j][i] = C[j][i] + C[j][i + 2] * h;
    for (int i = 0; i < 2; i++) { C[i][i] = C[i][i] + q * (h * h / 3); C[i][i + 2] = C[i][i + 2] + q * (h / 2); C[i + 2][i] = C[i][i + 2]; C[i + 2][i + 2] = C[i + 2][i + 2] + q; }
    if (!use) return;
    P a = C[0][0] + R, b = C[0][1], c = C[1][1] + R, k = 1.0 / (a * c - b * b), y0 = z[0] - S[0], y1 = z[1] - S[1], K[4][2], H[2][4];
    for (int i = 0; i < 4; i++) { K[i][0] = (C[i][0] * c - C[i][1] * b) * k; K[i][1] = (C[i][1] * a - C[i][0] * b) * k; H[0][i] = C[0][i]; H[1][i] = C[1][i]; }
    for (int i = 0; i < 4; i++) { S[i] = S[i] + K[i][0] * y0 + K[i][1] * y1; for (int j = 0; j < 4; j++) C[i][j] = C[i][j] - K[i][0] * H[0][j] - K[i][1] * H[1][j]; }
}

template <class P> void imm_launch(int l, const Data& D, const P* th, const Geo& g, bool cv, P* e) {         // as launch() in slipkf_core.cpp
    P ths[NALL]; for (int i = 0; i < NALL; i++) ths[i] = th[i]; ths[K_] = P(0.0); Imm<P> F; P S[4], C[4][4]; for (int i = 0; i < D.nh; i++) e[i] = P(0.0);
    for (int k = D.k2[l]; k < EVERY * D.nb[l]; k++) {
        int f = D.off[l] + k; const double* z = D.z + 2 * f;
        if (k == D.k2[l]) { if (cv) cv_start(S, C, D.z12 + 4 * l, D.z12 + 4 * l + 2, D.dt12[l], th); else imm_start(F, D.z12 + 4 * l, D.z12 + 4 * l + 2, D.dt12[l], th); }
        else if (cv) cv_frame(S, C, D.dt[f], z, D.use[f], th); else imm_frame(F, D.dt[f], z, D.use[f], th, ths, g);
        if (k % EVERY) continue;
        int b = f / EVERY, last = -1; for (int i = 0; i < D.nh; i++) if (D.ok[b * D.nh + i]) last = i;
        if (last < 0) continue;
        Imm<P> M; if (!cv) M = F;
        for (int i = 0; i <= last; i++) {
            if (!cv) imm_move(M, i ? D.H[i] - D.H[i - 1] : D.tau[b] + D.H[0], D.nst[i], th, ths, g);
            if (D.ok[b * D.nh + i]) { const double *q = D.tg + 2 * (b * D.nh + i), t = D.tau[b] + D.H[i]; P dx = (cv ? S[0] + S[2] * t : mean(M, 0)) - q[0], dy = (cv ? S[1] + S[3] * t : mean(M, 1)) - q[1]; e[i] = e[i] + dx * dx + dy * dy; }
        }
    }
}

template <int NP> void imm_grad(int n, const int* ids, const Data& D, const double* th, const Geo& g, bool cv, int na, const int* act, double* e, double* de, int threads) {
    typedef Dual<double, NP> P; P t[NALL]; for (int i = 0; i < NALL; i++) t[i] = P(th[i]); for (int i = 0; i < na; i++) t[act[i]].d[i] = 1.0;
    #pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (int q = 0; q < n; q++) { P r[8]; imm_launch(ids[q], D, t, g, cv, r); for (int i = 0; i < D.nh; i++) e[q * D.nh + i] = r[i].v; for (int i = 0; i < na; i++) de[q * na + i] = r[0].d[i]; }
}

extern "C" {
int immkf_batch(int n, const int* ids, const int* nb, const int* off, const int* k2, const double* z12, const double* dt12, const double* z, const uint8_t* use, const double* dt, const uint8_t* ok,
                const double* tg, const double* tau, int nh, const double* H, const int* nst, const double* th, const double* geo, int cv, int nsub, int na, const int* act, double* e, double* de, int threads) {
    Data D{nb, off, k2, z12, dt12, z, use, dt, ok, tg, tau, nh, H, nst}; Geo g{geo[0], geo[1], geo[2], geo[3], geo[4], geo[5] != 0}; if (nh > 8 || na > 20 || nsub != 1) return 1;
    if (!de) {
        #pragma omp parallel for schedule(dynamic) num_threads(threads)
        for (int q = 0; q < n; q++) imm_launch(ids[q], D, th, g, cv != 0, e + q * nh);
    } else if (na <= 4) imm_grad<4>(n, ids, D, th, g, cv != 0, na, act, e, de, threads);
    else imm_grad<20>(n, ids, D, th, g, cv != 0, na, act, e, de, threads);
    return 0;
}
int immkf_size() { return sizeof(Imm<double>) / sizeof(double); }
void immkf_start(double* F, const double* z1, const double* z2, double dt, const double* th) { imm_start(*(Imm<double>*)F, z1, z2, dt, th); }
void immkf_frame(double* F, double dt, const double* z, int use, const double* th, const double* ths, const double* geo) { Geo g{geo[0], geo[1], geo[2], geo[3], geo[4], geo[5] != 0}; imm_frame(*(Imm<double>*)F, dt, z, use != 0, th, ths, g); }
void immkf_forecast(const double* F, double tau, int n, const double* th, const double* ths, const double* geo, double* out) {
    Geo g{geo[0], geo[1], geo[2], geo[3], geo[4], geo[5] != 0}; Imm<double> M = *(const Imm<double>*)F; imm_move(M, tau, n, th, ths, g); for (int i = 0; i < 4; i++) out[i] = mean(M, i); }
}
