// Sigma-point (unscented / cubature) Kalman filter with exactly the same law, noise model, start and update as the slip-aware EKF.  The locked core is only included, not changed.
// Only the prediction differs: no derivative; 2 n points on the axes of the covariance go through the motion law, with the impact, each on its own.
#include "../../../slipkf_core.cpp"
#include <algorithm>
struct UT { double c, w0m, w0c, wi; };                      // points at +- sqrt(c) times the columns of the root of the covariance
static UT ut(double alpha) { double n = NX, c = alpha * alpha * n; UT u; u.c = c; u.wi = 0.5 / c; u.w0m = 1 - n / c; u.w0c = alpha == 1 ? 0 : u.w0m + 1 - alpha * alpha + 2; return u; }      // alpha = 1: cubature filter
static void clip(double* s) { s[7] = std::min(1.5, std::max(-4.0, s[7])); s[8] = std::min(0.3, std::max(-0.45, s[8])); }
static void points(const double* S, double (*C)[NX], double c, double (*X)[NX]) {
    double L[NX][NX] = {}; for (int i = 0; i < NX; i++) for (int j = 0; j <= i; j++) { double r = C[i][j]; for (int k = 0; k < j; k++) r -= L[i][k] * L[j][k]; if (i == j) L[i][i] = r > 1e-16 ? std::sqrt(r) : 0; else L[i][j] = L[j][j] > 0 ? r / L[j][j] : 0; }
    for (int i = 0; i < NX; i++) X[0][i] = S[i];
    for (int j = 0; j < NX; j++) for (int i = 0; i < NX; i++) { double d = std::sqrt(c) * L[i][j]; X[1 + j][i] = S[i] + d; X[1 + NX + j][i] = S[i] - d; }
    for (int p = 1; p <= 2 * NX; p++) clip(X[p]);
}
static void predict_ut(double* S, double (*C)[NX], double dt, const double* th, const Geo& g, bool slip, int nsub, const UT& u) {
    double h = dt / nsub;
    for (int k = 0; k < nsub; k++) {
        double X[2 * NX + 1][NX], v2 = S[2] * S[2] + S[3] * S[3]; points(S, C, u.c, X); bool hit = false; int hits = 0; for (int p = 0; p <= 2 * NX; p++) { bool q = step(X[p], h, th, g, slip); if (!p) hit = q; hits += q; } hit = hit || 2 * hits > 2 * NX + 1;
        for (int i = 0; i < NX; i++) { double m = u.w0m * X[0][i]; for (int p = 1; p <= 2 * NX; p++) m += u.wi * X[p][i]; S[i] = m; }
        for (int i = 0; i < NX; i++) for (int j = 0; j < NX; j++) { double r = u.w0c * (X[0][i] - S[i]) * (X[0][j] - S[j]); for (int p = 1; p <= 2 * NX; p++) r += u.wi * (X[p][i] - S[i]) * (X[p][j] - S[j]); C[i][j] = r; }
        double q = th[Q_] * h, qw = slip ? th[Q_W] * h : 0, b = 0, w = 0; if (hit) { b = th[SIG_B] * th[SIG_B] * v2; if (slip) w = th[SIG_W] * th[SIG_W] * v2; C[8][8] += th[Q_E]; }
        for (int i = 0; i < 2; i++) { C[i][i] += q * (h * h / 3); C[i][i + 2] += q * (h / 2); C[i + 2][i] += q * (h / 2); C[i + 2][i + 2] += q + b; C[i + 4][i + 4] += qw + w; }
        C[6][6] += w; C[7][7] += th[Q_MU] * h; clip(S);
    }
}
// e: forecast from the mean state, as in the EKF;  e2: mean of the moved points
extern "C" int ut_batch(int n, const int* ids, const int* nb, const int* off, const int* k2, const double* z12, const double* dt12, const double* z, const uint8_t* use, const double* dt, const uint8_t* ok, const double* tg, const double* tau, int nh,
                        const double* H, const int* nst, const double* th, const double* geo, int slip, int nsub, double alpha, double* e, double* e2, int threads) {
    Data D{nb, off, k2, z12, dt12, z, use, dt, ok, tg, tau, nh, H, nst}; Geo g{geo[0], geo[1], geo[2], geo[3], geo[4], geo[5] != 0}; UT u = ut(alpha);
    #pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (int q = 0; q < n; q++) {
        int l = ids[q]; for (int i = 0; i < nh; i++) e[q * nh + i] = e2[q * nh + i] = 0; double S[NX], C[NX][NX]; start(S, C, D.z12 + 4 * l, D.z12 + 4 * l + 2, D.dt12[l], th, slip != 0);
        for (int k = k2[l]; k < EVERY * nb[l]; k++) {
            int f = off[l] + k; if (k > k2[l]) { predict_ut(S, C, dt[f], th, g, slip != 0, nsub, u); if (use[f]) update(S, C, z + 2 * f, th[SIGMA] * th[SIGMA]); }
            if (k % EVERY) continue;
            int b = f / EVERY, last = -1; for (int i = 0; i < nh; i++) if (ok[b * nh + i]) last = i; if (last < 0) continue;
            double s[NX], X[2 * NX + 1][NX]; for (int i = 0; i < NX; i++) s[i] = S[i]; points(S, C, u.c, X);
            for (int i = 0; i <= last; i++) {
                double h = (i ? H[i] - H[i - 1] : tau[b] + H[0]) / nst[i]; for (int m = 0; m < nst[i]; m++) { step(s, h, th, g, slip != 0); for (int p = 0; p <= 2 * NX; p++) step(X[p], h, th, g, slip != 0); }
                if (!ok[b * nh + i]) continue; const double* t = tg + 2 * (b * nh + i); double mx = u.w0m * X[0][0], my = u.w0m * X[0][1]; for (int p = 1; p <= 2 * NX; p++) { mx += u.wi * X[p][0]; my += u.wi * X[p][1]; }
                e[q * nh + i] += (s[0] - t[0]) * (s[0] - t[0]) + (s[1] - t[1]) * (s[1] - t[1]); e2[q * nh + i] += (mx - t[0]) * (mx - t[0]) + (my - t[1]) * (my - t[1]);
            }
        }
    }
    return 0;
}
