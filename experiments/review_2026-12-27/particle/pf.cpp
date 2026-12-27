// Particle filter with exactly the same law and noise model as the slip-aware Kalman filter (the locked core is only included, not changed).
#include "../../../slipkf_core.cpp"
#include <algorithm>
#include <random>
#include <vector>
extern "C" int pf_batch(int n, const int* ids, const int* nb, const int* off, const int* k2, const double* z12, const double* dt12, const double* z, const uint8_t* use, const double* dt, const uint8_t* ok, const double* tg, const double* tau, int nh,
                        const double* H, const int* nst, const double* th, const double* geo, int slip, int N, int M, int seed, double* e, int threads) {
    Data D{nb, off, k2, z12, dt12, z, use, dt, ok, tg, tau, nh, H, nst}; Geo g{geo[0], geo[1], geo[2], geo[3], geo[4], geo[5] != 0};
    #pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (int q = 0; q < n; q++) {
        int l = ids[q]; std::mt19937_64 R(1000003ull * seed + l); std::normal_distribution<double> G01; std::uniform_real_distribution<double> U; for (int i = 0; i < nh; i++) e[q * nh + i] = 0;
        double S[NX], C[NX][NX], L[NX][NX] = {}; start(S, C, D.z12 + 4 * l, D.z12 + 4 * l + 2, D.dt12[l], th, slip != 0);
        for (int i = 0; i < NX; i++) for (int j = 0; j <= i; j++) { double r = C[i][j]; for (int k = 0; k < j; k++) r -= L[i][k] * L[j][k]; if (i == j) L[i][i] = r > 1e-14 ? std::sqrt(r) : 0; else L[i][j] = L[j][j] > 0 ? r / L[j][j] : 0; }
        std::vector<double> X(N * NX), Y(N * NX), w(N, 1.0 / N); double x0[NX];
        auto clip = [&](double* s) { s[7] = std::min(1.5, std::max(-4.0, s[7])); s[8] = std::min(0.3, std::max(-0.45, s[8])); };
        for (int p = 0; p < N; p++) { for (int i = 0; i < NX; i++) x0[i] = G01(R); for (int i = 0; i < NX; i++) { double r = S[i]; for (int j = 0; j <= i; j++) r += L[i][j] * x0[j]; X[p * NX + i] = r; } clip(&X[p * NX]); }
        for (int k = k2[l]; k < EVERY * nb[l]; k++) {
            int f = off[l] + k;
            if (k > k2[l]) {
                double h = dt[f], a = std::sqrt(th[Q_] * h), b = std::sqrt(th[Q_] * h * h * h / 12), c = std::sqrt(th[Q_W] * h), m = std::sqrt(th[Q_MU] * h), top = -1e300;
                for (int p = 0; p < N; p++) {
                    double* s = &X[p * NX]; double v = std::sqrt(s[2] * s[2] + s[3] * s[3]); bool hit = step(s, h, th, g, slip != 0);
                    for (int i = 0; i < 2; i++) { double u = a * G01(R); s[i] += 0.5 * h * u + b * G01(R); s[i + 2] += u; if (slip) s[i + 4] += c * G01(R); }
                    if (hit) { s[2] += th[SIG_B] * v * G01(R); s[3] += th[SIG_B] * v * G01(R); if (slip) for (int i = 4; i < 7; i++) s[i] += th[SIG_W] * v * G01(R); }
                    s[7] += m * G01(R); clip(s);
                }
                if (use[f]) {
                    std::vector<double> lw(N); double iv = 0.5 / (th[SIGMA] * th[SIGMA]);
                    for (int p = 0; p < N; p++) { double* s = &X[p * NX]; double dx = z[2 * f] - s[0], dy = z[2 * f + 1] - s[1]; lw[p] = std::log(w[p] + 1e-300) - (dx * dx + dy * dy) * iv; top = std::max(top, lw[p]); }
                    double sum = 0, sq = 0; for (int p = 0; p < N; p++) sum += w[p] = std::exp(lw[p] - top); for (int p = 0; p < N; p++) { w[p] /= sum; sq += w[p] * w[p]; }
                    if (1 / sq < 0.5 * N) { double u = U(R) / N, cum = w[0]; int j = 0; for (int p = 0; p < N; p++) { while (cum < u && j < N - 1) cum += w[++j]; std::copy(&X[j * NX], &X[j * NX] + NX, &Y[p * NX]); u += 1.0 / N; } X.swap(Y); std::fill(w.begin(), w.end(), 1.0 / N); }
                }
            }
            if (k % EVERY) continue;
            int b = f / EVERY, last = -1; for (int i = 0; i < nh; i++) if (ok[b * nh + i]) last = i; if (last < 0) continue;
            std::vector<double> F(M * NX); double u = U(R) / M, cum = w[0]; int j = 0; for (int p = 0; p < M; p++) { while (cum < u && j < N - 1) cum += w[++j]; std::copy(&X[j * NX], &X[j * NX] + NX, &F[p * NX]); u += 1.0 / M; }      // M particles drawn by their weights
            for (int i = 0; i <= last; i++) {
                double h = (i ? H[i] - H[i - 1] : tau[b] + H[0]) / nst[i], mx = 0, my = 0; for (int p = 0; p < M; p++) { double* s = &F[p * NX]; for (int m = 0; m < nst[i]; m++) step(s, h, th, g, slip != 0); mx += s[0]; my += s[1]; }
                if (ok[b * nh + i]) { double dx = mx / M - tg[2 * (b * nh + i)], dy = my / M - tg[2 * (b * nh + i) + 1]; e[q * nh + i] += dx * dx + dy * dy; }
            }
        }
    }
    return 0;
}
