// Likelihood of the detections under the filters of slipkf_core.cpp (used only for the small study of training goals, plan step 6).
// Sum over all used detections after the start: 0.5 (y' S^-1 y + log det S), y = innovation, S = its covariance; derivatives as in the core.
#include "slipkf_core.cpp"

template <class P> P nll_launch(int l, const Data& D, const P* th, const Geo& g, bool slip) {
    P S[NX], C[NX][NX], R = th[SIGMA] * th[SIGMA], e(0.0); start(S, C, D.z12 + 4 * l, D.z12 + 4 * l + 2, D.dt12[l], th, slip);
    for (int k = D.k2[l] + 1; k < EVERY * D.nb[l]; k++) {
        int f = D.off[l] + k; predict(S, C, D.dt[f], th, g, slip, 1); if (!D.use[f]) continue;
        const double* z = D.z + 2 * f; P a = C[0][0] + R, b = C[0][1], c = C[1][1] + R, det = a * c - b * b, y0 = z[0] - S[0], y1 = z[1] - S[1];
        e = e + (y0 * y0 * c - y0 * y1 * b * 2.0 + y1 * y1 * a) / det * 0.5 + log_(det) * 0.5; update(S, C, z, R);
    }
    return e;
}

extern "C" int slipkf_nll(int n, const int* ids, const int* nb, const int* off, const int* k2, const double* z12, const double* dt12, const double* z, const uint8_t* use, const double* dt, const double* th, const double* geo,
                          int slip, int na, const int* act, double* e, double* de, int threads) {
    Data D{nb, off, k2, z12, dt12, z, use, dt, nullptr, nullptr, nullptr, 0, nullptr, nullptr}; Geo g{geo[0], geo[1], geo[2], geo[3], geo[4], geo[5] != 0}; if (na > 20) return 1;
    typedef Dual<double, 20> P; P t[NTH]; for (int i = 0; i < NTH; i++) t[i] = P(th[i]); for (int i = 0; i < na; i++) t[act[i]].d[i] = 1.0;
    #pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (int q = 0; q < n; q++) { P r = nll_launch(ids[q], D, t, g, slip != 0); e[q] = r.v; for (int i = 0; i < na; i++) de[q * na + i] = r.d[i]; }
    return 0;
}
