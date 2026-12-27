/* Motion after a wall hit, the same law as law_numpy() in all_hits.py: flights without braking, the braking of a flight comes at its landing, sliding with a constant braking vector, then rolling.
   q: m x 9 (place 2, speed 2, braking 2, sliding time, hop speed, share left after a landing), t: n times > 0, cam: 3 numbers or NULL, out: m x n x 2 */
#include <math.h>
#define G 9810.0
#define F 6
static double mn(double a, double b) { return a < b ? a : b; }
static double mx(double a, double b) { return a > b ? a : b; }
void law(const double *q, int m, const double *t, int n, const double *cam, double ar, double *out) {
    for (int i = 0; i < m; i++, q += 9) {
        double ux = q[2], uy = q[3], Ax = q[4], Ay = q[5], ts = q[6], vv = q[7], ef = q[8], wx = ux - Ax * ts, wy = uy - Ay * ts, sp = sqrt(wx * wx + wy * wy) + 1e-9, rm = sp / ar;
        double a[F + 1], bx[F + 1], by[F + 1], sx[F], sy[F], vz[F]; wx /= sp; wy /= sp; a[0] = 0; bx[0] = q[0]; by[0] = q[1];
        for (int k = 0; k < F; k++) {
            double T = 2 * vv / G > 0.004 ? 2 * vv / G : 0.0, s = mn(a[k], ts), r = mn(mx(a[k] - ts, 0), rm);
            sx[k] = ux - Ax * s - ar * wx * r; sy[k] = uy - Ay * s - ar * wy * r; vz[k] = vv; bx[k + 1] = bx[k] + sx[k] * T; by[k + 1] = by[k] + sy[k] * T; a[k + 1] = a[k] + T; vv = T > 0 ? vv * ef : 0.0;
        }
        double Wx = 0, Wy = 0;
        for (int j = -1; j < n; j++) {
            double c = j < 0 ? a[F] : t[j], x, y, h = 0;
            if (j < 0 || c >= a[F]) {
                double s = mn(c, ts), r = mx(c - ts, 0), rr = mn(r, rm), g = 0.5 * s * s + ts * r, e = ar * (0.5 * rr * rr + rm * (r - rr)), wayx = ux * c - Ax * g - e * wx, wayy = uy * c - Ay * g - e * wy;
                if (j < 0) { Wx = wayx; Wy = wayy; continue; }
                x = bx[F] + wayx - Wx; y = by[F] + wayy - Wy;
            } else { int k = 0; while (k < F - 1 && c >= a[k + 1]) k++; double d = c - a[k]; x = bx[k] + sx[k] * d; y = by[k] + sy[k] * d; h = vz[k] * d - 0.5 * G * d * d; }
            if (cam) { double f = h / (cam[2] - h); x += (x - cam[0]) * f; y += (y - cam[1]) * f; }
            *out++ = x; *out++ = y;
        }
    }
}
