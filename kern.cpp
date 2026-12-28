// Kernels of Time-SLAM. Arrays are row-major. C = number of variables, T = number of time steps.
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
using std::vector;

// natural log for x >= 1, absolute error below 2e-6; written so that the compiler can vectorise it
static inline float flog(float x) { union { float f; int i; } u = {x}; int e = (u.i - 0x3f3504f3) >> 23; u.i -= e << 23; float f = u.f - 1.0f, s = f / (2.0f + f), z = s * s, w = z * z;
    float t1 = w * (0.40000972152f + w * 0.24279078841f), t2 = z * (0.66666662693f + w * 0.28498786688f), h = 0.5f * f * f; return (float)e * 0.69314718056f + f - (h - s * (h + t1 + t2)); }

template <int C>
static void score_t(int L, const float* yt, const int* pat, int T, int lo, int hi, const float* pt, const float* M, const float* ld, float nu, const int* dim, float* out) {
    // out[s] += log-likelihood of the whitened segment placed at start s, Student-t innovations; pt[C][T], M[pat][C*C][T], ld[pat][T]
    for (int j = 0; j < L; j++) {
        int p = pat[j]; if (p < 0) continue;
        const float* y = yt + j * C; const float* m = M + (size_t)p * C * C * T; const float* l = ld + (size_t)p * T; float* __restrict o = out; float a = 0.5f * (nu + dim[p]), in = 1.0f / nu;
        const float* q[C]; for (int c = 0; c < C; c++) q[c] = pt + (size_t)c * T + j;
        const float* mm[C * C]; for (int c = 0; c < C * C; c++) mm[c] = m + (size_t)c * T + j; const float* lj = l + j;
        const float *q0 = q[0], *q1 = q[C > 1 ? 1 : 0], *q2 = q[C > 2 ? 2 : 0], *q3 = q[C > 3 ? 3 : 0], y0 = y[0], y1 = y[C > 1 ? 1 : 0], y2 = y[C > 2 ? 2 : 0], y3 = y[C > 3 ? 3 : 0];
        #define A_(i, j) mm[(i < C && j < C) ? i * C + j : 0]
        const float *a00 = A_(0, 0), *a11 = A_(1, 1), *a22 = A_(2, 2), *a33 = A_(3, 3), *a01 = A_(0, 1), *a02 = A_(0, 2), *a03 = A_(0, 3), *a12 = A_(1, 2), *a13 = A_(1, 3), *a23 = A_(2, 3);
        #pragma GCC ivdep
        for (int s = lo; s < hi; s++) {
            float r0 = y0 - q0[s], d = a00[s] * r0 * r0;
            if constexpr (C > 1) { float r1 = y1 - q1[s]; d += a11[s] * r1 * r1 + 2 * a01[s] * r0 * r1;
                if constexpr (C > 2) { float r2 = y2 - q2[s]; d += a22[s] * r2 * r2 + 2 * r2 * (a02[s] * r0 + a12[s] * r1);
                    if constexpr (C > 3) { float r3 = y3 - q3[s]; d += a33[s] * r3 * r3 + 2 * r3 * (a03[s] * r0 + a13[s] * r1 + a23[s] * r2); } } }
            o[s] -= 0.5f * lj[s] + a * flog(1.0f + d * in);
        }
    }
}
extern "C" void score(int C, int L, const float* yt, const int* pat, int T, int lo, int hi, const float* pt, const float* M, const float* ld, float nu, const int* dim, float* out) {
    switch (C) { case 1: score_t<1>(L, yt, pat, T, lo, hi, pt, M, ld, nu, dim, out); break; case 2: score_t<2>(L, yt, pat, T, lo, hi, pt, M, ld, nu, dim, out); break;
                 case 3: score_t<3>(L, yt, pat, T, lo, hi, pt, M, ld, nu, dim, out); break; case 4: score_t<4>(L, yt, pat, T, lo, hi, pt, M, ld, nu, dim, out); break; }
}

// accumulate the information of one placed segment. w = posterior weight of start s. J[T][C][C], h[T][C]
extern "C" void accum(int C, int L, const float* yt, const int* pat, int T, int s, double w, const float* pt, const float* M, const double* Ri, const double* hn, float nu, const int* dim, double* J, double* h) {
    for (int j = 0; j < L; j++) {
        int p = pat[j]; if (p < 0) continue; int t = s + j; if (t < 0 || t >= T) continue;
        double r[4], d = 0; for (int c = 0; c < C; c++) r[c] = yt[j * C + c] - pt[(size_t)c * T + t];
        const float* m = M + (size_t)p * C * C * T; for (int c = 0; c < C; c++) for (int e = 0; e < C; e++) d += m[(size_t)(c * C + e) * T + t] * r[c] * r[e];
        double g = w * (nu + dim[p]) / (nu + d); const double* R = Ri + p * C * C;
        for (int c = 0; c < C; c++) for (int e = 0; e < C; e++) { J[(size_t)t * C * C + c * C + e] += g * R[c * C + e]; h[(size_t)t * C + c] += g * R[c * C + e] * (yt[j * C + e] - hn[(size_t)t * C + e]); }
    }
}

static void inv(int C, const double* A, double* B) {   // small symmetric positive definite inverse by Gauss-Jordan
    double a[4][8]; for (int i = 0; i < C; i++) for (int j = 0; j < C; j++) { a[i][j] = A[i * C + j]; a[i][C + j] = i == j; }
    for (int i = 0; i < C; i++) { double p = 1.0 / a[i][i]; for (int j = 0; j < 2 * C; j++) a[i][j] *= p; for (int k = 0; k < C; k++) if (k != i) { double f = a[k][i]; for (int j = 0; j < 2 * C; j++) a[k][j] -= f * a[i][j]; } }
    for (int i = 0; i < C; i++) for (int j = 0; j < C; j++) B[i * C + j] = a[i][C + j];
}
static inline void mul(int C, const double* A, const double* B, double* R, bool tb = false) { for (int i = 0; i < C; i++) for (int j = 0; j < C; j++) { double s = 0; for (int k = 0; k < C; k++) s += A[i * C + k] * (tb ? B[j * C + k] : B[k * C + j]); R[i * C + j] = s; } }

// smoother of the shared field in information form. prior x_t = a x_{t-1} + w, observations on x_t - phi x_{t-1} (J,h) and on x_t (JL,hL)
// out: mu[T][C], P[T][C][C] marginal covariance, V[T][C][C] covariance of x_t - phi x_{t-1}
extern "C" void smooth(int C, int T, const double* a, const double* Qi, const double* P0i, const double* phi, const double* J, const double* h, const double* JL, const double* hL, double* mu, double* P, double* V) {
    int CC = C * C; vector<double> D(T * CC), O(T * CC), e(T * C), Si(T * CC), G(T * CC);
    for (int t = 0; t < T; t++) for (int c = 0; c < C; c++) {
        for (int k = 0; k < C; k++) {
            double v = (t == 0 ? P0i[c * C + k] : Qi[c * C + k] + J[(size_t)t * CC + c * C + k]) + JL[(size_t)t * CC + c * C + k];
            if (t < T - 1) v += a[c] * Qi[c * C + k] * a[k] + phi[c] * J[(size_t)(t + 1) * CC + c * C + k] * phi[k];
            D[(size_t)t * CC + c * C + k] = v;
            O[(size_t)t * CC + c * C + k] = t == 0 ? 0 : -(Qi[c * C + k] * a[k] + J[(size_t)t * CC + c * C + k] * phi[k]);  // Lambda_{t,t-1}
        }
        e[(size_t)t * C + c] = (t > 0 ? h[(size_t)t * C + c] : 0) + hL[(size_t)t * C + c] - (t < T - 1 ? phi[c] * h[(size_t)(t + 1) * C + c] : 0);
    }
    double S[16], A[16], B[16];
    for (int t = 0; t < T; t++) {
        memcpy(S, &D[(size_t)t * CC], CC * 8);
        if (t) { mul(C, &O[(size_t)t * CC], &Si[(size_t)(t - 1) * CC], A); mul(C, A, &O[(size_t)t * CC], B, true); for (int i = 0; i < CC; i++) S[i] -= B[i];
                 for (int c = 0; c < C; c++) for (int k = 0; k < C; k++) e[(size_t)t * C + c] -= A[c * C + k] * e[(size_t)(t - 1) * C + k]; }
        for (int i = 0; i < C; i++) for (int j = 0; j < i; j++) S[i * C + j] = S[j * C + i] = 0.5 * (S[i * C + j] + S[j * C + i]);
        inv(C, S, &Si[(size_t)t * CC]);
    }
    for (int t = T - 1; t >= 0; t--) {
        double* s = &Si[(size_t)t * CC]; double r[4]; for (int c = 0; c < C; c++) r[c] = e[(size_t)t * C + c];
        memcpy(P + (size_t)t * CC, s, CC * 8);
        if (t < T - 1) {
            for (int c = 0; c < C; c++) for (int k = 0; k < C; k++) r[c] -= O[(size_t)(t + 1) * CC + k * C + c] * mu[(size_t)(t + 1) * C + k];
            for (int c = 0; c < C; c++) for (int k = 0; k < C; k++) { double z = 0; for (int q = 0; q < C; q++) z += s[c * C + q] * O[(size_t)(t + 1) * CC + k * C + q]; G[(size_t)t * CC + c * C + k] = z; } // G = S^-1 Lambda_{t,t+1}
            mul(C, &G[(size_t)t * CC], P + (size_t)(t + 1) * CC, A); mul(C, A, &G[(size_t)t * CC], B, true); for (int i = 0; i < CC; i++) P[(size_t)t * CC + i] += B[i];
        }
        for (int c = 0; c < C; c++) { double z = 0; for (int k = 0; k < C; k++) z += s[c * C + k] * r[k]; mu[(size_t)t * C + c] = z; }
    }
    for (int t = 0; t < T; t++) {
        if (!t) { memcpy(V, P, CC * 8); continue; }
        mul(C, P + (size_t)t * CC, &G[(size_t)(t - 1) * CC], A, true);     // Cov(x_t, x_{t-1}) = -P_t G_{t-1}^T
        for (int c = 0; c < C; c++) for (int k = 0; k < C; k++) V[(size_t)t * CC + c * C + k] = P[(size_t)t * CC + c * C + k] + phi[c] * P[(size_t)(t - 1) * CC + c * C + k] * phi[k] + A[c * C + k] * phi[k] + phi[c] * A[k * C + c];
    }
}

static inline double la(double a, double b) { if (a < b) std::swap(a, b); double d = b - a; return d < -40 ? a : a + log1p(exp(d)); }
static const double NI = -1e18;
// gap distribution: mixture of geometrics sum_m w_m (1-r_m) r_m^g, exact in O(T M). dir=0 forward
extern "C" double fwdbwd(int K, int T, const double* sc, const int* Ls, int M, const double* lw, const double* lr, double* post) {
    vector<double> A((size_t)K * T, NI), B((size_t)K * T, NI), f(M);
    for (int s = 0; s < T; s++) A[s] = sc[s];
    for (int k = 1; k < K; k++) { std::fill(f.begin(), f.end(), NI); int L = Ls[k - 1];
        for (int s = 0; s < T; s++) { double x = s - L >= 0 ? A[(size_t)(k - 1) * T + s - L] : NI, tot = NI;
            for (int m = 0; m < M; m++) { f[m] = la(f[m] + lr[m], x); if (f[m] > -1e17) tot = la(tot, f[m] + lw[m]); }
            A[(size_t)k * T + s] = tot > -1e17 && sc[(size_t)k * T + s] > -1e17 ? tot + sc[(size_t)k * T + s] : NI; } }
    for (int s = 0; s < T; s++) B[(size_t)(K - 1) * T + s] = 0;
    for (int k = K - 2; k >= 0; k--) { std::fill(f.begin(), f.end(), NI); int L = Ls[k]; vector<double> g(T + 1, NI);
        for (int s = T - 1; s >= 0; s--) { double b = B[(size_t)(k + 1) * T + s], c = sc[(size_t)(k + 1) * T + s], x = b > -1e17 && c > -1e17 ? b + c : NI, tot = NI;
            for (int m = 0; m < M; m++) { f[m] = la(f[m] + lr[m], x); if (f[m] > -1e17) tot = la(tot, f[m] + lw[m]); } g[s] = tot; }
        for (int s = 0; s + L < T; s++) B[(size_t)k * T + s] = g[s + L]; }
    double Z = NI; for (int s = 0; s < T; s++) Z = la(Z, A[s] > -1e17 && B[s] > -1e17 ? A[s] + B[s] : NI);
    for (size_t i = 0; i < (size_t)K * T; i++) post[i] = (A[i] > -1e17 && B[i] > -1e17) ? A[i] + B[i] - Z : NI;
    return Z;
}

// same recursion in scaled linear arithmetic, about ten times faster. Falls back to the log version when a row under- or overflows.
extern "C" double fwdbwd_fast(int K, int T, const double* sc, const int* Ls, int M, const double* lw, const double* lr, double* post) {
    vector<double> A((size_t)K * T, NI), B((size_t)K * T, NI), x(T + 1), tot(T + 1), r(M), w(M), f(M); for (int m = 0; m < M; m++) { r[m] = exp(lr[m]); w[m] = exp(lw[m]); }
    for (int s = 0; s < T; s++) A[s] = sc[s];
    for (int k = 1; k < K; k++) { const double* a = &A[(size_t)(k - 1) * T]; int L = Ls[k - 1]; double mx = NI; for (int s = 0; s < T; s++) mx = std::max(mx, a[s]); if (mx < -1e17) return fwdbwd(K, T, sc, Ls, M, lw, lr, post);
        for (int s = 0; s < T; s++) x[s] = s >= L ? exp(std::max(a[s - L] - mx, -745.0)) * (a[s - L] > -1e17) : 0;
        std::fill(f.begin(), f.end(), 0.0); for (int s = 0; s < T; s++) { double t = 0; for (int m = 0; m < M; m++) { f[m] = f[m] * r[m] + x[s]; t += w[m] * f[m]; } tot[s] = t; }
        const double* c = sc + (size_t)k * T; double* o = &A[(size_t)k * T]; for (int s = 0; s < T; s++) o[s] = tot[s] > 1e-300 && c[s] > -1e17 ? log(tot[s]) + mx + c[s] : NI; }
    for (int s = 0; s < T; s++) B[(size_t)(K - 1) * T + s] = 0;
    for (int k = K - 2; k >= 0; k--) { const double *b = &B[(size_t)(k + 1) * T], *c = sc + (size_t)(k + 1) * T; int L = Ls[k]; double mx = NI; for (int s = 0; s < T; s++) if (b[s] > -1e17 && c[s] > -1e17) mx = std::max(mx, b[s] + c[s]); if (mx < -1e17) return fwdbwd(K, T, sc, Ls, M, lw, lr, post);
        for (int s = 0; s < T; s++) x[s] = b[s] > -1e17 && c[s] > -1e17 ? exp(std::max(b[s] + c[s] - mx, -745.0)) : 0;
        std::fill(f.begin(), f.end(), 0.0); for (int s = T - 1; s >= 0; s--) { double t = 0; for (int m = 0; m < M; m++) { f[m] = f[m] * r[m] + x[s]; t += w[m] * f[m]; } tot[s] = t; }
        double* o = &B[(size_t)k * T]; for (int s = 0; s + L < T; s++) o[s] = tot[s + L] > 1e-300 ? log(tot[s + L]) + mx : NI; }
    double Z0 = 0;
    for (int k = 0; k < K; k++) { double *a = &A[(size_t)k * T], *b = &B[(size_t)k * T], *p = post + (size_t)k * T, mx = NI, z = 0; for (int s = 0; s < T; s++) { p[s] = a[s] > -1e17 && b[s] > -1e17 ? a[s] + b[s] : NI; mx = std::max(mx, p[s]); }
        if (mx < -1e17) return fwdbwd(K, T, sc, Ls, M, lw, lr, post); for (int s = 0; s < T; s++) z += p[s] > -1e17 ? exp(std::max(p[s] - mx, -745.0)) : 0; z = log(z) + mx; if (!k) Z0 = z; else if (fabs(z - Z0) > 1e-3) return fwdbwd(K, T, sc, Ls, M, lw, lr, post);
        for (int s = 0; s < T; s++) if (p[s] > -1e17) p[s] -= z; }
    return Z0;
}

// precision and log-determinant of S_t = Su + V_t for every pattern of present variables. present[np][C]; M[np][C*C][T], ld[np][T]
extern "C" void view(int C, int T, int np, const int* present, const double* Su, const double* V, float* M, float* ld) {
    for (int p = 0; p < np; p++) { int I[4], n = 0; for (int c = 0; c < C; c++) if (present[p * C + c]) I[n++] = c;
        for (int t = 0; t < T; t++) { double A[4][8]; double det = 0; for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { A[i][j] = Su[I[i] * C + I[j]] + V[(size_t)t * C * C + I[i] * C + I[j]]; A[i][n + j] = i == j; }
            for (int i = 0; i < n; i++) { det += log(A[i][i]); double q = 1 / A[i][i]; for (int j = 0; j < 2 * n; j++) A[i][j] *= q; for (int k = 0; k < n; k++) if (k != i) { double f = A[k][i]; for (int j = 0; j < 2 * n; j++) A[k][j] -= f * A[i][j]; } }
            ld[(size_t)p * T + t] = (float)det; for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) M[((size_t)p * C * C + I[i] * C + I[j]) * T + t] = (float)A[i][n + j]; } }
}
