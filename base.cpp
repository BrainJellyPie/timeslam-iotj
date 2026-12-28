// Kernels of the comparison methods.  g++ -O3 -march=native -fopenmp-simd -shared -fPIC base.cpp -o base.so
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
using std::vector;

// Missing readings are found by their bit pattern and sums are kept in double precision, so that the result does not depend on the compiler options (-ffast-math removes tests such as a != a).
static inline bool miss(float a) { uint32_t u; std::memcpy(&u, &a, 4); return (u & 0x7fffffffu) > 0x7f800000u; }

// normalised correlation of a segment (NaN allowed) with a partly known reference; z = atanh(r) sqrt(n/neff - 1); positions with fewer than mino known steps get -9
extern "C" void ncc_ref(int C, int L, const float* y, int T, const float* M, const unsigned char* W, int lo, int hi, int mino, float neff, float* out) {
    int mo = std::min(mino, L), w = hi - lo; if (w <= 0) return;
    vector<double> z(w, 0), sx(w), sy(w), xx(w), yy(w), xy(w), n(w); vector<unsigned char> any(w, 0);
    for (int c = 0; c < C; c++) { const float* R = M + (size_t)c * T; for (auto* v : {&sx, &sy, &xx, &yy, &xy, &n}) std::fill(v->begin(), v->end(), 0.0);
        double *px = sx.data(), *py = sy.data(), *pxx = xx.data(), *pyy = yy.data(), *pxy = xy.data(), *pn = n.data();
        for (int j = 0; j < L; j++) { float a_ = y[j * C + c]; if (miss(a_)) continue; double a = a_; const float* r = R + j + lo; const unsigned char* k = W + j + lo;
            #pragma omp simd
            for (int s = 0; s < w; s++) { double m = k[s], b = r[s] * m; pn[s] += m; px[s] += a * m; py[s] += b; pxx[s] += a * a * m; pyy[s] += b * b; pxy[s] += a * b; } }
        for (int s = 0; s < w; s++) { if (n[s] < mo) continue; double v = (xx[s] - sx[s] * sx[s] / n[s] + 1e-6) * (yy[s] - sy[s] * sy[s] / n[s] + 1e-6), q = (xy[s] - sx[s] * sy[s] / n[s]) / std::sqrt(std::max(v, 1e-12)); z[s] += std::atanh(std::max(std::min(q, 0.9999), -0.9999)) * std::sqrt(std::max(n[s] / neff - 1, 0.1)); any[s] = 1; } }
    for (int s = 0; s < w; s++) out[lo + s] = any[s] ? (float)z[s] : -9.f;
}

// best relative offset of every pair of segments from different nodes, and its score (same score as above, summed over the variables)
extern "C" void allpairs(int K, int C, const int* st, const int* Ls, const int* nid, const float* X, int mino, float neff, float* Sc, int* Of) {
    size_t n_ = st[K - 1] + Ls[K - 1]; vector<vector<double>> V(C, vector<double>(n_)), O(C, vector<double>(n_));
    for (int c = 0; c < C; c++) for (size_t t = 0; t < n_; t++) { float a = X[t * C + c]; bool m = miss(a); V[c][t] = m ? 0 : a; O[c][t] = m ? 0 : 1; }
    for (int i = 0; i < K; i++) for (int j = i + 1; j < K; j++) {
        Sc[(size_t)i * K + j] = Sc[(size_t)j * K + i] = 0; if (nid[i] == nid[j]) continue;
        int La = Ls[i], Lb = Ls[j], mo = std::min(mino, std::min(La, Lb)), bo = 0; double best = -1e9;
        for (int o = -(Lb - mo); o <= La - mo; o++) { int s = std::max(0, o), e = std::min(La, o + Lb); double z = 0;
            for (int c = 0; c < C; c++) { const double *a = V[c].data() + st[i], *b = V[c].data() + st[j] - o, *p = O[c].data() + st[i], *q = O[c].data() + st[j] - o; double sa = 0, sb = 0, aa = 0, bb = 0, ab = 0, m = 0;
                #pragma omp simd reduction(+:sa,sb,aa,bb,ab,m)
                for (int t = s; t < e; t++) { double k = p[t] * q[t], x = a[t] * k, y = b[t] * k; sa += x; sb += y; aa += x * x; bb += y * y; ab += x * y; m += k; }
                if (m < 4) continue; double v = (aa - sa * sa / m + 1e-6) * (bb - sb * sb / m + 1e-6), r = std::max(std::min((ab - sa * sb / m) / std::sqrt(std::max(v, 1e-12)), 0.9999), -0.9999); z += std::atanh(r) * std::sqrt(std::max(m / neff - 1, 0.1)); }
            if (z > best) { best = z; bo = o; } }
        Sc[(size_t)i * K + j] = Sc[(size_t)j * K + i] = (float)best; Of[(size_t)i * K + j] = bo; Of[(size_t)j * K + i] = -bo; }
}

// running sums for embedding similarity: S[s] = sum_j <z[j], R[s+j]>, n[s] = number of known steps
extern "C" void dot_ref(int D, int L, const float* z, int T, const float* R, const unsigned char* W, int lo, int hi, float* S, float* n) {
    for (int s = lo; s < hi; s++) { float a = 0, m = 0; for (int j = 0; j < L; j++) if (W[s + j]) { const float *p = z + j * D, *q = R + (size_t)(s + j) * D; float d = 0;
        #pragma omp simd reduction(+:d)
        for (int k = 0; k < D; k++) d += p[k] * q[k]; a += d; m += 1; } S[s] = a; n[s] = m; }
}

// open-begin open-end subsequence DTW of a segment against the known reference, per variable squared distance, Sakoe-Chiba half width b
extern "C" void dtw_ref(int C, int L, const float* y, int T, const float* M, const unsigned char* W, int b, float unk, float* out) {
    int w = 2 * b + 1; vector<float> p(w), q(w);
    for (int s = 0; s <= T - L; s++) { std::fill(p.begin(), p.end(), 1e9f);
        for (int j = 0; j < L; j++) { for (int k = 0; k < w; k++) { int t = s + j + k - b; float c = 1e9f; if (t >= 0 && t < T) { c = 0; if (W[t]) { float m = 0; for (int e = 0; e < C; e++) { float a = y[j * C + e]; if (!miss(a)) { float d = a - M[(size_t)e * T + t]; c += d * d; m += 1; } } c = m ? c / m : unk; } else c = unk; }
                float best = j == 0 ? 0.0f : 1e9f; if (j) { best = std::min(best, p[k]); if (k + 1 < w) best = std::min(best, p[k + 1]); if (k) best = std::min(best, q[k - 1]); } q[k] = best + c; } std::swap(p, q); }
        out[s] = -*std::min_element(p.begin(), p.end()); }
}
