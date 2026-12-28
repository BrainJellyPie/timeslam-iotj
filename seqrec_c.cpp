// g++ -O3 -march=native -ffast-math -shared -fPIC seqrec_c.cpp -o seqrec_c.so
// Correlation score of a segment with a partly known reference when the known node mean and daily cycle are removed first: the hour of the first reading follows from the candidate start.
#include <vector>
#include <cmath>
#include <algorithm>
extern "C" void ncc_hour(int C, int L, int per, int h0, const float* F, const float* O, int T, const float* M, const float* W, int lo, int hi, int mino, float neff, float* out) {
    int mo = std::min(mino, L);                                                       // F, O: [hour of the first reading][variable][reading], value (0 where missing) and presence
    for (int s = lo; s < hi; s++) { int p = (h0 + s) % per; double z = 0; bool any = false; const float* k = W + s;
        for (int c = 0; c < C; c++) { const float *a = F + ((size_t)p * C + c) * L, *o = O + (size_t)c * L, *b = M + (size_t)c * T + s; float n = 0, sx = 0, sy = 0, xx = 0, yy = 0, xy = 0;
            for (int j = 0; j < L; j++) { float m = o[j] * k[j], x = a[j] * m, y = b[j] * m; n += m; sx += x; sy += y; xx += x * x; yy += y * y; xy += x * y; }
            if (n < mo) continue; double v = (xx - sx * sx / n + 1e-6) * (yy - sy * sy / n + 1e-6), q = (xy - sx * sy / n) / std::sqrt(std::max(v, 1e-12)); z += std::atanh(std::max(std::min(q, .9999), -.9999)) * std::sqrt(std::max(n / (double)neff - 1, .1)); any = true; }
        out[s] = any ? (float)z : -9.f; }
}
