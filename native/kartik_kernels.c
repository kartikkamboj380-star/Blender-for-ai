/* SPDX-License-Identifier: GPL-2.0-or-later
 * KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
 *
 * kartik_kernels.c -- portable C11 kernels for KARTIK AI STUDIO.
 *
 * Deliberately a *plain C ABI* compiled into a shared library and called through ctypes:
 * it needs no CPython development headers, so `make native` succeeds on any machine with a
 * compiler, and the same binary can be reused by other tools. A thin CPython wrapper is
 * provided in kartik_native.c and is only built when <Python.h> is available.
 *
 * Every kernel has a bit-comparable numpy reference implementation in
 * kartik/procedural.py and kartik/materials.py -- the test suite asserts they agree, so the
 * fallback path is guaranteed correct even where this library cannot be built.
 */

#include "kartik_kernels.h"

#include <math.h>
#include <string.h>

#if defined(_OPENMP)
#include <omp.h>
#define KAS_OMP 1
#else
#define KAS_OMP 0
#define omp_get_max_threads() 1
#endif

/* ------------------------------------------------------------- hash lattice */

static inline uint64_t mix64(uint64_t x)
{
    uint64_t z = x + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline float hash_unit(uint64_t h)
{
    return (float)((h & 0xFFFFFFu) * (1.0f / 16777216.0f));
}

uint64_t kas_cell_hash(int64_t x, int64_t y, int64_t z, uint64_t seed)
{
    return mix64(((uint64_t)x * 0x9E3779B97F4A7C15ULL) ^
                 ((uint64_t)y * 0xC2B2AE3D27D4EB5FULL) ^
                 ((uint64_t)z * 0x165667B19E3779F9ULL) ^ seed);
}

static inline float fade(float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); }

static inline void grad3(uint64_t h, float *gx, float *gy, float *gz)
{
    static const float G[12][3] = {
        { 1, 1, 0}, {-1, 1, 0}, { 1,-1, 0}, {-1,-1, 0},
        { 1, 0, 1}, {-1, 0, 1}, { 1, 0,-1}, {-1, 0,-1},
        { 0, 1, 1}, { 0,-1, 1}, { 0, 1,-1}, { 0,-1,-1}};
    const float *g = G[h % 12u];
    *gx = g[0]; *gy = g[1]; *gz = g[2];
}

float kas_perlin3(float x, float y, float z, uint64_t seed)
{
    int64_t ix = (int64_t)floorf(x), iy = (int64_t)floorf(y), iz = (int64_t)floorf(z);
    float fx = x - (float)ix, fy = y - (float)iy, fz = z - (float)iz;
    float ux = fade(fx), uy = fade(fy), uz = fade(fz);
    float acc = 0.0f;
    for (int dz = 0; dz < 2; dz++)
        for (int dy = 0; dy < 2; dy++)
            for (int dx = 0; dx < 2; dx++) {
                float gx, gy, gz;
                grad3(kas_cell_hash(ix + dx, iy + dy, iz + dz, seed), &gx, &gy, &gz);
                float wx = dx ? ux : 1.0f - ux;
                float wy = dy ? uy : 1.0f - uy;
                float wz = dz ? uz : 1.0f - uz;
                acc += wx * wy * wz * (gx * (fx - dx) + gy * (fy - dy) + gz * (fz - dz));
            }
    float v = acc * 1.9f;
    return v < -1.0f ? -1.0f : (v > 1.0f ? 1.0f : v);
}

/* ------------------------------------------------------------- noise fields */

void kas_fbm(const float *points, int n, int octaves, float scale, uint64_t seed,
             float gain, float *out)
{
    if (octaves < 1) octaves = 1;
    if (octaves > 16) octaves = 16;
    if (gain <= 0.0f) gain = 0.5f;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        const float *p = points + (size_t)i * 3;
        float amp = 1.0f, freq = scale, total = 0.0f, norm = 0.0f;
        for (int o = 0; o < octaves; o++) {
            float v = kas_perlin3(p[0] * freq, p[1] * freq, p[2] * freq,
                                  seed + (uint64_t)(o * 7919));
            total += amp * (v * 0.5f + 0.5f);
            norm += amp;
            amp *= gain;
            freq *= 2.0f;
        }
        out[i] = total / (norm > 0.0f ? norm : 1.0f);
    }
}

void kas_worley(const float *points, int n, float scale, uint64_t seed, int metric, float *out)
{
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        const float *p = points + (size_t)i * 3;
        float px = p[0] * scale, py = p[1] * scale, pz = p[2] * scale;
        int64_t cx = (int64_t)floorf(px), cy = (int64_t)floorf(py), cz = (int64_t)floorf(pz);
        float f1 = 1e30f, f2 = 1e30f;
        for (int dz = -1; dz <= 1; dz++)
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    int64_t ax = cx + dx, ay = cy + dy, az = cz + dz;
                    uint64_t h = kas_cell_hash(ax, ay, az, seed);
                    float fx = (float)ax + hash_unit(h);
                    float fy = (float)ay + hash_unit(kas_cell_hash(ax, ay, az, seed + 11u));
                    float fz = (float)az + hash_unit(kas_cell_hash(ax, ay, az, seed + 23u));
                    float ex = fx - px, ey = fy - py, ez = fz - pz;
                    float d = sqrtf(ex * ex + ey * ey + ez * ez);
                    if (d < f1) { f2 = f1; f1 = d; }
                    else if (d < f2) { f2 = d; }
                }
        float v = (metric == KAS_WORLEY_F2) ? f2
                  : (metric == KAS_WORLEY_F2_F1) ? (f2 - f1)
                  : f1;
        v *= 2.0f;
        out[i] = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
    }
}

void kas_value_noise(const float *points, int n, float scale, uint64_t seed, float *out)
{
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        const float *p = points + (size_t)i * 3;
        float x = p[0] * scale, y = p[1] * scale, z = p[2] * scale;
        int64_t ix = (int64_t)floorf(x), iy = (int64_t)floorf(y), iz = (int64_t)floorf(z);
        float fx = fade(x - ix), fy = fade(y - iy), fz = fade(z - iz);
        float acc = 0.0f;
        for (int dz = 0; dz < 2; dz++)
            for (int dy = 0; dy < 2; dy++)
                for (int dx = 0; dx < 2; dx++) {
                    float w = (dx ? fx : 1 - fx) * (dy ? fy : 1 - fy) * (dz ? fz : 1 - fz);
                    acc += w * hash_unit(kas_cell_hash(ix + dx, iy + dy, iz + dz, seed));
                }
        out[i] = acc;
    }
}

/* ------------------------------------------------------------- colour */

float kas_linear_to_srgb(float c)
{
    c = c < 0.0f ? 0.0f : (c > 1.0f ? 1.0f : c);
    if (c <= 0.0031308f) return c * 12.92f;
    return 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

static inline float clampf(float v, float lo, float hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline float aces_rct(float x)
{
    float v = (x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

void kas_tonemap_aces(const float *rgb, long pixels, float exposure, float *out)
{
    /* Mirrors _ACES_MAT_IN/_ACES_MAT_OUT in kartik/mathx.py. tests/test_native_parity.py
     * compares the two implementations on random HDR data, so they cannot drift silently. */
    static const float MI[3][3] = {{0.59719f,0.35458f,0.04823f},
                                   {0.07600f,0.90834f,0.01566f},
                                   {0.02840f,0.13383f,0.83777f}};
    static const float MO[3][3] = {{1.60475f,-0.53108f,-0.07284f},
                                   {-0.10208f,1.10813f,-0.00649f},
                                   {-0.00322f,-0.72768f,1.73090f}};
    float mul = powf(2.0f, exposure);
#pragma omp parallel for schedule(static)
    for (long p = 0; p < pixels; p++) {
        const float *v = rgb + p * 3;
        float t[3], o[3];
        /* Narkowicz order: mat_in -> RRT/ODT fit -> mat_out -> saturate. Applying the fit
         * a second time after mat_out clips neutral greys' blue channel to ~0. */
        for (int c = 0; c < 3; c++)
            t[c] = (MI[c][0] * v[0] + MI[c][1] * v[1] + MI[c][2] * v[2]) * mul;
        for (int c = 0; c < 3; c++)
            t[c] = aces_rct(t[c]);
        for (int c = 0; c < 3; c++)
            o[c] = kas_linear_to_srgb(clampf(MO[c][0] * t[0] + MO[c][1] * t[1] + MO[c][2] * t[2], 0.0f, 1.0f));
        memcpy(out + p * 3, o, sizeof(o));
    }
}

/* ------------------------------------------------------------- filters */

/* Mirror-reflect an index into [0, span).
 *
 * The kernels used to fold a single time (`if (i < 0) i = -i; else if (i >= span) i = 2*(span-1)-i;`)
 * which is only valid when span > radius. For a 1-pixel-tall strip with radius 2 the second branch
 * yields a negative index and the loop read outside the buffer -- garbage/NaN output, and a heap
 * overread waiting to segfault on a different allocation. Fold until in range, then clamp. */
static inline int kas_reflect(int i, int span)
{
    if (span <= 1) return 0;
    while (i < 0 || i >= span) {
        if (i < 0) i = -i;
        if (i >= span) i = 2 * (span - 1) - i;
    }
    return i;
}

void kas_box_blur(const float *img, int w, int h, int c, int radius, float *tmp, float *out)
{
    if (radius < 1) radius = 1;
    const float inv = 1.0f / (float)(2 * radius + 1);
    for (int axis = 0; axis < 2; axis++) {
        const float *in = axis ? tmp : img;
        float *o = axis ? out : tmp;
        /* axis 0 walks along x inside a row, axis 1 walks along y */
        int span = axis ? h : w;
        int other = axis ? w : h;
#pragma omp parallel for schedule(static)
        for (int line = 0; line < other; line++) {
            for (int ch = 0; ch < c; ch++) {
                float sum = 0.0f;
                for (int k = -radius; k <= radius; k++) {
                    int idx = kas_reflect(k, span);
                    size_t off = axis ? ((size_t)idx * other + line)
                                      : ((size_t)line * span + idx);
                    sum += in[off * c + ch];
                }
                for (int i = 0; i < span; i++) {
                    size_t cur = axis ? ((size_t)i * other + line) : ((size_t)line * span + i);
                    o[cur * c + ch] = sum * inv;
                    int add = kas_reflect(i + radius + 1, span);
                    int sub = kas_reflect(i - radius, span);
                    size_t oa = axis ? ((size_t)add * other + line) : ((size_t)line * span + add);
                    size_t ob = axis ? ((size_t)sub * other + line) : ((size_t)line * span + sub);
                    sum += in[oa * c + ch] - in[ob * c + ch];
                }
            }
        }
    }
}

void kas_bilateral(const float *img, int w, int h, int c, int radius,
                   float sigma_space, float sigma_color, float *out)
{
    if (radius < 1) radius = 1;
    if (c < 1) c = 1;
    if (c > 4) c = 4;          /* acc[] is a 4-channel stack buffer */
    const float i2ss = 1.0f / (2.0f * sigma_space * sigma_space);
    const float i2sc = 1.0f / (2.0f * sigma_color * sigma_color);
#pragma omp parallel for schedule(static)
    for (int y = 0; y < h; y++) {
        float acc[4];
        for (int x = 0; x < w; x++) {
            const float *ce = img + ((size_t)y * w + x) * c;
            for (int ch = 0; ch < c; ch++) acc[ch] = 0.0f;
            float wsum = 0.0f;
            for (int dy = -radius; dy <= radius; dy++) {
                int yy = kas_reflect(y + dy, h);
                for (int dx = -radius; dx <= radius; dx++) {
                    int xx = kas_reflect(x + dx, w);
                    const float *nb = img + ((size_t)yy * w + xx) * c;
                    float d2 = 0.0f;
                    for (int ch = 0; ch < c; ch++) { float t = nb[ch] - ce[ch]; d2 += t * t; }
                    float weight = expf(-(float)(dx * dx + dy * dy) * i2ss - d2 * i2sc);
                    wsum += weight;
                    for (int ch = 0; ch < c; ch++) acc[ch] += nb[ch] * weight;
                }
            }
            float *o = out + ((size_t)y * w + x) * c;
            if (wsum < 1e-9f) { memcpy(o, ce, sizeof(float) * (size_t)c); }
            else { for (int ch = 0; ch < c; ch++) o[ch] = acc[ch] / wsum; }
        }
    }
}

/* ------------------------------------------------------------- shading */

/* Vectorised GGX direct lighting for the built-in preview renderer.
 * n: number of shading points. Buffers are interleaved float32 xyz.
 * Returns linear RGB in `out`. */
void kas_ggx_direct(const float *pos, const float *nor, const float *light,
                    const float *view, const float *base, const float *rough,
                    const float *metal, const float *light_color,
                    int n, float ambient, float *out)
{
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        const float *N = nor + i * 3;
        const float *L = light + i * 3;
        const float *V = view + i * 3;
        float nl = sqrtf(L[0]*L[0] + L[1]*L[1] + L[2]*L[2]);
        float nv = sqrtf(V[0]*V[0] + V[1]*V[1] + V[2]*V[2]);
        if (nl < 1e-9f || nv < 1e-9f) { memcpy(out + i * 3, base + i * 3, sizeof(float) * 3); continue; }
        float Lx = L[0]/nl, Ly = L[1]/nl, Lz = L[2]/nl;
        float Vx = V[0]/nv, Vy = V[1]/nv, Vz = V[2]/nv;
        float ndl = N[0]*Lx + N[1]*Ly + N[2]*Lz;
        float ndv = N[0]*Vx + N[1]*Vy + N[2]*Vz;
        if (ndl < 0.0f) ndl = 0.0f;
        if (ndv < 1e-4f) ndv = 1e-4f;
        float Hx = Lx + Vx, Hy = Ly + Vy, Hz = Lz + Vz;
        float hn = sqrtf(Hx*Hx + Hy*Hy + Hz*Hz);
        if (hn < 1e-9f) hn = 1e-9f;
        Hx /= hn; Hy /= hn; Hz /= hn;
        float ndh = N[0]*Hx + N[1]*Hy + N[2]*Hz; if (ndh < 0.0f) ndh = 0.0f;
        float vdh = Vx*Hx + Vy*Hy + Vz*Hz; if (vdh < 0.0f) vdh = 0.0f;
        float a = rough[i] * rough[i]; if (a < 0.0004f) a = 0.0004f;
        float a2 = a * a;
        float d = ndh * ndh * (a2 - 1.0f) + 1.0f;
        float D = a2 / (3.14159265f * d * d + 1e-7f);
        float k = (a + 1.0f) * (a + 1.0f) * 0.125f;
        float G = (ndv / (ndv * (1.0f - k) + k)) * (ndl / (ndl * (1.0f - k) + k));
        float m = metal[i];
        for (int ch = 0; ch < 3; ch++) {
            float b = base[i * 3 + ch];
            float f0 = (m > 0.5f) ? b : (0.016f + 0.08f * 0.5f);
            float fm = f0 + (1.0f - f0) * powf(1.0f - vdh, 5.0f);
            float kd = (1.0f - fm) * (1.0f - m);
            float spec = D * G * fm * ndl * 0.25f / (4.0f * ndv * (ndl > 1e-4f ? ndl : 1e-4f)) * 0.5f;
            float lc = light_color ? light_color[ch] : 1.0f;
            out[i * 3 + ch] = (b * kd * ndl + spec * lc) * lc + ambient * b;
        }
    }
}

/* ------------------------------------------------------------- metadata */

int kas_abi_version(void) { return KAS_ABI_VERSION; }

int kas_openmp_threads(void) { return omp_get_max_threads(); }

int kas_features(void)
{
    int f = KAS_FEATURE_FBM | KAS_FEATURE_WORLEY | KAS_FEATURE_BILATERAL |
            KAS_FEATURE_BOXBLUR | KAS_FEATURE_ACES | KAS_FEATURE_GGX | KAS_FEATURE_VALUE;
    if (KAS_OMP) f |= KAS_FEATURE_OPENMP;
    return f;
}

const char *kas_build_info(void)
{
    return "kartik_kernels C11 gcc " __VERSION__;
}
