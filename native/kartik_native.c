/* SPDX-License-Identifier: GPL-2.0-or-later
 * KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
 *
 * kartik_native.c -- performance kernels for procedural textures and the post chain.
 *
 * ABI: float32 buffers go in and come back as Python bytes objects, so we never need the
 * numpy C headers and there is no per-element Python object churn. Callers wrap the result
 * with numpy.frombuffer(). Every kernel here has an identical-semantics numpy reference
 * implementation (kartik/procedural.py, kartik/post.py) used when the extension is absent.
 *
 * Build: ./build.sh   or   python setup.py build_ext --inplace
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

/* ---------------------------------------------------------------- hashing */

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

static inline float fade(float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); }

static void grad3(uint64_t h, float *gx, float *gy, float *gz)
{
    static const float G[12][3] = {
        { 1, 1, 0}, {-1, 1, 0}, { 1,-1, 0}, {-1,-1, 0},
        { 1, 0, 1}, {-1, 0, 1}, { 1, 0,-1}, {-1, 0,-1},
        { 0, 1, 1}, { 0,-1, 1}, { 0, 1,-1}, { 0,-1,-1}};
    int i = (int)(h % 12u);
    *gx = G[i][0]; *gy = G[i][1]; *gz = G[i][2];
}

static inline uint64_t cell_hash(int64_t x, int64_t y, int64_t z, uint64_t seed)
{
    return mix64(((uint64_t)x * 0x9E3779B97F4A7C15ULL) ^
                 ((uint64_t)y * 0xC2B2AE3D27D4EB5FULL) ^
                 ((uint64_t)z * 0x165667B19E3779F9ULL) ^ seed);
}

static inline float perlin3(const float *p, uint64_t seed)
{
    float x = p[0], y = p[1], z = p[2];
    int64_t ix = (int64_t)floorf(x), iy = (int64_t)floorf(y), iz = (int64_t)floorf(z);
    float fx = x - (float)ix, fy = y - (float)iy, fz = z - (float)iz;
    float ux = fade(fx), uy = fade(fy), uz = fade(fz);
    float acc = 0.0f;
    for (int dz = 0; dz < 2; dz++)
        for (int dy = 0; dy < 2; dy++)
            for (int dx = 0; dx < 2; dx++) {
                uint64_t h = cell_hash(ix + dx, iy + dy, iz + dz, seed);
                float gx, gy, gz;
                grad3(h, &gx, &gy, &gz);
                float wx = dx ? ux : 1.0f - ux;
                float wy = dy ? uy : 1.0f - uy;
                float wz = dz ? uz : 1.0f - uz;
                acc += wx * wy * wz * (gx * (fx - dx) + gy * (fy - dy) + gz * (fz - dz));
            }
    float v = acc * 1.9f;
    return v < -1.0f ? -1.0f : (v > 1.0f ? 1.0f : v);
}

/* ---------------------------------------------------------------- kernels */

/* fbm(points_bytes_f32_Nx3, n, octaves, scale, seed, gain) -> bytes f32 of length n */
static PyObject *k_fbm(PyObject *self, PyObject *args)
{
    Py_buffer points;
    int n, octaves;
    double scale, gain;
    long long seed;
    if (!PyArg_ParseTuple(args, "O*iiLdd", &points, &n, &octaves, &seed, &scale, &gain))
        return NULL;
    if (points.len < (Py_ssize_t)n * 3 * 4) {
        PyBuffer_Release(&points);
        PyErr_SetString(PyExc_ValueError, "fbm: points buffer shorter than n*3 float32");
        return NULL;
    }
    if (octaves < 1) octaves = 1;
    if (octaves > 16) octaves = 16;
    const float *src = (const float *)points.buf;
    PyObject *out = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)n * 4);
    if (!out) { PyBuffer_Release(&points); return NULL; }
    float *dst = (float *)PyBytes_AS_STRING(out);
    uint64_t sd = (uint64_t)seed;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        float amp = 1.0f, freq = (float)scale, total = 0.0f, norm = 0.0f;
        const float *p = src + (Py_ssize_t)i * 3;
        for (int o = 0; o < octaves; o++) {
            float q[3] = { p[0] * freq, p[1] * freq, p[2] * freq };
            total += amp * (perlin3(q, sd + (uint64_t)(o * 7919)) * 0.5f + 0.5f);
            norm += amp;
            amp *= (float)gain;
            freq *= 2.0f;
        }
        dst[i] = total / (norm > 0.0f ? norm : 1.0f);
    }
    PyBuffer_Release(&points);
    return out;
}

/* worley(points_bytes, n, scale, seed, metric) -> bytes f32 */
static PyObject *k_worley(PyObject *self, PyObject *args)
{
    Py_buffer points;
    int n, metric;
    double scale;
    long long seed;
    if (!PyArg_ParseTuple(args, "O*idLi", &points, &n, &scale, &seed, &metric))
        return NULL;
    const float *src = (const float *)points.buf;
    PyObject *out = PyBytes_FromStringAndSize(NULL, (Py_ssize_t)n * 4);
    if (!out) { PyBuffer_Release(&points); return NULL; }
    float *dst = (float *)PyBytes_AS_STRING(out);
    uint64_t sd = (uint64_t)seed;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        float px = src[i * 3] * (float)scale;
        float py = src[i * 3 + 1] * (float)scale;
        float pz = src[i * 3 + 2] * (float)scale;
        int64_t cx = (int64_t)floorf(px), cy = (int64_t)floorf(py), cz = (int64_t)floorf(pz);
        float f1 = 1e30f, f2 = 1e30f;
        for (int dz = -1; dz <= 1; dz++)
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    uint64_t h = cell_hash(cx + dx, cy + dy, cz + dz, sd);
                    float fx = (float)(cx + dx) + hash_unit(h);
                    float fy = (float)(cy + dy) + hash_unit(cell_hash(cx + dx, cy + dy, cz + dz, sd + 11u));
                    float fz = (float)(cz + dz) + hash_unit(cell_hash(cx + dx, cy + dy, cz + dz, sd + 23u));
                    float ex = fx - px, ey = fy - py, ez = fz - pz;
                    float d = sqrtf(ex * ex + ey * ey + ez * ez);
                    if (d < f1) { f2 = f1; f1 = d; }
                    else if (d < f2) f2 = d;
                }
        float v = (metric == 1) ? f2 : (metric == 2 ? (f2 - f1) : f1);
        v *= 2.0f;
        dst[i] = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
    }
    PyBuffer_Release(&points);
    return out;
}

static inline float lin2srgb(float c)
{
    if (c <= 0.0031308f) return c * 12.92f;
    return 1.055f * powf(c, 1.0f / 2.4f) - 0.055f;
}

static inline float aces_rct(float x)
{
    float v = (x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f);
    return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
}

/* tonemap_aces(rgb_bytes, pixel_count, exposure) -> bytes (display 0..1) */
static PyObject *k_tonemap_aces(PyObject *self, PyObject *args)
{
    Py_buffer img;
    Py_ssize_t pixels;
    double exposure;
    if (!PyArg_ParseTuple(args, "O*nd", &img, &pixels, &exposure))
        return NULL;
    const float *src = (const float *)img.buf;
    PyObject *out = PyBytes_FromStringAndSize(NULL, pixels * 3 * 4);
    if (!out) { PyBuffer_Release(&img); return NULL; }
    float *dst = (float *)PyBytes_AS_STRING(out);
    float mul = powf(2.0f, (float)exposure);
    static const float MI[3][3] = {{0.59719f,0.35458f,0.04823f},{0.07600f,0.90834f,0.01566f},{0.02840f,0.13383f,0.83777f}};
    static const float MO[3][3] = {{1.60475f,-0.53108f,-0.07284f},{-0.10208f,1.10813f,-0.00649f},{-0.00322f,-0.72768f,0.73416f}};
#pragma omp parallel for schedule(static)
    for (Py_ssize_t p = 0; p < pixels; p++) {
        const float *v = src + p * 3;
        float t[3], o[3];
        for (int c = 0; c < 3; c++)
            t[c] = aces_rct((MI[c][0] * v[0] + MI[c][1] * v[1] + MI[c][2] * v[2]) * mul);
        for (int c = 0; c < 3; c++)
            o[c] = lin2srgb(aces_rct(MO[c][0] * t[0] + MO[c][1] * t[1] + MO[c][2] * t[2]));
        memcpy(dst + p * 3, o, sizeof(o));
    }
    PyBuffer_Release(&img);
    return out;
}

/* box_blur(rgb_bytes, w, h, channels, radius) -> bytes */
static PyObject *k_box_blur(PyObject *self, PyObject *args)
{
    Py_buffer img;
    int w, h, c, r;
    if (!PyArg_ParseTuple(args, "O*iiii", &img, &w, &h, &c, &r))
        return NULL;
    if (r < 1) r = 1;
    Py_ssize_t n = (Py_ssize_t)w * h * c;
    const float *src = (const float *)img.buf;
    float *tmp = (float *)PyMem_Malloc(sizeof(float) * (size_t)n);
    PyObject *out = PyBytes_FromStringAndSize(NULL, n * 4);
    if (!tmp || !out) { PyMem_Free(tmp); PyBuffer_Release(&img); Py_XDECREF(out); return PyErr_NoMemory(); }
    float *dst = (float *)PyBytes_AS_STRING(out);
    float inv = 1.0f / (float)(2 * r + 1);
    for (int axis = 0; axis < 2; axis++) {
        const float *in = axis ? tmp : src;
        float *o = axis ? dst : tmp;
        int span = axis ? h : w;      /* axis 0 varies x (row), axis 1 varies y (column) */
        int other = axis ? w : h;
#pragma omp parallel for schedule(static)
        for (int line = 0; line < other; line++) {
            for (int ch = 0; ch < c; ch++) {
                float sum = 0.0f;
                for (int k = -r; k <= r; k++) {
                    int idx = k < 0 ? -k : (k >= span ? 2 * (span - 1) - k : k);
                    Py_ssize_t off = axis ? ((Py_ssize_t)idx * other + line) : ((Py_ssize_t)line * span + idx);
                    sum += in[off * c + ch];
                }
                for (int i = 0; i < span; i++) {
                    Py_ssize_t cur = axis ? ((Py_ssize_t)i * other + line) : ((Py_ssize_t)line * span + i);
                    o[cur * c + ch] = sum * inv;
                    int add = i + r + 1, sub = i - r;
                    if (add >= span) add = 2 * (span - 1) - add;
                    if (sub < 0) sub = -sub;
                    Py_ssize_t oa = axis ? ((Py_ssize_t)add * other + line) : ((Py_ssize_t)line * span + add);
                    Py_ssize_t ob = axis ? ((Py_ssize_t)sub * other + line) : ((Py_ssize_t)line * span + sub);
                    sum += in[oa * c + ch] - in[ob * c + ch];
                }
            }
        }
    }
    PyMem_Free(tmp);
    PyBuffer_Release(&img);
    return out;
}

/* denoise_bilateral(rgb_bytes, w, h, c, radius, sigma_space, sigma_color) -> bytes */
static PyObject *k_bilateral(PyObject *self, PyObject *args)
{
    Py_buffer img;
    int w, h, c, r;
    double ss, sc;
    if (!PyArg_ParseTuple(args, "O*iiidd", &img, &w, &h, &c, &r, &ss, &sc))
        return NULL;
    if (r < 1) r = 1;
    Py_ssize_t n = (Py_ssize_t)w * h * c;
    const float *src = (const float *)img.buf;
    PyObject *out = PyBytes_FromStringAndSize(NULL, n * 4);
    if (!out) { PyBuffer_Release(&img); return PyErr_NoMemory(); }
    float *dst = (float *)PyBytes_AS_STRING(out);
    float i2ss = 1.0f / (2.0f * (float)ss * (float)ss);
    float i2sc = 1.0f / (2.0f * (float)sc * (float)sc);
    float acc[4];
#pragma omp parallel for schedule(static) private(acc)
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            const float *ce = src + ((Py_ssize_t)y * w + x) * c;
            for (int ch = 0; ch < c; ch++) acc[ch] = 0.0f;
            float wsum = 0.0f;
            for (int dy = -r; dy <= r; dy++) {
                int yy = y + dy;
                if (yy < 0) yy = -yy; else if (yy >= h) yy = 2 * (h - 1) - yy;
                for (int dx = -r; dx <= r; dx++) {
                    int xx = x + dx;
                    if (xx < 0) xx = -xx; else if (xx >= w) xx = 2 * (w - 1) - xx;
                    const float *nb = src + ((Py_ssize_t)yy * w + xx) * c;
                    float d2 = 0.0f;
                    for (int ch = 0; ch < c; ch++) { float t = nb[ch] - ce[ch]; d2 += t * t; }
                    float weight = expf(-(float)(dx * dx + dy * dy) * i2ss - d2 * i2sc);
                    wsum += weight;
                    for (int ch = 0; ch < c; ch++) acc[ch] += nb[ch] * weight;
                }
            }
            float *o = dst + ((Py_ssize_t)y * w + x) * c;
            if (wsum < 1e-9f) memcpy(o, ce, sizeof(float) * (size_t)c);
            else for (int ch = 0; ch < c; ch++) o[ch] = acc[ch] / wsum;
        }
    }
    PyBuffer_Release(&img);
    return out;
}

/* ---------------------------------------------------------------- module */

static PyMethodDef Methods[] = {
    {"fbm", k_fbm, METH_VARARGS, "fBm Perlin noise field over Nx3 float32 points."},
    {"worley", k_worley, METH_VARARGS, "Worley/Voronoi distance field (metric 0=f1,1=f2,2=f2-f1)."},
    {"tonemap_aces", k_tonemap_aces, METH_VARARGS, "ACES filmic tonemap of linear RGB."},
    {"box_blur", k_box_blur, METH_VARARGS, "Separable box blur over an RGB(A) float32 image."},
    {"denoise_bilateral", k_bilateral, METH_VARARGS, "Edge-preserving bilateral denoiser."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "kartik_native",
    "KARTIK AI STUDIO native kernels (GPL-2.0-or-later).", -1, Methods, NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit_kartik_native(void)
{
    PyObject *m = PyModule_Create(&moduledef);
    if (!m) return NULL;
    PyModule_AddStringConstant(m, "__version__", "1.0.0");
    PyModule_AddStringConstant(m, "compiler", __VERSION__);
    PyModule_AddIntConstant(m, "sizeof_float", (int)sizeof(float));
#if defined(_OPENMP)
    PyModule_AddIntConstant(m, "openmp_threads", omp_get_max_threads());
#else
    PyModule_AddIntConstant(m, "openmp_threads", 1);
#endif
    return m;
}
