/* SPDX-License-Identifier: GPL-2.0-or-later
 * KARTIK AI STUDIO -- (c) Kartik -- GPL-2.0-or-later (Blender-compatible).
 *
 * kartik_kernels.h -- public C ABI of the KARTIK native kernel library.
 * Loaded from Python through ctypes (see kartik/native_bridge.py). All buffers are
 * float32, C-contiguous, and caller-allocated so there is no allocation inside a kernel.
 */

#ifndef KARTIK_KERNELS_H
#define KARTIK_KERNELS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define KAS_ABI_VERSION 3

#define KAS_FEATURE_FBM      (1 << 0)
#define KAS_FEATURE_WORLEY   (1 << 1)
#define KAS_FEATURE_BILATERAL (1 << 2)
#define KAS_FEATURE_BOXBLUR  (1 << 3)
#define KAS_FEATURE_ACES     (1 << 4)
#define KAS_FEATURE_GGX      (1 << 5)
#define KAS_FEATURE_OPENMP   (1 << 6)
#define KAS_FEATURE_VALUE    (1 << 7)

#define KAS_WORLEY_F1     0
#define KAS_WORLEY_F2     1
#define KAS_WORLEY_F2_F1  2

/* ---- metadata ---- */
int kas_abi_version(void);
int kas_features(void);
int kas_openmp_threads(void);
const char *kas_build_info(void);

/* ---- noise ---- */
uint64_t kas_cell_hash(int64_t x, int64_t y, int64_t z, uint64_t seed);
float kas_perlin3(float x, float y, float z, uint64_t seed);
void kas_fbm(const float *points, int n, int octaves, float scale, uint64_t seed,
             float gain, float *out);
void kas_worley(const float *points, int n, float scale, uint64_t seed, int metric, float *out);
void kas_value_noise(const float *points, int n, float scale, uint64_t seed, float *out);

/* ---- colour ---- */
float kas_linear_to_srgb(float c);
void kas_tonemap_aces(const float *rgb, long pixels, float exposure, float *out);

/* ---- filters ---- */
void kas_box_blur(const float *img, int w, int h, int c, int radius, float *tmp, float *out);
void kas_bilateral(const float *img, int w, int h, int c, int radius,
                   float sigma_space, float sigma_color, float *out);

/* ---- shading ---- */
void kas_ggx_direct(const float *pos, const float *nor, const float *light,
                    const float *view, const float *base, const float *rough,
                    const float *metal, const float *light_color,
                    int n, float ambient, float *out);

#ifdef __cplusplus
}
#endif

#endif /* KARTIK_KERNELS_H */
