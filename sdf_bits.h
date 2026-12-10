#ifndef CARP_SDF_BLAS_BITS_H
#define CARP_SDF_BLAS_BITS_H

#include <math.h>
#include <stdint.h>

#define CSDF_BAND  1.25
#define CSDF_APRON 0.48

/* Sign-preserving narrow-band `u8` SDF quantization (`[-1.25..+1.25]` vox -> `1..255`, `128 == 0.0`):
 *   `sdf_vox <= 0.0` ALWAYS maps to `1..128` (solid / surface)
 *   `sdf_vox >  0.0` ALWAYS maps to `129..255` (outside apron) */
static inline uint8_t csdf_encode_u8(double sdf_vox) {
    double cl = (sdf_vox < -CSDF_BAND) ? -CSDF_BAND : ((sdf_vox > CSDF_BAND) ? CSDF_BAND : sdf_vox);
    int q = (int)floor(128.0 + (cl / CSDF_BAND) * 127.0 + 0.5);
    if (q < 1)   q = 1;
    if (q > 255) q = 255;
    if (sdf_vox <= 0.0 && q > 128) q = 128;
    if (sdf_vox >  0.0 && q <= 128) q = 129;
    return (uint8_t)q;
}

static inline double csdf_decode_u8(int q) {
    if (q <= 0) return -CSDF_BAND;
    return ((double)(q & 0xFF) - 128.0) * (CSDF_BAND / 127.0);
}

static inline uint32_t csdf_pack_mat_sdf(int mat_id, double sdf_vox) {
    uint32_t m = (uint32_t)(mat_id & 0xFF);
    uint32_t q = (uint32_t)csdf_encode_u8(sdf_vox);
    return m | (q << 8u);
}

static inline uint32_t csdf_pack_deep_solid(int mat_id) {
    return (uint32_t)(mat_id & 0xFF) | (1u << 8u);
}

static inline int csdf_unpack_mat(uint32_t packed) {
    return (int)(packed & 0xFFu);
}

static inline int csdf_unpack_q8(uint32_t packed) {
    return (int)((packed >> 8u) & 0xFFu);
}

/* Smooth volume-fraction `u16` (`0..65535`) from signed distance in voxel units (`d_vox`):
 *   `d_vox <= -0.5` => `65535` (100% full cell)
 *   `d_vox ==  0.0` => `32768` (50% cut-cell surface)
 *   `d_vox >= +0.5` => `0`     (0% empty air) */
static inline int csdf_to_fill_q16(double sdf_vox) {
    double f = 0.5 - sdf_vox;
    if (f <= 0.0) return 0;
    if (f >= 1.0) return 65535;
    int q = (int)floor(f * 65535.0 + 0.5);
    return (q < 0) ? 0 : ((q > 65535) ? 65535 : q);
}

#endif /* CARP_SDF_BLAS_BITS_H */
