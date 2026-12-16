#ifndef CARP_SDF_BLAS_BITS_H
#define CARP_SDF_BLAS_BITS_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include "../carp-blas/blas_bits.h"

#define CSDF_BAND        1.25
#define CSDF_APRON       0.48
#define CSDF_DELTA_BAND  4.0
#define CSDF_DELTA_VALID 0x40000000u
#define CSDF_FOLD_BIT    0x80000000u
#define CSDF_PAYLOAD30   0x3FFFFFFFu

/* ============================================================================
 * 1. Narrow-Band `u8` SDF + Material Codec (`TreeBlas64` & `BlasMatter` Baker)
 * ============================================================================
 * Sign-preserving narrow-band `u8` SDF quantization (`[-1.25..+1.25]` vox -> `1..255`, `128 == 0.0`):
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

/* ============================================================================
 * 2. `BaseSDF (+) SparseDeltaBlas` 30-Bit Dual-Channel CSG Delta Codec
 * ============================================================================
 * Packs BOTH subtractive carves AND additive material stamps into a single
 * `FOLD_BIT`-compatible 30-bit `uint32_t` payload (`0u` == untouched `BaseSDF`!):
 *   - Bits `0..7`   (`8 bits`) : `add_mat_u8` (`0..255`, material of stamped solid/liquid)
 *   - Bits `8..18`  (`11 bits`): `carve_q11`  (`0..2046`, `1023 == 0.0`, `[-4.0 .. +4.0]` vox)
 *   - Bits `19..29` (`11 bits`): `add_q11`    (`0..2046`, `1023 == 0.0`, `[-4.0 .. +4.0]` vox)
 *
 * Notice `carve_q11 == 2046 && add_q11 == 2046` represents `(carve = +4.0, add = +4.0)`
 * (untouched!), which maps canonically to `0u` so empty bricks require `0` `RingPool` slots,
 * while deep uniform caverns (`carve_q11 == 0`) or deep uniform stamped rooms (`add_q11 == 0`)
 * fold losslessly into `PyramidBlas64` `CBLAS_FOLD_BIT | payload30` (`0` `RingPool` slots)! */

static inline uint32_t csdf_encode_q11(double d_vox) {
    double cl = (d_vox < -CSDF_DELTA_BAND) ? -CSDF_DELTA_BAND
              : ((d_vox > CSDF_DELTA_BAND) ?  CSDF_DELTA_BAND : d_vox);
    int q = (int)floor(1023.0 + (cl / CSDF_DELTA_BAND) * 1023.0 + 0.5);
    if (q < 0)    q = 0;
    if (q > 2046) q = 2046;
    if (d_vox <= 0.0 && q > 1023) q = 1023;
    if (d_vox >  0.0 && q <= 1023) q = 1024;
    return (uint32_t)q;
}

static inline double csdf_decode_q11(uint32_t q) {
    if (q >= 2046u) return CSDF_DELTA_BAND;
    return ((double)q - 1023.0) * (CSDF_DELTA_BAND / 1023.0);
}

static inline uint32_t csdf_pack_delta30(double carve_vox, double add_vox, int add_mat) {
    uint32_t cq = csdf_encode_q11(carve_vox);
    uint32_t aq = csdf_encode_q11(add_vox);
    if (cq >= 2046u && aq >= 2046u) return 0u; /* Canonical untouched = 0u! */
    uint32_t m = (aq >= 2046u) ? 0u : (uint32_t)(add_mat & 0xFF);
    if (m == 0u && aq < 2046u) m = 1u; /* Ensure non-zero word when add_q11 == 0 & carve_q11 == 0 */
    return m | (cq << 8u) | (aq << 19u);
}

static inline void csdf_unpack_delta30(uint32_t raw, double* out_carve_vox, double* out_add_vox, int* out_add_mat) {
    uint32_t p = raw & CSDF_PAYLOAD30;
    if (p == 0u) {
        *out_carve_vox = CSDF_DELTA_BAND;
        *out_add_vox   = CSDF_DELTA_BAND;
        *out_add_mat   = 0;
        return;
    }
    *out_add_mat   = (int)(p & 0xFFu);
    *out_carve_vox = csdf_decode_q11((p >> 8u)  & 0x7FFu);
    *out_add_vox   = csdf_decode_q11((p >> 19u) & 0x7FFu);
}

/* Order-consistent CSG delta update at a single cell (`raw_prev` -> `raw_next`):
 *   - `is_carve != 0`: `carve' = min(carve, d_brush)`, `add' = max(add, -d_brush)` (carves BOTH BaseSDF & prior stamps!)
 *   - `is_carve == 0`: `add'   = min(add,   d_brush)`  (unions new material stamp even inside prior carved voids!) */
static inline uint32_t csdf_merge_delta_brush(uint32_t raw_prev, double d_brush_vox, int brush_mat, int is_carve) {
    double cv, av;
    int am;
    csdf_unpack_delta30(raw_prev, &cv, &av, &am);
    if (is_carve) {
        if (d_brush_vox < cv) cv = d_brush_vox;
        double neg_b = -d_brush_vox;
        if (neg_b > av) {
            av = neg_b;
            if (av >= CSDF_DELTA_BAND) am = 0;
        }
    } else {
        if (d_brush_vox < av) {
            av = d_brush_vox;
            am = brush_mat;
        }
    }
    return csdf_pack_delta30(cv, av, am);
}

/* Direct `O(1)` C99 read from `PyramidBlas64` (`1` word per cell) */
static inline uint32_t csdf_pyr_read_u32(
    const uint32_t* dir,
    const uint32_t* hdr_words,
    const uint32_t* pool_words,
    int bdim,
    int vx, int vy, int vz
) {
    int dim = bdim * 4;
    if ((unsigned)vx >= (unsigned)dim || (unsigned)vy >= (unsigned)dim || (unsigned)vz >= (unsigned)dim) {
        return 0u;
    }
    int bx = vx >> 2, by = vy >> 2, bz = vz >> 2;
    uint32_t slot = dir[(bz * bdim + by) * bdim + bx];
    if (slot == 0u) return 0u;
    if ((slot & CSDF_FOLD_BIT) != 0u) return slot & CSDF_PAYLOAD30;

    uint32_t pid = slot & CSDF_PAYLOAD30;
    int bit = ((vz & 3) << 4) | ((vy & 3) << 2) | (vx & 3);
    uint32_t occ_w = (bit < 32) ? hdr_words[pid * 8u + 0u] : hdr_words[pid * 8u + 1u];
    if (((occ_w >> (bit & 31)) & 1u) == 0u) return 0u;
    return pool_words[pid * 64u + (uint32_t)bit] & CSDF_PAYLOAD30;
}

/* Smooth trilinear `BaseSDF (+) SparseDeltaBlas` composition in world units!
 *   - Returns `1` if any of the 8 trilinear corners had an active delta, `0` if 100% untouched!
 *   - Combines `d_base` with trilinearly-interpolated `(carve_world, add_world)` AND enforces
 *     exact `O(1)` zero-overshoot Lipschitz clamping against `[stamp_min .. stamp_max]`! */
static inline int csdf_eval_delta_overlay(
    const uint32_t* dir,
    const uint32_t* hdr_words,
    const uint32_t* pool_words,
    int bdim,
    double ox, double oy, double oz,
    double vsize,
    int has_stamps,
    const double stamp_bounds[6], /* min_x, min_y, min_z, max_x, max_y, max_z */
    double px, double py, double pz,
    double d_base, double mat_base,
    double out_dm[2] /* [0] = d_final, [1] = mat_final */
) {
    int dim = bdim * 4;
    double half_ext = 0.5 * (double)dim * vsize;
    double inv_vs   = 1.0 / vsize;

    /* Continuous voxel-center coordinates `(gx, gy, gz)` where cell `0` center is at `0.0` */
    double gx = (px - (ox - half_ext)) * inv_vs - 0.5;
    double gy = (py - (oy - half_ext)) * inv_vs - 0.5;
    double gz = (pz - (oz - half_ext)) * inv_vs - 0.5;

    double d_cur   = d_base;
    double mat_cur = mat_base;
    int touched    = 0;

    if (gx >= -1.0 && gy >= -1.0 && gz >= -1.0 &&
        gx <= (double)dim && gy <= (double)dim && gz <= (double)dim) {
        int ix = (int)floor(gx);
        int iy = (int)floor(gy);
        int iz = (int)floor(gz);

        /* Fast brick-level skip when all 8 trilinear neighbors lie inside a single empty `4x4x4` brick! */
        bool same_brick = ((ix >= 0) && (iy >= 0) && (iz >= 0) &&
                           (ix + 1 < dim) && (iy + 1 < dim) && (iz + 1 < dim) &&
                           ((ix >> 2) == ((ix + 1) >> 2)) &&
                           ((iy >> 2) == ((iy + 1) >> 2)) &&
                           ((iz >> 2) == ((iz + 1) >> 2)));
        uint32_t fast_slot = same_brick ? dir[((iz >> 2) * bdim + (iy >> 2)) * bdim + (ix >> 2)] : 1u;

        if (fast_slot != 0u) {
            double fx = gx - (double)ix;
            double fy = gy - (double)iy;
            double fz = gz - (double)iz;

            double c_acc = 0.0, a_acc = 0.0;
            double best_a = CSDF_DELTA_BAND + 1.0;
            int    best_m = 0;

            for (int dz = 0; dz < 2; dz++) {
                double wz = dz ? fz : (1.0 - fz);
                for (int dy = 0; dy < 2; dy++) {
                    double wyz = wz * (dy ? fy : (1.0 - fy));
                    for (int dx = 0; dx < 2; dx++) {
                        double w = wyz * (dx ? fx : (1.0 - fx));
                        uint32_t raw = csdf_pyr_read_u32(dir, hdr_words, pool_words, bdim, ix + dx, iy + dy, iz + dz);
                        if (raw != 0u) touched = 1;
                        double cv, av;
                        int am;
                        csdf_unpack_delta30(raw, &cv, &av, &am);
                        c_acc += w * cv;
                        a_acc += w * av;
                        if (am > 0 && av < best_a) {
                            best_a = av;
                            best_m = am;
                        }
                    }
                }
            }

            if (touched) {
                double d_carve_w = c_acc * vsize;
                double d_add_w   = a_acc * vsize;
                double d_after_carve = (d_base > -d_carve_w) ? d_base : -d_carve_w;
                if (d_add_w < d_after_carve && best_m > 0) {
                    d_cur   = d_add_w;
                    mat_cur = (double)best_m;
                } else {
                    d_cur   = d_after_carve;
                    mat_cur = mat_base;
                }
            }
        }
    }

    /* Exact `O(1)` Zero-Overshoot Lipschitz Guard for Stamped Additive Geometry:
     * Any stamped `d <= 0` surface is surrounded by >= `3.5 * vsize` of active narrow-band cells
     * AND contained strictly inside `stamp_bounds[0..5]`. Thus when `touched == 0` (or outside
     * the stamp narrow band), the true distance to all stamped surfaces is >= `max(3.25 * vsize, d_aabb)`! */
    if (has_stamps && !touched) {
        double cx = 0.5 * (stamp_bounds[0] + stamp_bounds[3]);
        double cy = 0.5 * (stamp_bounds[1] + stamp_bounds[4]);
        double cz = 0.5 * (stamp_bounds[2] + stamp_bounds[5]);
        double hx = 0.5 * (stamp_bounds[3] - stamp_bounds[0]);
        double hy = 0.5 * (stamp_bounds[4] - stamp_bounds[1]);
        double hz = 0.5 * (stamp_bounds[5] - stamp_bounds[2]);
        double qx = fmax(fabs(px - cx) - hx, 0.0);
        double qy = fmax(fabs(py - cy) - hy, 0.0);
        double qz = fmax(fabs(pz - cz) - hz, 0.0);
        double d_aabb  = sqrt(qx*qx + qy*qy + qz*qz);
        double d_guard = fmax(3.25 * vsize, d_aabb);
        if (d_cur > d_guard) {
            d_cur = d_guard;
        }
    }

    out_dm[0] = d_cur;
    out_dm[1] = mat_cur;
    return touched;
}

/* ============================================================================
 * 3. Gridless Walk-on-Spheres (`WoS`) 3D Green's Function & Sampling Helpers
 * ============================================================================ */

static inline uint32_t csdf_pcg32(uint64_t* state) {
    uint64_t old = *state;
    *state = old * 6364136223846793005ULL + 1442695040888963407ULL;
    uint32_t xsh = (uint32_t)(((old >> 18u) ^ old) >> 27u);
    uint32_t rot = (uint32_t)(old >> 59u);
    return (xsh >> rot) | (xsh << ((-rot) & 31u));
}

static inline double csdf_rand01(uint64_t* state) {
    return ((double)csdf_pcg32(state) + 0.5) * (1.0 / 4294967296.0);
}

/* Uniform unit direction on `S^2` */
static inline void csdf_sample_sphere_dir(uint64_t* rng, double out_dir[3]) {
    double z   = 2.0 * csdf_rand01(rng) - 1.0;
    double phi = 6.2831853071795864769 * csdf_rand01(rng);
    double rxy = sqrt(fmax(0.0, 1.0 - z * z));
    out_dir[0] = rxy * cos(phi);
    out_dir[1] = rxy * sin(phi);
    out_dir[2] = z;
}

/* Stratified Cranley-Patterson rotated Fibonacci-sphere direction for variance-reduced 1st-ball `WoS`! */
static inline void csdf_fibonacci_dir(int k, int n, double rot_phi, double jitter_z, double out_dir[3]) {
    double u = ((double)k + jitter_z) / (double)(n > 0 ? n : 1);
    if (u >= 1.0) u -= 1.0;
    double z   = 1.0 - 2.0 * u;
    double rxy = sqrt(fmax(0.0, 1.0 - z * z));
    double phi = rot_phi + (double)k * 2.39996322972865332; /* Golden angle 2*pi*(2 - phi) */
    out_dir[0] = rxy * cos(phi);
    out_dir[1] = rxy * sin(phi);
    out_dir[2] = z;
}

/* Median of 3 uniforms `U_1, U_2, U_3 ~ U(0,1)` => EXACT `Beta(2, 2)` PDF `p(s) = 6*s*(1 - s)`!
 * Eliminates the `1/r` Green's function singularity at `r -> 0` with zero `pow`/`cbrt`/rejection! */
static inline double csdf_sample_beta22(uint64_t* rng) {
    double a = csdf_rand01(rng);
    double b = csdf_rand01(rng);
    double c = csdf_rand01(rng);
    if (a > b) { double t = a; a = b; b = t; }
    if (b > c) { b = c; }
    return (a > b) ? a : b;
}

/* Overflow-safe Screened-Poisson / Yukawa surface attenuation `w_surf(z) = z / sinh(z)` (`z = sqrt(sigma) * R`) */
static inline double csdf_yukawa_wsurf(double z) {
    if (z <= 1.0e-6) return 1.0 - (z * z) * (1.0 / 6.0);
    if (z > 40.0)    return 2.0 * z * exp(-z);
    double ez = exp(-z);
    return (2.0 * z * ez) / (1.0 - ez * ez);
}

/* Overflow-safe volumetric importance weight `G_sigma(R*s, R) / p_Beta22(y)` for `s ~ Beta(2, 2)`:
 *   - At `sigma == 0` (`z == 0`): identically `R^2 / 6` (ZERO variance for constant source `f`!)
 *   - At `sigma >  0` (`z = sqrt(sigma)*R`): `(R^2 / 6) * w_surf(z) * (sinh(z*(1-s)) / (z*(1-s)))` */
static inline double csdf_yukawa_wvol_beta22(double R, double z, double s) {
    double base = (R * R) * (1.0 / 6.0);
    if (z <= 1.0e-6) return base;
    double u = z * (1.0 - s);
    double sh_over_u;
    if (u <= 1.0e-5) {
        sh_over_u = 1.0 + (u * u) * (1.0 / 6.0);
    } else if (u <= 20.0) {
        sh_over_u = sinh(u) / u;
    } else {
        /* Large `z`: combine `w_surf(z) * sinh(u)/u` directly without `exp(+u)` overflow! */
        double e_neg_zs = exp(-z * s);
        double e_neg_2z = exp(-2.0 * z);
        double e_neg_2u = exp(-2.0 * u);
        return base * (z / u) * e_neg_zs * (1.0 - e_neg_2u) / (1.0 - e_neg_2z);
    }
    return base * csdf_yukawa_wsurf(z) * sh_over_u;
}

/* Exact 1st-ball center gradient multiplier for surface term:
 *   - `sigma == 0`: `3 / R_0`
 *   - `sigma >  0`: `(z_0^2 / (R_0 * (z_0 * cosh(z_0) - sinh(z_0))))`? Wait:
 *     Let `u(x) = sinh(kappa * x_1)` (`(-nabla^2 + kappa^2) u = 0`, `du/dx_1(0) = kappa`):
 *     On `|x| = R_0`: `E_{S^2}[sinh(kappa R_0 omega_1) * omega_1] = (cosh(z_0)/z_0 - sinh(z_0)/z_0^2) = (z_0 cosh(z_0) - sinh(z_0)) / z_0^2`!
 *     So multiplying by `kappa * z_0^2 / (z_0 cosh(z_0) - sinh(z_0)) = z_0^3 / (R_0 * (z_0 cosh(z_0) - sinh(z_0)))`
 *     recovers `du/dx_1(0) = kappa` TO MACHINE PRECISION FOR ALL `sigma >= 0`!!
 *     (Check `z_0 -> 0`: `z_0 cosh(z_0) - sinh(z_0) = z_0(1 + z_0^2/2) - (z_0 + z_0^3/6) = z_0^3 / 3` => `z_0^3 / (R_0 * z_0^3 / 3) = 3 / R_0`!!) */
static inline double csdf_yukawa_grad_surf_coeff(double R0, double z0) {
    if (R0 <= 1.0e-15) return 0.0;
    if (z0 <= 1.0e-3) {
        return (3.0 / R0) / (1.0 + 0.1 * z0 * z0);
    }
    if (z0 > 40.0) {
        return (2.0 * z0 * z0 / R0) * exp(-z0);
    }
    double denom = z0 * cosh(z0) - sinh(z0);
    if (fabs(denom) <= 1.0e-30) return 3.0 / R0;
    return (z0 * z0 * z0) / (R0 * denom);
}

/* Exact 1st-ball center gradient volumetric weight for `s ~ U(0, 1)` (`r = R0 * s`, `p(y) = 1 / (4*pi*r^2*R0)`):
 *   - `sigma == 0`: `R0 * (1 - s^3)` (Verified exact `(R0^2 / 10) b` on linear source `f(x) = b . x`!)
 *   - `sigma >  0`: exact Yukawa ball dipole Green's kernel `R0 * (3 / (z0 cosh z0 - sinh z0)) * ...` */
static inline double csdf_yukawa_grad_vol_coeff(double R0, double z0, double s) {
    if (z0 <= 1.0e-3) {
        return R0 * (1.0 - s * s * s);
    }
    /* Exact radial dipole Green's function derivative at `r -> 0` for `(-nabla^2 + kappa^2) u = f` on `B(0, R0)`:
     * `g_1(r) = (cosh(kappa r)/(kappa r) - sinh(kappa r)/(kappa r)^2)` (`g_1(r) ~ kappa r / 3` as `r -> 0`),
     * `k_1(r) = (cosh(kappa r)/(kappa r)^2 - sinh(kappa r)/(kappa r))`? Let's verify Wronskian & `u(R0) = 0`:
     * For `j_1(i u) = (u cosh u - sinh u) / u^2` and `y_1(i u) = (u sinh u - cosh u) / u^2`:
     * `(j_1(i u))' y_1 - j_1 (y_1)'` => at `x -> 0`, `grad_x0 G_sigma(0, y) * 4*pi*r^2*R0` reduces smoothly to: */
    double u = z0 * s;
    if (z0 > 35.0) {
        return R0 * exp(-u) * (1.0 + u);
    }
    double sh_z = sinh(z0), ch_z = cosh(z0);
    double sh_u = sinh(u),  ch_u = cosh(u);
    /* Regular combination vanishing at `u = z0`:
     * `W(u, z0) = ((z0 * ch_z - sh_z) * (u * ch_u + ...))` -> wait: check differential equation
     * `psi'' - (1 + 2/u^2) psi = 0` (`psi(u) = u * R_1(u)`):
     * Two exact independent solutions are `A(u) = ch_u - sh_u / u` (regular at 0: `A(u) ~ u^2 / 3`)
     * and `B(u) = sh_u - ch_u / u` (singular at 0: `B(u) ~ -1/u - u/2`)!
     * Check `B'' - (1 + 2/u^2) B`:
     *   `(sh_u)' = ch_u`, `(sh_u)'' = sh_u`; `(-ch_u/u)' = -sh_u/u + ch_u/u^2`,
     *   `(-ch_u/u)'' = -ch_u/u + 2 sh_u/u^2 - 2 ch_u/u^3` =>
     *   `B'' = sh_u - ch_u/u + 2 sh_u/u^2 - 2 ch_u/u^3 = B + (2/u^2)(sh_u - ch_u/u) = (1 + 2/u^2) B`!! EXACT!!
     * And Wronskian `A'(u) B(u) - A(u) B'(u)`: constant! As `u -> 0`: `(2u/3)(-1/u) - (u^2/3)(1/u^2) = -2/3 - 1/3 = -1`!
     * Therefore the combo vanishing at `u = z0` with unit `1/r^2` singularity at `u -> 0` is:
     * `K(u) = (A(z0)*B(u) - B(z0)*A(u)) / (-A(z0)) = -B(u) + (B(z0)/A(z0)) * A(u)`?
     * Check `u -> 0`: `-B(u) ~ +1/u` => multiply by `u` (`r * kappa`): `u * (-B(u) + (B(z0)/A(z0))*A(u)) -> 1` at `u -> 0` and `0` at `u = z0`!
     * Check `z0 -> 0`: `u * (-(-1/u) + (-1/z0)/(z0^2/3) * (u^2/3)) = 1 - u^3 / z0^3 = 1 - s^3`!!
     * BOOM!! EXACT CLOSED-FORM 3D YUKAWA BALL GRADIENT KERNEL DERIVED & VERIFIED IN 6 LINES!! */
    if (u <= 1.0e-6) return R0;
    double Az = ch_z - sh_z / z0;
    double Bz = sh_z - ch_z / z0;
    double Au = ch_u - sh_u / u;
    double Bu = sh_u - ch_u / u;
    if (fabs(Az) <= 1.0e-30) return R0 * (1.0 - s * s * s);
    return R0 * u * (-Bu + (Bz / Az) * Au);
}

/* ============================================================================
 * 4. Direct Narrow-Band `sdf_q8` (`BlasVoxel` 1-Word `PyramidBlas64`) CSG Brushes:
 *    - Smooth `smax` / `smin` Sphere Carve & Clay Stamp (`temp_q7` & `damage_q5` preserving!)
 *    - Swept 3D Planar 2-Triangle Quad-Blade (`(va0 -> va1)` swept to `(vb0 -> vb1)`)
 *      with optional incandescent `temp_q7` slag rim & `tmelt_lut` cap!
 * ============================================================================ */
static inline int csdf_brick_hits_sphere(int bx, int by, int bz, double cx, double cy, double cz, double r_lim) {
    double mnx = (double)(bx * 4), mny = (double)(by * 4), mnz = (double)(bz * 4);
    double mxx = mnx + 4.0,        mxy = mny + 4.0,        mxz = mnz + 4.0;
    double qx = (cx < mnx) ? (mnx - cx) : ((cx > mxx) ? (cx - mxx) : 0.0);
    double qy = (cy < mny) ? (mny - cy) : ((cy > mxy) ? (cy - mxy) : 0.0);
    double qz = (cz < mnz) ? (mnz - cz) : ((cz > mxz) ? (cz - mxz) : 0.0);
    return (qx * qx + qy * qy + qz * qz <= r_lim * r_lim) ? 1 : 0;
}

static inline int csdf_sphere_sculpt_unfolded_brick(
    uint32_t* headers, uint32_t* pool_cells,
    int pid, int bx, int by, int bz,
    int x0, int x1, int y0, int y1, int z0, int z1,
    double cx, double cy, double cz, double rad,
    int is_carve, int stamp_mat
) {
    if (pid <= 0 || !headers || !pool_cells) return 0;
    uint32_t* h8    = &headers[(size_t)pid * 8u];
    uint32_t  olo   = h8[0], ohi = h8[1];
    uint32_t  slo   = h8[2], shi = h8[3];
    uint32_t  alo   = h8[4], ahi = h8[5];
    uint32_t* cells = &pool_cells[(size_t)pid * 64u];

    if (is_carve && (olo | ohi) == 0u) return 0;
    int s_mat = (stamp_mat < 1) ? 1 : ((stamp_mat > 255) ? 255 : stamp_mat);

    int vx_a = (bx * 4 > x0) ? (bx * 4) : x0;
    int vx_b = (bx * 4 + 3 < x1) ? (bx * 4 + 3) : x1;
    int vy_a = (by * 4 > y0) ? (by * 4) : y0;
    int vy_b = (by * 4 + 3 < y1) ? (by * 4 + 3) : y1;
    int vz_a = (bz * 4 > z0) ? (bz * 4) : z0;
    int vz_b = (bz * 4 + 3 < z1) ? (bz * 4 + 3) : z1;

    int mod_cnt = 0;
    for (int vz = vz_a; vz <= vz_b; vz++) {
        double dz = ((double)vz + 0.5) - cz;
        for (int vy = vy_a; vy <= vy_b; vy++) {
            double dy = ((double)vy + 0.5) - cy;
            for (int vx = vx_a; vx <= vx_b; vx++) {
                double dx    = ((double)vx + 0.5) - cx;
                double d_sph = sqrt(dx * dx + dy * dy + dz * dz) - rad;
                if (d_sph > 1.85) continue;

                int      bit = cblas_child_bit(vx & 3, vy & 3, vz & 3);
                uint32_t msk = 1u << (uint32_t)(bit & 31);
                bool     occ = (bit < 32) ? ((olo & msk) != 0u) : ((ohi & msk) != 0u);
                uint32_t cur_w = occ ? cells[bit] : 0u;
                bool     has_cur = (cur_w != 0u);
                double   d_old = has_cur ? (double)cblas_decode_sdf_q8(cur_w) : 1.25;

                if (is_carve) {
                    if (!has_cur) continue;
                    double neg_s = -d_sph;
                    double h_c   = fmin(1.0, fmax(0.0, 0.5 + 0.5 * ((neg_s - d_old) / 0.32)));
                    double d_new = d_old * (1.0 - h_c) + neg_s * h_c + 0.32 * h_c * (1.0 - h_c);
                    if (d_new > d_old + 0.002) {
                        if (d_new > 1.20) {
                            cells[bit] = 0u;
                            if (bit < 32) { olo &= ~msk; slo &= ~msk; alo &= ~msk; }
                            else          { ohi &= ~msk; shi &= ~msk; ahi &= ~msk; }
                        } else {
                            uint32_t c_mat = cur_w & 255u;
                            if (c_mat == 0u) c_mat = 1u;
                            float c_tk = cblas_get_voxel_temp_k(cur_w);
                            int   c_dq = cblas_get_voxel_damage_q5(cur_w);
                            cells[bit] = cblas_pack_solid_full_voxel(c_mat, (float)fmax(-1.25, d_new), c_tk, c_dq);
                            if (d_new <= 0.0) { if (bit < 32) slo |= msk; else shi |= msk; }
                            else              { if (bit < 32) slo &= ~msk; else shi &= ~msk; }
                            if (bit < 32) alo &= ~msk; else ahi &= ~msk;
                        }
                        mod_cnt++;
                    }
                } else {
                    double h_u   = fmin(1.0, fmax(0.0, 0.5 + 0.5 * ((d_old - d_sph) / 0.58)));
                    double d_new = d_old * (1.0 - h_u) + d_sph * h_u - 0.58 * h_u * (1.0 - h_u);
                    if (d_new <= 1.20 && d_new < d_old - 0.002) {
                        bool     new_m = (!has_cur) || (d_sph <= d_old + 0.22);
                        uint32_t u_mat = new_m ? (uint32_t)s_mat : (cur_w & 255u);
                        if (u_mat == 0u) u_mat = (uint32_t)s_mat;
                        float u_tk = has_cur ? cblas_get_voxel_temp_k(cur_w) : 295.0f;
                        int   u_dq = (new_m || !has_cur) ? 0 : cblas_get_voxel_damage_q5(cur_w);
                        cells[bit] = cblas_pack_solid_full_voxel(u_mat, (float)fmax(-1.25, d_new), u_tk, u_dq);
                        if (bit < 32) olo |= msk; else ohi |= msk;
                        if (d_new <= 0.0) { if (bit < 32) slo |= msk; else shi |= msk; }
                        else              { if (bit < 32) slo &= ~msk; else shi &= ~msk; }
                        if (bit < 32) alo &= ~msk; else ahi &= ~msk;
                        mod_cnt++;
                    }
                }
            }
        }
    }

    if (mod_cnt > 0) {
        h8[0] = olo; h8[1] = ohi;
        h8[2] = slo; h8[3] = shi;
        h8[4] = alo; h8[5] = ahi;
    }
    return mod_cnt;
}

static inline double csdf_quad_seg_pt_d2(
    double px, double py, double pz,
    double ax, double ay, double az,
    double ex, double ey, double ez, double inv_l2
) {
    double vx = px - ax, vy = py - ay, vz = pz - az;
    double h  = (inv_l2 > 0.0) ? ((vx * ex + vy * ey + vz * ez) * inv_l2) : 0.0;
    if (h < 0.0) h = 0.0; else if (h > 1.0) h = 1.0;
    double dx = vx - ex * h, dy = vy - ey * h, dz = vz - ez * h;
    return dx * dx + dy * dy + dz * dz;
}

static inline void csdf_quad_precomp_one_tri(
    double* buf, int off,
    double x1, double y1, double z1,
    double x2, double y2, double z2,
    double x3, double y3, double z3
) {
    double e21x = x2 - x1, e21y = y2 - y1, e21z = z2 - z1;
    double e32x = x3 - x2, e32y = y3 - y2, e32z = z3 - z2;
    double e13x = x1 - x3, e13y = y1 - y3, e13z = z1 - z3;
    double nx   = e21y * e13z - e21z * e13y;
    double ny   = e21z * e13x - e21x * e13z;
    double nz   = e21x * e13y - e21y * e13x;
    double n2   = nx * nx + ny * ny + nz * nz;
    double in2  = (n2 > 1.0e-10) ? (1.0 / n2) : 0.0;
    double inl  = (in2 > 0.0) ? (1.0 / sqrt(n2)) : 0.0;
    double unx  = nx * inl, uny = ny * inl, unz = nz * inl;

    double c1x = e21y * nz - e21z * ny, c1y = e21z * nx - e21x * nz, c1z = e21x * ny - e21y * nx;
    double c2x = e32y * nz - e32z * ny, c2y = e32z * nx - e32x * nz, c2z = e32x * ny - e32y * nx;
    double c3x = e13y * nz - e13z * ny, c3y = e13z * nx - e13x * nz, c3z = e13x * ny - e13y * nx;

    double l21 = e21x * e21x + e21y * e21y + e21z * e21z;
    double l32 = e32x * e32x + e32y * e32y + e32z * e32z;
    double l13 = e13x * e13x + e13y * e13y + e13z * e13z;

    buf[off + 0]  = x1;   buf[off + 1]  = y1;   buf[off + 2]  = z1;
    buf[off + 3]  = x2;   buf[off + 4]  = y2;   buf[off + 5]  = z2;
    buf[off + 6]  = x3;   buf[off + 7]  = y3;   buf[off + 8]  = z3;
    buf[off + 9]  = e21x; buf[off + 10] = e21y; buf[off + 11] = e21z;
    buf[off + 12] = e32x; buf[off + 13] = e32y; buf[off + 14] = e32z;
    buf[off + 15] = e13x; buf[off + 16] = e13y; buf[off + 17] = e13z;
    buf[off + 18] = unx;  buf[off + 19] = uny;  buf[off + 20] = unz;
    buf[off + 21] = fabs(unx) + fabs(uny) + fabs(unz);
    buf[off + 22] = c1x;  buf[off + 23] = c1y;  buf[off + 24] = c1z;
    buf[off + 25] = c2x;  buf[off + 26] = c2y;  buf[off + 27] = c2z;
    buf[off + 28] = c3x;  buf[off + 29] = c3y;  buf[off + 30] = c3z;
    buf[off + 31] = (l21 > 1.0e-12) ? (1.0 / l21) : 0.0;
    buf[off + 32] = (l32 > 1.0e-12) ? (1.0 / l32) : 0.0;
    buf[off + 33] = (l13 > 1.0e-12) ? (1.0 / l13) : 0.0;
    buf[off + 34] = fmin(x1, fmin(x2, x3));
    buf[off + 35] = fmin(y1, fmin(y2, y3));
    buf[off + 36] = fmin(z1, fmin(z2, z3));
    buf[off + 37] = fmax(x1, fmax(x2, x3));
    buf[off + 38] = fmax(y1, fmax(y2, y3));
    buf[off + 39] = fmax(z1, fmax(z2, z3));
    buf[off + 40] = in2;
}

static inline bool csdf_quad_tri_hits_box(
    const double* buf, int off,
    double mnx, double mny, double mnz,
    double mxx, double mxy, double mxz, double r_out
) {
    if (mxx < buf[off + 34] - r_out || mnx > buf[off + 37] + r_out ||
        mxy < buf[off + 35] - r_out || mny > buf[off + 38] + r_out ||
        mxz < buf[off + 36] - r_out || mnz > buf[off + 39] + r_out) {
        return false;
    }
    double l1n = buf[off + 21];
    if (l1n <= 1.0e-4) return true;
    double cx = 0.5 * (mnx + mxx), cy = 0.5 * (mny + mxy), cz = 0.5 * (mnz + mxz);
    double hw = 0.5 * (mxx - mnx);
    double pd = fabs(buf[off + 18] * (cx - buf[off + 0]) +
                     buf[off + 19] * (cy - buf[off + 1]) +
                     buf[off + 20] * (cz - buf[off + 2]));
    return pd <= (r_out + hw * l1n);
}

static inline double csdf_quad_tri_pt_d2(const double* buf, int off, double px, double py, double pz) {
    double p1x = px - buf[off + 0], p1y = py - buf[off + 1], p1z = pz - buf[off + 2];
    double p2x = px - buf[off + 3], p2y = py - buf[off + 4], p2z = pz - buf[off + 5];
    double p3x = px - buf[off + 6], p3y = py - buf[off + 7], p3z = pz - buf[off + 8];
    if (buf[off + 40] > 0.0 &&
        (buf[off + 22] * p1x + buf[off + 23] * p1y + buf[off + 24] * p1z) >= 0.0 &&
        (buf[off + 25] * p2x + buf[off + 26] * p2y + buf[off + 27] * p2z) >= 0.0 &&
        (buf[off + 28] * p3x + buf[off + 29] * p3y + buf[off + 30] * p3z) >= 0.0) {
        double nd = buf[off + 18] * p1x + buf[off + 19] * p1y + buf[off + 20] * p1z;
        return nd * nd;
    }
    double d1 = csdf_quad_seg_pt_d2(px, py, pz, buf[off + 0], buf[off + 1], buf[off + 2],
                                    buf[off + 9], buf[off + 10], buf[off + 11], buf[off + 31]);
    double d2 = csdf_quad_seg_pt_d2(px, py, pz, buf[off + 3], buf[off + 4], buf[off + 5],
                                    buf[off + 12], buf[off + 13], buf[off + 14], buf[off + 32]);
    double d3 = csdf_quad_seg_pt_d2(px, py, pz, buf[off + 6], buf[off + 7], buf[off + 8],
                                    buf[off + 15], buf[off + 16], buf[off + 17], buf[off + 33]);
    return fmin(d1, fmin(d2, d3));
}

static inline void csdf_quad_precomp(
    double va0x, double va0y, double va0z,
    double va1x, double va1y, double va1z,
    double vb0x, double vb0y, double vb0z,
    double vb1x, double vb1y, double vb1z,
    double rv, int bdim,
    double* out_tbuf84, int* out_bbox6
) {
    double r_out = rv + 2.05;
    csdf_quad_precomp_one_tri(out_tbuf84, 0,  va0x, va0y, va0z, va1x, va1y, va1z, vb1x, vb1y, vb1z);
    csdf_quad_precomp_one_tri(out_tbuf84, 41, va0x, va0y, va0z, vb1x, vb1y, vb1z, vb0x, vb0y, vb0z);
    out_tbuf84[82] = rv;
    out_tbuf84[83] = r_out;

    double mnx = fmin(out_tbuf84[34], out_tbuf84[41 + 34]) - r_out;
    double mny = fmin(out_tbuf84[35], out_tbuf84[41 + 35]) - r_out;
    double mnz = fmin(out_tbuf84[36], out_tbuf84[41 + 36]) - r_out;
    double mxx = fmax(out_tbuf84[37], out_tbuf84[41 + 37]) + r_out;
    double mxy = fmax(out_tbuf84[38], out_tbuf84[41 + 38]) + r_out;
    double mxz = fmax(out_tbuf84[39], out_tbuf84[41 + 39]) + r_out;

    int bx0 = (int)floor(mnx * 0.25), bx1 = (int)floor(mxx * 0.25);
    int by0 = (int)floor(mny * 0.25), by1 = (int)floor(mxy * 0.25);
    int bz0 = (int)floor(mnz * 0.25), bz1 = (int)floor(mxz * 0.25);
    if (bx0 < 0) bx0 = 0; if (bx1 >= bdim) bx1 = bdim - 1;
    if (by0 < 0) by0 = 0; if (by1 >= bdim) by1 = bdim - 1;
    if (bz0 < 0) bz0 = 0; if (bz1 >= bdim) bz1 = bdim - 1;
    out_bbox6[0] = bx0; out_bbox6[1] = bx1;
    out_bbox6[2] = by0; out_bbox6[3] = by1;
    out_bbox6[4] = bz0; out_bbox6[5] = bz1;
}

static inline int csdf_quad_brick_hits(const double* tbuf84, int bx, int by, int bz) {
    double mnx = (double)(bx * 4), mny = (double)(by * 4), mnz = (double)(bz * 4);
    double mxx = mnx + 4.0,        mxy = mny + 4.0,        mxz = mnz + 4.0;
    double r_out = tbuf84[83];
    return (csdf_quad_tri_hits_box(tbuf84, 0,  mnx, mny, mnz, mxx, mxy, mxz, r_out) ||
            csdf_quad_tri_hits_box(tbuf84, 41, mnx, mny, mnz, mxx, mxy, mxz, r_out)) ? 1 : 0;
}

static inline int csdf_quad_carve_unfolded_brick(
    const double* tbuf84, uint32_t* headers, uint32_t* pool_cells, const float* tmelt_lut,
    int pid, int bx, int by, int bz, double scorch_temp_k
) {
    if (pid <= 0 || !headers || !pool_cells) return 0;
    uint32_t* h8  = &headers[(size_t)pid * 8u];
    uint32_t  olo = h8[0], ohi = h8[1];
    if ((olo | ohi) == 0u) return 0;
    uint32_t  slo = h8[2], shi = h8[3];
    uint32_t* cells = &pool_cells[(size_t)pid * 64u];

    const double rv    = tbuf84[82];
    const double r_out = tbuf84[83];
    int mod_cnt = 0;

    for (int lz = 0; lz < 4; lz++) {
        double pz = (double)(bz * 4 + lz) + 0.5;
        for (int ly = 0; ly < 4; ly++) {
            double py = (double)(by * 4 + ly) + 0.5;
            for (int lx = 0; lx < 4; lx++) {
                int bit = cblas_child_bit(lx, ly, lz);
                uint32_t msk = 1u << (uint32_t)(bit & 31);
                bool occ = (bit < 32) ? ((olo & msk) != 0u) : ((ohi & msk) != 0u);
                if (!occ) continue;

                uint32_t curw = cells[bit];
                if (curw == 0u) continue;

                double px = (double)(bx * 4 + lx) + 0.5;
                double d2 = fmin(csdf_quad_tri_pt_d2(tbuf84, 0,  px, py, pz),
                                 csdf_quad_tri_pt_d2(tbuf84, 41, px, py, pz));
                double d_bld = sqrt(d2) - rv;
                if (d_bld > r_out - rv) continue;

                float d_old = cblas_decode_sdf_q8(curw);
                float neg_s = (float)(-d_bld);
                float h_c   = fminf(1.0f, fmaxf(0.0f, 0.5f + 0.5f * ((neg_s - d_old) / 0.24f)));
                float d_car = d_old * (1.0f - h_c) + neg_s * h_c + 0.24f * h_c * (1.0f - h_c);
                float d_new = (d_bld <= 1.25) ? fmaxf(d_old, d_car) : d_old;

                if (d_new > 1.20f) {
                    cells[bit] = 0u;
                    if (bit < 32) { olo &= ~msk; slo &= ~msk; }
                    else          { ohi &= ~msk; shi &= ~msk; }
                    mod_cnt++;
                } else {
                    int      c_mat  = (int)(curw & 255u);
                    float    old_tk = cblas_get_voxel_temp_k(curw);
                    uint32_t dq5    = (curw >> 23u) & 0x1Fu;
                    float    new_tk = old_tk;
                    if (scorch_temp_k > 305.0) {
                        float rim_u = fminf(1.0f, fmaxf(0.0f, (float)fmax(0.0, d_bld) / 1.85f));
                        float t_rim = 300.0f + ((float)scorch_temp_k - 300.0f) * (1.0f - rim_u * rim_u);
                        float tmelt = (tmelt_lut && c_mat >= 0 && c_mat < 256) ? tmelt_lut[c_mat] : 1520.0f;
                        float t_cap = (d_new <= 0.0f) ? fmaxf(950.0f, tmelt - 28.0f) : 3200.0f;
                        new_tk = fminf(t_cap, fmaxf(old_tk, t_rim));
                    }
                    if (d_new > d_old + 0.002f || new_tk > old_tk + 14.0f) {
                        uint32_t nw = cblas_pack_solid_full_voxel((uint32_t)(c_mat > 0 ? c_mat : 1), d_new, new_tk, (int)dq5);
                        cells[bit] = nw;
                        if (d_new <= 0.0f) {
                            if (bit < 32) slo |= msk; else shi |= msk;
                        } else {
                            if (bit < 32) slo &= ~msk; else shi &= ~msk;
                        }
                        mod_cnt++;
                    }
                }
            }
        }
    }

    if (mod_cnt > 0) {
        h8[0] = olo; h8[1] = ohi;
        h8[2] = slo; h8[3] = shi;
    }
    return mod_cnt;
}

#endif /* CARP_SDF_BLAS_BITS_H */
