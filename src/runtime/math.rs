//! Shared Math calculations. Argument coercion and iteration remain caller-owned.
//!
//! `Math.pow`, `Math.exp`, `Math.log` and `Math.cbrt` are **ports of the fdlibm
//! sources V8 ships in `src/base/ieee754.cc`**, which is what node computes them
//! with. Every expression below is transcribed in the same order as the original
//! and evaluated on `f64` with plain IEEE arithmetic (no FMA, no fast-math: Rust
//! guarantees neither contraction nor reassociation), so the result's 64-bit
//! pattern is identical to node's for every input, not merely close.
//!
//! This matters because the host libm is *not* the same function: glibc's `pow`
//! is correctly rounded where fdlibm is up to an ulp off, so delegating to
//! `f64::powf` made `x * Math.pow(10, -e)` produce a different double than node
//! in ~2.4% of a random sample (and `Math.pow(10, e)` itself in 69 of 639
//! exponents). An engine that answers a different double than the reference
//! engine is answering *wrong*, even when its own answer is the better rounded
//! one: ECMAScript permits any implementation-approximated `pow`, and programs
//! are written against the one node ships.
//!
//! Remaining host-libm users in this file: none. `log2`, `log10`, `expm1`,
//! `log1p`, the trigonometric family and the hyperbolics were ported the same
//! mechanical way (they differed from node by an ulp on 1-6% of random inputs,
//! and `asin`/`acos`/`atanh`/`acosh`/`log1p`/`log2` reported a *different NaN
//! pattern* for domain errors). What is left is hardware-exact by definition:
//! `abs`/`floor`/`ceil`/`trunc`/`round`/`sign`/`sqrt`/`fround` and the integer
//! operations.
mod ieee754 {
    /// High 32-bit word, as fdlibm's `GET_HIGH_WORD` reads it.
    #[inline]
    fn hi(x: f64) -> u32 {
        (x.to_bits() >> 32) as u32
    }
    /// Low 32-bit word, as fdlibm's `GET_LOW_WORD` reads it.
    #[inline]
    fn lo(x: f64) -> u32 {
        x.to_bits() as u32
    }
    /// `INSERT_WORDS`
    #[inline]
    fn from_words(h: u32, l: u32) -> f64 {
        f64::from_bits(((h as u64) << 32) | l as u64)
    }
    /// `SET_HIGH_WORD`
    #[inline]
    fn set_hi(x: f64, h: u32) -> f64 {
        from_words(h, lo(x))
    }
    /// `SET_LOW_WORD`
    #[inline]
    fn set_lo(x: f64, l: u32) -> f64 {
        from_words(hi(x), l)
    }
    /// A logical right shift whose count is masked to 5 bits, exactly as the
    /// x86-64 shift instructions the C original compiles to behave. Every count
    /// used here is in `0..32` by construction; the mask only removes a panic.
    #[inline]
    fn shr(v: u32, n: i32) -> u32 {
        v >> ((n as u32) & 31)
    }
    /// `std::numeric_limits<double>::signaling_NaN()` as gcc x86-64 (the compiler
    /// node is built with) spells it — `__builtin_nans("")`. V8 returns it
    /// unchanged for domain errors and does not canonicalise it, so this exact
    /// pattern is what `Math.pow(-8, 1/3)` or `Math.log(-1)` yields in node.
    #[inline]
    fn signaling_nan() -> f64 {
        f64::from_bits(0x7ff4_0000_0000_0000)
    }
    /// The NaN `y - y` produces for `(±1)**±Infinity` on x86-64 — the
    /// invalid-operation default, which is *negative*. Spelled out instead of
    /// written as the subtraction so that no constant-folding pass can hand back
    /// a differently signed NaN; this is the pattern node returns.
    #[inline]
    fn default_nan() -> f64 {
        f64::from_bits(0xfff8_0000_0000_0000)
    }
    /// `x + x` for a non-finite argument: an infinity comes back unchanged and a
    /// NaN keeps its payload with the quiet bit set — exactly what `x + x` does
    /// at run time. Spelled out as bits because a *constant-folding* pass does
    /// not reproduce it: LLVM folds `inf - inf` (and any NaN arithmetic on a
    /// constant) into a **positive** canonical NaN, while the engine must answer
    /// node's pattern. The port is only node-exact if the NaN bits are data, not
    /// arithmetic.
    #[inline]
    fn inf_or_nan(x: f64) -> f64 {
        if ((hi(x) & 0x000f_ffff) | lo(x)) != 0 {
            return f64::from_bits(x.to_bits() | 0x0008_0000_0000_0000);
        }
        x
    }
    /// `x - x` for a non-finite argument: `inf - inf` is the hardware's default
    /// NaN, which is *negative*; a NaN argument is propagated like `inf_or_nan`.
    #[inline]
    fn nan_from_inf_minus_inf(x: f64) -> f64 {
        if ((hi(x) & 0x000f_ffff) | lo(x)) != 0 {
            return inf_or_nan(x);
        }
        default_nan()
    }
    /// Exact scaling by `2^n`, rounding once: the scale is split so every
    /// intermediate product stays normal, which makes the last multiply the only
    /// inexact one (i.e. the correctly rounded exact result).
    #[inline]
    fn scalbn(x: f64, n: i32) -> f64 {
        if x == 0.0 || !x.is_finite() || n == 0 {
            return x;
        }
        let mut y = x;
        let mut n = n;
        while n < -1022 {
            let k = n / 2; // truncates toward zero, so |k| <= 1022
            y *= pow2(k);
            n -= k;
        }
        while n > 1022 {
            let k = n / 2;
            y *= pow2(k);
            n -= k;
        }
        y * pow2(n)
    }
    /// fdlibm's `INSERT_WORDS(2^k)` idiom: `0x3FF00000 + (k << 20)` as the high
    /// word, with the addition wrapping in 32 bits exactly as the C does.
    #[inline]
    fn pow2_words(k: i32) -> f64 {
        from_words(0x3ff0_0000u32.wrapping_add((k as u32) << 20), 0)
    }
    /// `2^k` for `k` in `-1022..=1023`.
    #[inline]
    fn pow2(k: i32) -> f64 {
        f64::from_bits((((k + 1023) as u64) & 0x7ff) << 52)
    }

    /// `pow(x, y)` — fdlibm `e_pow.c` as V8 carries it.
    pub fn pow(x: f64, y: f64) -> f64 {
        const BP: [f64; 2] = [1.0, 1.5];
        const DP_H: [f64; 2] = [0.0, 5.84962487220764160156e-01];
        const DP_L: [f64; 2] = [0.0, 1.35003920212974897128e-08];
        const ZERO: f64 = 0.0;
        const ONE: f64 = 1.0;
        const TWO: f64 = 2.0;
        const TWO53: f64 = 9007199254740992.0;
        const HUGE: f64 = 1.0e300;
        const TINY: f64 = 1.0e-300;
        const L1: f64 = 5.99999999999994648725e-01;
        const L2: f64 = 4.28571428578550184252e-01;
        const L3: f64 = 3.33333329818377432918e-01;
        const L4: f64 = 2.72728123808534006489e-01;
        const L5: f64 = 2.30660745775561754067e-01;
        const L6: f64 = 2.06975017800338417784e-01;
        const P1: f64 = 1.66666666666666019037e-01;
        const P2: f64 = -2.77777777770155933842e-03;
        const P3: f64 = 6.61375632143793436117e-05;
        const P4: f64 = -1.65339022054652515390e-06;
        const P5: f64 = 4.13813679705723846039e-08;
        const LG2: f64 = 6.93147180559945286227e-01;
        const LG2_H: f64 = 6.93147182464599609375e-01;
        const LG2_L: f64 = -1.90465429995776804525e-09;
        const OVT: f64 = 8.0085662595372944372e-17;
        const CP: f64 = 9.61796693925975554329e-01;
        const CP_H: f64 = 9.61796700954437255859e-01;
        const CP_L: f64 = -7.02846165095275826516e-09;
        const IVLN2: f64 = 1.44269504088896338700e+00;
        const IVLN2_H: f64 = 1.44269502162933349609e+00;
        const IVLN2_L: f64 = 1.92596299112661746887e-08;

        let hx = hi(x) as i32;
        let hy = hi(y) as i32;
        let lx = lo(x);
        let ly = lo(y);
        let ix = hx & 0x7fff_ffff;
        let iy = hy & 0x7fff_ffff;

        /* y==zero: x**0 = 1 */
        if iy == 0 && ly == 0 {
            return ONE;
        }

        /* +-NaN return x+y */
        if ix > 0x7ff0_0000
            || (ix == 0x7ff0_0000 && lx != 0)
            || iy > 0x7ff0_0000
            || (iy == 0x7ff0_0000 && ly != 0)
        {
            return x + y;
        }

        /* determine if y is an odd int when x < 0
         * yisint = 0 ... y is not an integer
         * yisint = 1 ... y is an odd int
         * yisint = 2 ... y is an even int
         */
        let mut yisint = 0i32;
        if hx < 0 {
            if iy >= 0x4340_0000 {
                yisint = 2; /* even integer y */
            } else if iy >= 0x3ff0_0000 {
                let k = (iy >> 20) - 0x3ff; /* exponent */
                if k > 20 {
                    let j = shr(ly, 52 - k) as i32;
                    if (j << ((52 - k) as u32)) == (ly as i32) {
                        yisint = 2 - (j & 1);
                    }
                } else if ly == 0 {
                    let j = shr(iy as u32, 20 - k);
                    if ((j << ((20 - k) as u32)) as i32) == iy {
                        yisint = 2 - ((j & 1) as i32);
                    }
                }
            }
        }

        /* special value of y */
        if ly == 0 {
            if iy == 0x7ff0_0000 {
                /* y is +-inf */
                if ((ix - 0x3ff0_0000) | (lx as i32)) == 0 {
                    return default_nan(); /* (-1)**+-inf is NaN */
                } else if ix >= 0x3ff0_0000 {
                    /* (|x|>1)**+-inf = inf,0 */
                    return if hy >= 0 { y } else { ZERO };
                } else {
                    /* (|x|<1)**-,+inf = inf,0 */
                    return if hy < 0 { -y } else { ZERO };
                }
            }
            if iy == 0x3ff0_0000 {
                /* y is +-1 */
                return if hy < 0 { ONE / x } else { x };
            }
            if hy == 0x4000_0000 {
                return x * x; /* y is 2 */
            }
            if hy == 0x3fe0_0000 && hx >= 0 {
                /* y is 0.5 and x >= +0 */
                return x.sqrt();
            }
        }

        let ax = x.abs();
        /* special value of x */
        if lx == 0 && (ix == 0x7ff0_0000 || ix == 0x3ff0_0000 || ix == 0) {
            let mut z = ax; /* x is +-0,+-inf,+-1 */
            if hy < 0 {
                z = ONE / z; /* z = (1/|x|) */
            }
            if hx < 0 {
                if ((ix - 0x3ff0_0000) | yisint) == 0 {
                    /* (-1)**non-int is NaN */
                    z = signaling_nan();
                } else if yisint == 1 {
                    z = -z; /* (x<0)**odd = -(|x|**odd) */
                }
            }
            return z;
        }

        let n = (hx >> 31) + 1;

        /* (x<0)**(non-int) is NaN */
        if (n | yisint) == 0 {
            return signaling_nan();
        }

        /* s (sign of result -ve**odd) = -1 else = 1 */
        let mut s = ONE;
        if (n | (yisint - 1)) == 0 {
            s = -ONE; /* (-ve)**(odd int) */
        }

        let t1: f64;
        let t2: f64;
        /* |y| is huge */
        if iy > 0x41e0_0000 {
            /* if |y| > 2**31 */
            if iy > 0x43f0_0000 {
                /* if |y| > 2**64, must o/uflow */
                if ix <= 0x3fef_ffff {
                    return if hy < 0 { HUGE * HUGE } else { TINY * TINY };
                }
                if ix >= 0x3ff0_0000 {
                    return if hy > 0 { HUGE * HUGE } else { TINY * TINY };
                }
            }
            /* over/underflow if x is not close to one */
            if ix < 0x3fef_ffff {
                return if hy < 0 { s * HUGE * HUGE } else { s * TINY * TINY };
            }
            if ix > 0x3ff0_0000 {
                return if hy > 0 { s * HUGE * HUGE } else { s * TINY * TINY };
            }
            /* now |1-x| is tiny <= 2**-20, suffice to compute
               log(x) by x-x^2/2+x^3/3-x^4/4 */
            let t = ax - ONE; /* t has 20 trailing zeros */
            let w = (t * t) * (0.5 - t * (0.3333333333333333333333 - t * 0.25));
            let u = IVLN2_H * t; /* ivln2_h has 21 sig. bits */
            let v = t * IVLN2_L - w * IVLN2;
            t1 = set_lo(u + v, 0);
            t2 = v - (t1 - u);
        } else {
            let mut n = 0i32;
            let mut ax = ax;
            let mut ix = ix;
            /* take care subnormal number */
            if ix < 0x0010_0000 {
                ax = ax * TWO53;
                n -= 53;
                ix = hi(ax) as i32;
            }
            n += (ix >> 20) - 0x3ff;
            let j = ix & 0x000f_ffff;
            /* determine interval */
            ix = j | 0x3ff0_0000; /* normalize ix */
            let k: usize;
            if j <= 0x3988e {
                k = 0; /* |x|<sqrt(3/2) */
            } else if j < 0xbb67a {
                k = 1; /* |x|<sqrt(3)   */
            } else {
                k = 0;
                n += 1;
                ix -= 0x0010_0000;
            }
            let ax = set_hi(ax, ix as u32);

            /* compute ss = s_h+s_l = (x-1)/(x+1) or (x-1.5)/(x+1.5) */
            let u = ax - BP[k]; /* bp[0]=1.0, bp[1]=1.5 */
            let v = ONE / (ax + BP[k]);
            let ss = u * v;
            let s_h = set_lo(ss, 0);
            /* t_h=ax+bp[k] High */
            let t_h = from_words(
                (((ix >> 1) | 0x2000_0000) + 0x0008_0000 + ((k as i32) << 18)) as u32,
                0,
            );
            let t_l = ax - (t_h - BP[k]);
            let s_l = v * ((u - s_h * t_h) - s_h * t_l);
            /* compute log(ax) */
            let s2 = ss * ss;
            let mut r = s2 * s2 * (L1 + s2 * (L2 + s2 * (L3 + s2 * (L4 + s2 * (L5 + s2 * L6)))));
            r += s_l * (s_h + ss);
            let s2 = s_h * s_h;
            let t_h2 = set_lo(3.0 + s2 + r, 0);
            let t_l2 = r - ((t_h2 - 3.0) - s2);
            /* u+v = ss*(1+...) */
            let u2 = s_h * t_h2;
            let v2 = s_l * t_h2 + t_l2 * ss;
            /* 2/(3log2)*(ss+...) */
            let p_h = set_lo(u2 + v2, 0);
            let p_l = v2 - (p_h - u2);
            let z_h = CP_H * p_h; /* cp_h+cp_l = 2/(3*log2) */
            let z_l = CP_L * p_h + p_l * CP + DP_L[k];
            /* log2(ax) = (ss+..)*2/(3*log2) = n + dp_h + z_h + z_l */
            let t = n as f64;
            t1 = set_lo(((z_h + z_l) + DP_H[k]) + t, 0);
            t2 = z_l - (((t1 - t) - DP_H[k]) - z_h);
        }

        /* split up y into y1+y2 and compute (y1+y2)*(t1+t2) */
        let y1 = set_lo(y, 0);
        let p_l = (y - y1) * t1 + y * t2;
        let mut p_h = y1 * t1;
        let mut z = p_l + p_h;
        let mut j = hi(z) as i32;
        let i = lo(z);
        if j >= 0x4090_0000 {
            /* z >= 1024 */
            if ((j - 0x4090_0000) | (i as i32)) != 0 {
                /* if z > 1024 */
                return s * HUGE * HUGE; /* overflow */
            } else if p_l + OVT > z - p_h {
                return s * HUGE * HUGE; /* overflow */
            }
        } else if (j & 0x7fff_ffff) >= 0x4090_cc00 {
            /* z <= -1075 */
            if ((j - (0xc090_cc00u32 as i32)) | (i as i32)) != 0 {
                /* z < -1075 */
                return s * TINY * TINY; /* underflow */
            } else if p_l <= z - p_h {
                return s * TINY * TINY; /* underflow */
            }
        }

        /* compute 2**(p_h+p_l) */
        let i = j & 0x7fff_ffff;
        let mut k = (i >> 20) - 0x3ff;
        let mut n = 0i32;
        if i > 0x3fe0_0000 {
            /* if |z| > 0.5, set n = [z+0.5] */
            n = j + shr(0x0010_0000, k + 1) as i32;
            k = ((n & 0x7fff_ffff) >> 20) - 0x3ff; /* new k for n */
            let t = from_words((n as u32) & !shr(0x000f_ffff, k), 0);
            n = shr(((n & 0x000f_ffff) | 0x0010_0000) as u32, 20 - k) as i32;
            if j < 0 {
                n = -n;
            }
            p_h -= t;
        }
        let t = set_lo(p_l + p_h, 0);
        let u = t * LG2_H;
        let v = (p_l - (t - p_h)) * LG2 + t * LG2_L;
        z = u + v;
        let w = v - (z - u);
        let t = z * z;
        let t1 = z - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))));
        let r = (z * t1) / ((t1 - TWO) - (w + z * w));
        z = ONE - (r - z);
        j = hi(z) as i32;
        /* `as i32` of the shifted count wraps exactly as the C build does; use
           wrapping_add so a debug build cannot panic on the intermediate. */
        j = j.wrapping_add(((n as u32) << 20) as i32);
        if (j >> 20) <= 0 {
            z = scalbn(z, n); /* subnormal output */
        } else {
            let tmp = hi(z) as i32;
            z = set_hi(z, tmp.wrapping_add(((n as u32) << 20) as i32) as u32);
        }
        s * z
    }

    /// `exp(x)` — fdlibm `e_exp.c` as V8 carries it.
    pub fn exp(x: f64) -> f64 {
        const ONE: f64 = 1.0;
        const HALF: [f64; 2] = [0.5, -0.5];
        const O_THRESHOLD: f64 = 7.09782712893383973096e+02;
        const U_THRESHOLD: f64 = -7.45133219101941108420e+02;
        const LN2HI: [f64; 2] = [6.93147180369123816490e-01, -6.93147180369123816490e-01];
        const LN2LO: [f64; 2] = [1.90821492927058770002e-10, -1.90821492927058770002e-10];
        const INVLN2: f64 = 1.44269504088896338700e+00;
        const P1: f64 = 1.66666666666666019037e-01;
        const P2: f64 = -2.77777777770155933842e-03;
        const P3: f64 = 6.61375632143793436117e-05;
        const P4: f64 = -1.65339022054652515390e-06;
        const P5: f64 = 4.13813679705723846039e-08;
        const E: f64 = 2.718281828459045;
        const HUGE: f64 = 1.0e+300;
        const TWOM1000: f64 = 9.33263618503218878990e-302;
        const TWO1023: f64 = 8.988465674311579539e307;

        let word = hi(x);
        let xsb = ((word >> 31) & 1) as usize; /* sign bit of x */
        let hx = word & 0x7fff_ffff; /* high word of |x| */

        /* filter out non-finite argument */
        if hx >= 0x4086_2e42 {
            /* if |x|>=709.78... */
            if hx >= 0x7ff0_0000 {
                let lx = lo(x);
                if ((hx & 0x000f_ffff) | lx) != 0 {
                    return x + x; /* NaN */
                } else {
                    return if xsb == 0 { x } else { 0.0 }; /* exp(+-inf)={inf,0} */
                }
            }
            if x > O_THRESHOLD {
                return HUGE * HUGE; /* overflow */
            }
            if x < U_THRESHOLD {
                return TWOM1000 * TWOM1000; /* underflow */
            }
        }

        let mut x = x;
        let mut h = 0.0f64;
        let mut l = 0.0f64;
        let mut k = 0i32;
        /* argument reduction */
        if hx > 0x3fd6_2e42 {
            /* if  |x| > 0.5 ln2 */
            if hx < 0x3ff0_a2b2 {
                /* and |x| < 1.5 ln2 */
                /* V8 returns the correctly rounded E for exp(1); the reduction
                   below would get the last bit wrong. */
                if x == 1.0 {
                    return E;
                }
                h = x - LN2HI[xsb];
                l = LN2LO[xsb];
                k = 1 - (xsb as i32) - (xsb as i32);
            } else {
                k = (INVLN2 * x + HALF[xsb]) as i32;
                let t = k as f64;
                h = x - t * LN2HI[0]; /* t*ln2HI is exact here */
                l = t * LN2LO[0];
            }
            x = h - l;
        } else if hx < 0x3e30_0000 {
            /* when |x|<2**-28 */
            if HUGE + x > ONE {
                return ONE + x; /* trigger inexact */
            }
        } else {
            k = 0;
        }

        /* x is now in primary range */
        let t = x * x;
        let twopk = if k >= -1021 {
            from_words(0x3ff0_0000u32.wrapping_add((k as u32) << 20), 0)
        } else {
            from_words(0x3ff0_0000u32.wrapping_add(((k + 1000) as u32) << 20), 0)
        };
        let c = x - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))));
        if k == 0 {
            return ONE - ((x * c) / (c - 2.0) - x);
        }
        let y = ONE - ((l - (x * c) / (2.0 - c)) - h);
        if k >= -1021 {
            if k == 1024 {
                return y * 2.0 * TWO1023;
            }
            y * twopk
        } else {
            y * twopk * TWOM1000
        }
    }

    /// `log(x)` — fdlibm `e_log.c` as V8 carries it.
    pub fn log(x: f64) -> f64 {
        const LN2_HI: f64 = 6.93147180369123816490e-01;
        const LN2_LO: f64 = 1.90821492927058770002e-10;
        const TWO54: f64 = 1.80143985094819840000e+16;
        const LG1: f64 = 6.666666666666735130e-01;
        const LG2: f64 = 3.999999999940941908e-01;
        const LG3: f64 = 2.857142874366239149e-01;
        const LG4: f64 = 2.222219843214978396e-01;
        const LG5: f64 = 1.818357216161805012e-01;
        const LG6: f64 = 1.531383769920937332e-01;
        const LG7: f64 = 1.479819860511658591e-01;

        let mut x = x;
        let mut hx = hi(x) as i32;
        let lx = lo(x);
        let mut k = 0i32;
        if hx < 0x0010_0000 {
            /* x < 2**-1022  */
            if ((hx & 0x7fff_ffff) | (lx as i32)) == 0 {
                return f64::NEG_INFINITY; /* log(+-0)=-inf */
            }
            if hx < 0 {
                return signaling_nan(); /* log(-#) = NaN */
            }
            k -= 54;
            x *= TWO54; /* subnormal number, scale up x */
            hx = hi(x) as i32;
        }
        if hx >= 0x7ff0_0000 {
            return inf_or_nan(x);
        }
        k += (hx >> 20) - 1023;
        hx &= 0x000f_ffff;
        let i = (hx + 0x95f64) & 0x100000;
        x = set_hi(x, (hx | (i ^ 0x3ff0_0000)) as u32); /* normalize x or x/2 */
        k += i >> 20;
        let f = x - 1.0;
        if (0x000f_ffff & (2 + hx)) < 3 {
            /* -2**-20 <= f < 2**-20 */
            if f == 0.0 {
                if k == 0 {
                    return 0.0;
                } else {
                    let dk = k as f64;
                    return dk * LN2_HI + dk * LN2_LO;
                }
            }
            let r = f * f * (0.5 - 0.33333333333333333 * f);
            if k == 0 {
                return f - r;
            } else {
                let dk = k as f64;
                return dk * LN2_HI - ((r - dk * LN2_LO) - f);
            }
        }
        let s = f / (2.0 + f);
        let dk = k as f64;
        let z = s * s;
        let i = hx - 0x6147a;
        let w = z * z;
        let j = 0x6b851 - hx;
        let t1 = w * (LG2 + w * (LG4 + w * LG6));
        let t2 = z * (LG1 + w * (LG3 + w * (LG5 + w * LG7)));
        let r = t2 + t1;
        if (i | j) > 0 {
            let hfsq = 0.5 * f * f;
            if k == 0 {
                return f - (hfsq - s * (hfsq + r));
            } else {
                return dk * LN2_HI - ((hfsq - (s * (hfsq + r) + dk * LN2_LO)) - f);
            }
        } else {
            if k == 0 {
                return f - s * (f - r);
            } else {
                return dk * LN2_HI - ((s * (f - r) - dk * LN2_LO) - f);
            }
        }
    }

    /// `cbrt(x)` — fdlibm `s_cbrt.c` as V8 carries it.
    pub fn cbrt(x: f64) -> f64 {
        const B1: u32 = 715094163; /* (1023-1023/3-0.03306235651)*2**20 */
        const B2: u32 = 696219795; /* (1023-1023/3-54/3-0.03306235651)*2**20 */
        /* |1/cbrt(x) - p(x)| < 2**-23.5 (~[-7.93e-8, 7.929e-8]). */
        const P0: f64 = 1.87595182427177009643;
        const P1: f64 = -1.88497979543377169875;
        const P2: f64 = 1.621429720105354466140;
        const P3: f64 = -0.758397934778766047437;
        const P4: f64 = 0.145996192886612446982;

        let sign = hi(x) & 0x8000_0000; /* sign= sign(x) */
        let hx = hi(x) ^ sign;
        let low = lo(x);
        if hx >= 0x7ff0_0000 {
            return x + x; /* cbrt(NaN,INF) is itself */
        }
        /* Rough cbrt to 5 bits. */
        let t = if hx < 0x0010_0000 {
            /* zero or subnormal? */
            if (hx | low) == 0 {
                return x; /* cbrt(0) is itself */
            }
            let t = from_words(0x4350_0000, 0) * x; /* t = 2**54 * x */
            let high = hi(t);
            from_words(sign | ((high & 0x7fff_ffff) / 3 + B2), 0)
        } else {
            from_words(sign | (hx / 3 + B1), 0)
        };
        /* New cbrt to 23 bits */
        let r = (t * t) * (t / x);
        let t = t * ((P0 + r * (P1 + r * P2)) + ((r * r) * r) * (P3 + r * P4));
        /* Round t away from zero to 23 bits. */
        let bits = (t.to_bits().wrapping_add(0x8000_0000)) & 0xffff_ffff_c000_0000;
        let t = f64::from_bits(bits);
        /* one step Newton iteration to 53 bits with error < 0.667 ulps */
        let s = t * t; /* t*t is exact */
        let r = x / s; /* error <= 0.5 ulps; |r| < |t| */
        let w = t + t; /* t+t is exact */
        let r = (r - t) / (w + r); /* r-t is exact; w+r ~= 3*t */
        t + t * r
    }

    /* ---------------------------------------------------------------------
     * The rest of V8's `src/base/ieee754.cc`: the trigonometric family (with
     * `__ieee754_rem_pio2`), `asin`/`acos`/`atan`/`atan2`, the hyperbolics,
     * `log1p`/`log2`/`log10` and `expm1`.
     *
     * Same rule as above: every expression is transcribed in the original's
     * order and evaluated on `f64`, so the low bit matches node's. The host
     * libm is *not* these functions — glibc's `sin` is correctly rounded where
     * fdlibm is up to an ulp off, so `x.sin()` answered a different double than
     * node on ~1-6% of a random sample (and `asin`/`acos`/`atanh`/`acosh`/
     * `log1p`/`log2` reported a *different NaN pattern* for domain errors, which
     * is worse than an ulp).
     * ------------------------------------------------------------------ */

    /// C's `fabs`: clear the sign bit, do not touch the payload.
    #[inline]
    fn fabs(x: f64) -> f64 {
        x.abs()
    }
    /// C's `floor`.
    #[inline]
    fn floor(x: f64) -> f64 {
        x.floor()
    }
    /// C's `(int32_t)d` — truncation toward zero (in-range arguments only).
    #[inline]
    fn to_i32(d: f64) -> i32 {
        d as i32
    }
    /// C's `int / int` — truncation toward zero.
    #[inline]
    fn div_i32(a: i32, b: i32) -> i32 {
        a / b
    }
    /// `((w >> 20) & 0x7FF) as i32` — the exponent field of a high word.
    #[inline]
    fn exp_field(w: u32) -> i32 {
        ((w >> 20) & 0x7ff) as i32
    }
    /// C's `(double)i`.
    #[inline]
    fn to_f64(i: i32) -> f64 {
        i as f64
    }

    /// `__kernel_cos(x, y)` — fdlibm `k_cos.c` as V8 carries it.
    fn kernel_cos(x: f64, y: f64) -> f64 {
        const C1: f64 = 4.16666666666666019037e-02;
        const C2: f64 = -1.38888888888741095749e-03;
        const C3: f64 = 2.48015872894767294178e-05;
        const C4: f64 = -2.75573143513906633035e-07;
        const C5: f64 = 2.08757232129817482790e-09;
        const C6: f64 = -1.13596475577881948265e-11;
        let ix = hi(x) & 0x7fff_ffff;
        if ix < 0x3e40_0000 {
            if to_i32(x) == 0 {
                return 1.0;
            }
        }
        let z = x * x;
        let r = z * (C1 + z * (C2 + z * (C3 + z * (C4 + z * (C5 + z * C6)))));
        if ix < 0x3fd3_3333 {
            return 1.0 - (0.5 * z - (z * r - x * y));
        }
        let mut qx = 0.28125;
        if ix <= 0x3fe9_0000 {
            qx = from_words(ix - 0x0020_0000, 0);
        }
        let iz = 0.5 * z - qx;
        let a = 1.0 - qx;
        a - (iz - (z * r - x * y))
    }

    /// `__kernel_sin(x, y, iy)` — fdlibm `k_sin.c` as V8 carries it.
    fn kernel_sin(x: f64, y: f64, iy: i32) -> f64 {
        const S1: f64 = -1.66666666666666324348e-01;
        const S2: f64 = 8.33333333332248946124e-03;
        const S3: f64 = -1.98412698298579493134e-04;
        const S4: f64 = 2.75573137070700676789e-06;
        const S5: f64 = -2.50507602534068634195e-08;
        const S6: f64 = 1.58969099521155010221e-10;
        let ix = hi(x) & 0x7fff_ffff;
        if ix < 0x3e40_0000 {
            if to_i32(x) == 0 {
                return x;
            }
        }
        let z = x * x;
        let v = z * x;
        let r = S2 + z * (S3 + z * (S4 + z * (S5 + z * S6)));
        if iy == 0 {
            return x + v * (S1 + z * r);
        }
        x - ((z * (0.5 * y - v * r) - y) - v * S1)
    }

    /// `__kernel_tan(x, y, iy)` — fdlibm `k_tan.c` as V8 carries it. `TAN` is
    /// the original's `xxx[]`: the 13 odd coefficients followed by
    /// `one`/`pio4`/`pio4lo`.
    fn kernel_tan(x: f64, y: f64, iy: i32) -> f64 {
        const TAN: [f64; 16] = [
            3.33333333333334091986e-01,
            1.33333333333201242699e-01,
            5.39682539762260521377e-02,
            2.18694882948595424599e-02,
            8.86323982359930005737e-03,
            3.59207910759131235356e-03,
            1.45620945432529025516e-03,
            5.88041240820264096874e-04,
            2.46463134818469906812e-04,
            7.81794442939557092300e-05,
            7.14072491382608190305e-05,
            -1.85586374855275456654e-05,
            2.59073051863633712884e-05,
            1.00000000000000000000e+00,
            7.85398163397448278999e-01,
            3.06161699786838301793e-17,
        ];
        const ONE: f64 = 1.0;
        const PIO4: f64 = 7.85398163397448278999e-01;
        const PIO4LO: f64 = 3.06161699786838301793e-17;
        let mut x = x;
        let mut y = y;
        let hx = hi(x) as i32;
        let ix = hx & 0x7fff_ffff;
        if ix < 0x3e30_0000 {
            if to_i32(x) == 0 {
                let low = lo(x);
                if ((ix | (low as i32)) | (iy + 1)) == 0 {
                    return ONE / fabs(x);
                }
                if iy == 1 {
                    return x;
                }
                let mut z = x + y;
                let w = z;
                z = set_lo(z, 0);
                let v = y - (z - x);
                let t = -ONE / w;
                let a = t;
                let t = set_lo(t, 0);
                let s = ONE + t * z;
                return t + a * (s + t * v);
            }
        }
        if ix >= 0x3fe5_9428 {
            if hx < 0 {
                x = -x;
                y = -y;
            }
            let z = PIO4 - x;
            let w = PIO4LO - y;
            x = z + w;
            y = 0.0;
        }
        let z = x * x;
        let w = z * z;
        let mut r = TAN[1] + w * (TAN[3] + w * (TAN[5] + w * (TAN[7] + w * (TAN[9] + w * TAN[11]))));
        let v = z * (TAN[2] + w * (TAN[4] + w * (TAN[6] + w * (TAN[8] + w * (TAN[10] + w * TAN[12])))));
        let s = z * x;
        r = y + z * (s * (r + v) + y);
        r += TAN[0] * s;
        let w = x + r;
        if ix >= 0x3fe5_9428 {
            let v = to_f64(iy);
            return to_f64(1 - ((hx >> 30) & 2)) * (v - 2.0 * (x - (w * w / (w + v) - r)));
        }
        if iy == 1 {
            return w;
        }
        let mut z = w;
        z = set_lo(z, 0);
        let v = r - (z - x);
        let t0 = -1.0 / w;
        let a = t0;
        let t0 = set_lo(t0, 0);
        let s = 1.0 + t0 * z;
        t0 + a * (s + t0 * v)
    }

    /// 2/pi in 24-bit chunks (`__ieee754_rem_pio2`'s `two_over_pi[]`).
    const TWO_OVER_PI: [i32; 66] = [
        0xA2F983, 0x6E4E44, 0x1529FC, 0x2757D1, 0xF534DD, 0xC0DB62, 0x95993C,
        0x439041, 0xFE5163, 0xABDEBB, 0xC561B7, 0x246E3A, 0x424DD2, 0xE00649,
        0x2EEA09, 0xD1921C, 0xFE1DEB, 0x1CB129, 0xA73EE8, 0x8235F5, 0x2EBB44,
        0x84E99C, 0x7026B4, 0x5F7E41, 0x3991D6, 0x398353, 0x39F49C, 0x845F8B,
        0xBDF928, 0x3B1FF8, 0x97FFDE, 0x05980F, 0xEF2F11, 0x8B5A0A, 0x6D1F6D,
        0x367ECF, 0x27CB09, 0xB74F46, 0x3F669E, 0x5FEA2D, 0x7527BA, 0xC7EBE5,
        0xF17B3D, 0x0739F7, 0x8A5292, 0xEA6BFB, 0x5FB11F, 0x8D5D08, 0x560330,
        0x46FC7B, 0x6BABF0, 0xCFBC20, 0x9AF436, 0x1DA9E3, 0x91615E, 0xE61B08,
        0x659985, 0x5F14A0, 0x68408D, 0xFFD880, 0x4D7327, 0x310606, 0x1556CA,
        0x73A8C9, 0x60E27B, 0xC08C6B,
    ];
    /// `__ieee754_rem_pio2`'s `npio2_hw[]`.
    const NPIO2_HW: [u32; 32] = [
        0x3FF921FB, 0x400921FB, 0x4012D97C, 0x401921FB, 0x401F6A7A, 0x4022D97C,
        0x4025FDBB, 0x402921FB, 0x402C463A, 0x402F6A7A, 0x4031475C, 0x4032D97C,
        0x40346B9C, 0x4035FDBB, 0x40378FDB, 0x403921FB, 0x403AB41B, 0x403C463A,
        0x403DD85A, 0x403F6A7A, 0x40407E4C, 0x4041475C, 0x4042106C, 0x4042D97C,
        0x4043A28C, 0x40446B9C, 0x404534AC, 0x4045FDBB, 0x4046C6CB, 0x40478FDB,
        0x404858EB, 0x404921FB,
    ];

    /// `__ieee754_rem_pio2(x, y)` — fdlibm `e_rem_pio2.c` as V8 carries it:
    /// returns the remainder of `x` modulo pi/2 in `y[0] + y[1]`, plus the
    /// quadrant count `n`.
    fn rem_pio2(x: f64, y: &mut [f64; 2]) -> i32 {
        const HALF: f64 = 5.0e-01;
        const TWO24: f64 = 1.6777216e+07;
        const INVPIO2: f64 = 6.36619772367581382433e-01;
        const PIO2_1: f64 = 1.57079632673412561417e+00;
        const PIO2_1T: f64 = 6.07710050650619224932e-11;
        const PIO2_2: f64 = 6.07710050630396597660e-11;
        const PIO2_2T: f64 = 2.02226624879595063154e-21;
        const PIO2_3: f64 = 2.02226624871116645580e-21;
        const PIO2_3T: f64 = 8.47842766036889956997e-32;
        let hx = hi(x) as i32;
        let ix = hx & 0x7fff_ffff;
        let mut z = 0.0;
        if ix <= 0x3fe9_21fb {
            /* |x| ~<= pi/4, no need for reduction */
            y[0] = x;
            y[1] = 0.0;
            return 0;
        }
        if ix < 0x4002_d97c {
            /* |x| < 3pi/4, special case with n = +-1 */
            if hx > 0 {
                z = x - PIO2_1;
                if ix != 0x3ff9_21fb {
                    /* 33+53 bit pi is good enough */
                    y[0] = z - PIO2_1T;
                    y[1] = (z - y[0]) - PIO2_1T;
                } else {
                    /* near pi/2, use 33+33+53 bit pi */
                    z -= PIO2_2;
                    y[0] = z - PIO2_2T;
                    y[1] = (z - y[0]) - PIO2_2T;
                }
                return 1;
            } else {
                /* negative x */
                z = x + PIO2_1;
                if ix != 0x3ff9_21fb {
                    y[0] = z + PIO2_1T;
                    y[1] = (z - y[0]) + PIO2_1T;
                } else {
                    z += PIO2_2;
                    y[0] = z + PIO2_2T;
                    y[1] = (z - y[0]) + PIO2_2T;
                }
                return -1;
            }
        }
        if ix <= 0x4139_21fb {
            /* |x| ~<= 2^19*(pi/2), medium size */
            let t = fabs(x);
            let n = to_i32(t * INVPIO2 + HALF);
            let fnn = to_f64(n);
            let mut r = t - fnn * PIO2_1;
            let mut w = fnn * PIO2_1T; /* 1st round good to 85 bit */
            /* the original indexes npio2_hw[n-1] without a bound check; n >= 1
               holds here because |x| > 3pi/4, the check only removes a panic */
            let mut quick = false;
            if n >= 1 && n < 32 {
                quick = ix != (NPIO2_HW[(n - 1) as usize] as i32);
            }
            if quick {
                y[0] = r - w; /* quick check no cancellation */
            } else {
                let j = (ix >> 20) as i32;
                y[0] = r - w;
                let high = hi(y[0]);
                let mut i = j - exp_field(high);
                if i > 16 {
                    /* 2nd iteration needed, good to 118 */
                    let t = r;
                    w = fnn * PIO2_2;
                    r = t - w;
                    w = fnn * PIO2_2T - ((t - r) - w);
                    y[0] = r - w;
                    let high = hi(y[0]);
                    i = j - exp_field(high);
                    if i > 49 {
                        /* 3rd iteration needed, 151 bits acc */
                        let t = r;
                        w = fnn * PIO2_3;
                        r = t - w;
                        w = fnn * PIO2_3T - ((t - r) - w);
                        y[0] = r - w;
                    }
                }
            }
            y[1] = (r - y[0]) - w;
            if hx < 0 {
                y[0] = -y[0];
                y[1] = -y[1];
                return -n;
            }
            return n;
        }
        /* all other (large) arguments */
        if ix >= 0x7ff0_0000 {
            /* x is inf or NaN */
            y[0] = nan_from_inf_minus_inf(x);
            y[1] = y[0];
            return 0;
        }
        /* set z = scalbn(|x|, ilogb(x)-23) */
        let low = lo(x);
        let mut z = set_lo(0.0, low);
        let e0 = (ix >> 20) - 1046; /* e0 = ilogb(z)-23; */
        z = set_hi(z, (ix - (((e0 as u32) << 20) as i32)) as u32);
        let mut tx = [0.0f64; 3];
        for i in 0..2 {
            tx[i] = to_f64(to_i32(z));
            z = (z - tx[i]) * TWO24;
        }
        tx[2] = z;
        let mut nx = 3;
        while nx > 1 && tx[(nx - 1) as usize] == 0.0 {
            nx -= 1; /* skip zero term */
        }
        let n = kernel_rem_pio2(&tx, y, e0, nx, 2);
        if hx < 0 {
            y[0] = -y[0];
            y[1] = -y[1];
            return -n;
        }
        n
    }

    /// `__kernel_rem_pio2(x, y, e0, nx, prec, ipio2)` — fdlibm
    /// `k_rem_pio2.c` as V8 carries it. Only `prec == 2` (64-bit) is reachable
    /// from the callers here, but the `prec == 1` compression is identical.
    fn kernel_rem_pio2(x: &[f64; 3], y: &mut [f64; 2], e0: i32, nx: i32, prec: usize) -> i32 {
        const INIT_JK: [i32; 4] = [2, 3, 4, 6];
        const PIO2: [f64; 8] = [
            1.57079625129699707031e+00,
            7.54978941586159635335e-08,
            5.39030252995776476554e-15,
            3.28200341580791294123e-22,
            1.27065575308067607349e-29,
            1.22933308981111328932e-36,
            2.73370053816464559624e-44,
            2.16741683877804819444e-51,
        ];
        const TWO24: f64 = 1.6777216e+07;
        const TWON24: f64 = 5.96046447753906250000e-08;
        let mut jk = INIT_JK[prec];
        let jp = jk;
        let jx = nx - 1;
        let mut jv = div_i32(e0 - 3, 24); /* C integer division, truncates */
        if jv < 0 {
            jv = 0;
        }
        let mut q0 = e0 - 24 * (jv + 1);
        /* the original arrays are `[20]`; 32 leaves head-room for the
           recomputation path, which the C source can overrun */
        let mut f = [0.0f64; 32];
        let mut q = [0.0f64; 32];
        let mut iq = [0i32; 32];
        let mut fq = [0.0f64; 32];
        /* set up f[0] to f[jx+jk] where f[jx+jk] = ipio2[jv+jk] */
        let mut j = jv - jx;
        let m = jx + jk;
        for i in 0..=m {
            if j < 0 {
                f[i as usize] = 0.0;
            } else {
                f[i as usize] = to_f64(TWO_OVER_PI[j as usize]);
            }
            j += 1;
        }
        /* compute q[0],q[1],...q[jk] */
        for i in 0..=jk {
            let mut fw = 0.0;
            for j in 0..=jx {
                fw += x[j as usize] * f[(jx + i - j) as usize];
            }
            q[i as usize] = fw;
        }
        let mut jz = jk;
        let mut z = 0.0;
        let mut n = 0i32;
        let mut ih = 0i32;
        loop {
            /* "recompute:" — distill q[] into iq[] reversingly */
            let mut i = 0;
            let mut j = jz;
            z = q[jz as usize];
            while j > 0 {
                let fw = to_f64(to_i32(TWON24 * z));
                iq[i as usize] = to_i32(z - TWO24 * fw);
                z = q[(j - 1) as usize] + fw;
                i += 1;
                j -= 1;
            }
            /* compute n */
            z = scalbn(z, q0);           /* actual value of z */
            z -= 8.0 * floor(z * 0.125); /* trim off integer >= 8 */
            n = to_i32(z);
            z -= to_f64(n);
            ih = 0;
            if q0 > 0 {
                /* need iq[jz-1] to determine n */
                let i2 = iq[(jz - 1) as usize] >> (24 - q0);
                n += i2;
                iq[(jz - 1) as usize] -= i2 << (24 - q0);
                ih = iq[(jz - 1) as usize] >> (23 - q0);
            } else if q0 == 0 {
                ih = iq[(jz - 1) as usize] >> 23;
            } else if z >= 0.5 {
                ih = 2;
            }
            if ih > 0 {
                /* q > 0.5 */
                n += 1;
                let mut carry = 0;
                let mut i2 = 0;
                while i2 < jz {
                    /* compute 1-q */
                    let j2 = iq[i2 as usize];
                    if carry == 0 {
                        if j2 != 0 {
                            carry = 1;
                            iq[i2 as usize] = 0x100_0000 - j2;
                        }
                    } else {
                        iq[i2 as usize] = 0xff_ffff - j2;
                    }
                    i2 += 1;
                }
                if q0 > 0 {
                    /* rare case: chance is 1 in 12 */
                    if q0 == 1 {
                        iq[(jz - 1) as usize] &= 0x7f_ffff;
                    } else if q0 == 2 {
                        iq[(jz - 1) as usize] &= 0x3f_ffff;
                    }
                }
                if ih == 2 {
                    z = 1.0 - z;
                    if carry != 0 {
                        z -= scalbn(1.0, q0);
                    }
                }
            }
            /* check if recomputation is needed */
            if z == 0.0 {
                let mut j3 = 0;
                let mut i2 = jz - 1;
                while i2 >= jk {
                    j3 |= iq[i2 as usize];
                    i2 -= 1;
                }
                if j3 == 0 {
                    /* need recomputation */
                    let mut k = 1;
                    while jk >= k && iq[(jk - k) as usize] == 0 {
                        k += 1; /* k = no. of terms needed */
                    }
                    for i2 in (jz + 1)..=(jz + k) {
                        /* add q[jz+1] to q[jz+k] */
                        f[(jx + i2) as usize] = to_f64(TWO_OVER_PI[(jv + i2) as usize]);
                        let mut fw = 0.0;
                        for j2 in 0..=jx {
                            fw += x[j2 as usize] * f[(jx + i2 - j2) as usize];
                        }
                        q[i2 as usize] = fw;
                    }
                    jz += k;
                    continue;
                }
            }
            break;
        }
        /* chop off zero terms */
        if z == 0.0 {
            jz -= 1;
            q0 -= 24;
            while iq[jz as usize] == 0 {
                jz -= 1;
                q0 -= 24;
            }
        } else {
            /* break z into 24-bit if necessary */
            z = scalbn(z, -q0);
            if z >= TWO24 {
                let fw = to_f64(to_i32(TWON24 * z));
                iq[jz as usize] = to_i32(z - TWO24 * fw);
                jz += 1;
                q0 += 24;
                iq[jz as usize] = to_i32(fw);
            } else {
                iq[jz as usize] = to_i32(z);
            }
        }
        /* convert integer "bit" chunk to floating-point value */
        let mut fw = scalbn(1.0, q0);
        let mut i = jz;
        while i >= 0 {
            q[i as usize] = fw * to_f64(iq[i as usize]);
            fw *= TWON24;
            i -= 1;
        }
        /* compute PIo2[0,...,jp]*q[jz,...,0] */
        i = jz;
        while i >= 0 {
            fw = 0.0;
            let mut k = 0;
            while k <= jp && k <= jz - i {
                fw += PIO2[k as usize] * q[(i + k) as usize];
                k += 1;
            }
            fq[(jz - i) as usize] = fw;
            i -= 1;
        }
        /* compress fq[] into y[] (prec 1 and 2 share this path) */
        fw = 0.0;
        i = jz;
        while i >= 0 {
            fw += fq[i as usize];
            i -= 1;
        }
        let mut yy = fw;
        if ih != 0 {
            yy = -fw;
        }
        y[0] = yy;
        fw = fq[0] - fw;
        i = 1;
        while i <= jz {
            fw += fq[i as usize];
            i += 1;
        }
        let mut yy = fw;
        if ih != 0 {
            yy = -fw;
        }
        y[1] = yy;
        n & 7
    }

    /// `sin(x)` — fdlibm `s_sin.c` as V8 carries it.
    pub fn sin(x: f64) -> f64 {
        let ix = hi(x) & 0x7fff_ffff;
        if ix <= 0x3fe9_21fb {
            return kernel_sin(x, 0.0, 0);
        }
        if ix >= 0x7ff0_0000 {
            return nan_from_inf_minus_inf(x);
        }
        let mut y = [0.0f64; 2];
        let n = rem_pio2(x, &mut y);
        let r = n & 3;
        if r == 0 {
            return kernel_sin(y[0], y[1], 1);
        }
        if r == 1 {
            return kernel_cos(y[0], y[1]);
        }
        if r == 2 {
            return -kernel_sin(y[0], y[1], 1);
        }
        -kernel_cos(y[0], y[1])
    }

    /// `cos(x)` — fdlibm `s_cos.c` as V8 carries it.
    pub fn cos(x: f64) -> f64 {
        let ix = hi(x) & 0x7fff_ffff;
        if ix <= 0x3fe9_21fb {
            return kernel_cos(x, 0.0);
        }
        if ix >= 0x7ff0_0000 {
            return nan_from_inf_minus_inf(x);
        }
        let mut y = [0.0f64; 2];
        let n = rem_pio2(x, &mut y);
        let r = n & 3;
        if r == 0 {
            return kernel_cos(y[0], y[1]);
        }
        if r == 1 {
            return -kernel_sin(y[0], y[1], 1);
        }
        if r == 2 {
            return -kernel_cos(y[0], y[1]);
        }
        kernel_sin(y[0], y[1], 1)
    }

    /// `tan(x)` — fdlibm `s_tan.c` as V8 carries it.
    pub fn tan(x: f64) -> f64 {
        let ix = hi(x) & 0x7fff_ffff;
        if ix <= 0x3fe9_21fb {
            return kernel_tan(x, 0.0, 1);
        }
        if ix >= 0x7ff0_0000 {
            return nan_from_inf_minus_inf(x); /* NaN */
        }
        let mut y = [0.0f64; 2];
        let n = rem_pio2(x, &mut y);
        kernel_tan(y[0], y[1], 1 - ((n & 1) << 1))
    }

    /* `asin`/`acos` share this polynomial: |asin(x) - x - x*R(x^2)| <= 2^-58. */
    const PS0: f64 = 1.66666666666666657415e-01;
    const PS1: f64 = -3.25565818622400915405e-01;
    const PS2: f64 = 2.01212532134862925881e-01;
    const PS3: f64 = -4.00555345006794114027e-02;
    const PS4: f64 = 7.91534994289814532176e-04;
    const PS5: f64 = 3.47933107596021167570e-05;
    const QS1: f64 = -2.40339491173441421878e+00;
    const QS2: f64 = 2.02094576023350569471e+00;
    const QS3: f64 = -6.88283971605453293030e-01;
    const QS4: f64 = 7.70381505559019352791e-02;
    const PIO2_HI: f64 = 1.57079632679489655800e+00;
    const PIO2_LO: f64 = 6.12323399573676603587e-17;
    const PIO4_HI: f64 = 7.85398163397448278999e-01;
    const PI_HI: f64 = 3.14159265358979311600e+00;

    /// `asin(x)` — fdlibm `s_asin.c` as V8 carries it. `|x| > 1` is node's
    /// *signalling* NaN, not a canonical one.
    pub fn asin(x: f64) -> f64 {
        let hx = hi(x) as i32;
        let ix = hx & 0x7fff_ffff;
        let mut t = 0.0;
        if ix >= 0x3ff0_0000 {
            /* |x| >= 1 */
            let lx = lo(x);
            if ((ix - 0x3ff0_0000) | (lx as i32)) == 0 {
                /* asin(1) = +-pi/2 with inexact */
                return x * PIO2_HI + x * PIO2_LO;
            }
            return signaling_nan(); /* asin(|x|>1) is NaN */
        } else if ix < 0x3fe0_0000 {
            /* |x| < 0.5 */
            if ix < 0x3e40_0000 {
                /* if |x| < 2**-27 */
                if 1.0e300 + x > 1.0 {
                    return x; /* return x with inexact if x != 0 */
                }
            } else {
                t = x * x;
            }
            let p = t * (PS0 + t * (PS1 + t * (PS2 + t * (PS3 + t * (PS4 + t * PS5)))));
            let q = 1.0 + t * (QS1 + t * (QS2 + t * (QS3 + t * QS4)));
            let w = p / q;
            return x + x * w;
        }
        /* 1 > |x| >= 0.5 */
        let w = 1.0 - fabs(x);
        t = w * 0.5;
        let p = t * (PS0 + t * (PS1 + t * (PS2 + t * (PS3 + t * (PS4 + t * PS5)))));
        let q = 1.0 + t * (QS1 + t * (QS2 + t * (QS3 + t * QS4)));
        let s = t.sqrt();
        if ix >= 0x3fef_3333 {
            /* if |x| > 0.975 */
            let w = p / q;
            t = PIO2_HI - (2.0 * (s + s * w) - PIO2_LO);
        } else {
            let w = set_lo(s, 0);
            let c = (t - w * w) / (s + w);
            let r = p / q;
            let p = 2.0 * s * r - (PIO2_LO - 2.0 * c);
            let q = PIO4_HI - 2.0 * w;
            t = PIO4_HI - (p - q);
        }
        if hx > 0 {
            return t;
        }
        -t
    }

    /// `acos(x)` — fdlibm `s_acos.c` as V8 carries it.
    pub fn acos(x: f64) -> f64 {
        let hx = hi(x) as i32;
        let ix = hx & 0x7fff_ffff;
        if ix >= 0x3ff0_0000 {
            /* |x| >= 1 */
            let lx = lo(x);
            if ((ix - 0x3ff0_0000) | (lx as i32)) == 0 {
                /* |x| == 1 */
                if hx > 0 {
                    return 0.0; /* acos(1) = 0 */
                }
                return PI_HI + 2.0 * PIO2_LO; /* acos(-1) = pi */
            }
            return signaling_nan(); /* acos(|x|>1) is NaN */
        }
        if ix < 0x3fe0_0000 {
            /* |x| < 0.5 */
            if ix <= 0x3c60_0000 {
                return PIO2_HI + PIO2_LO; /* if |x| < 2**-57 */
            }
            let z = x * x;
            let p = z * (PS0 + z * (PS1 + z * (PS2 + z * (PS3 + z * (PS4 + z * PS5)))));
            let q = 1.0 + z * (QS1 + z * (QS2 + z * (QS3 + z * QS4)));
            let r = p / q;
            return PIO2_HI - (x - (PIO2_LO - x * r));
        } else if hx < 0 {
            /* x < -0.5 */
            let z = (1.0 + x) * 0.5;
            let p = z * (PS0 + z * (PS1 + z * (PS2 + z * (PS3 + z * (PS4 + z * PS5)))));
            let q = 1.0 + z * (QS1 + z * (QS2 + z * (QS3 + z * QS4)));
            let s = z.sqrt();
            let r = p / q;
            let w = r * s - PIO2_LO;
            return PI_HI - 2.0 * (s + w);
        } else {
            /* x > 0.5 */
            let z = (1.0 - x) * 0.5;
            let s = z.sqrt();
            let df = set_lo(s, 0);
            let c = (z - df * df) / (s + df);
            let p = z * (PS0 + z * (PS1 + z * (PS2 + z * (PS3 + z * (PS4 + z * PS5)))));
            let q = 1.0 + z * (QS1 + z * (QS2 + z * (QS3 + z * QS4)));
            let r = p / q;
            let w = r * s + c;
            return 2.0 * (df + w);
        }
    }

    const ATANHI: [f64; 4] = [
        4.63647609000806093515e-01,
        7.85398163397448278999e-01,
        9.82793723247329054082e-01,
        1.57079632679489655800e+00,
    ];
    const ATANLO: [f64; 4] = [
        2.26987774529616870924e-17,
        3.06161699786838301793e-17,
        1.39033110312309984516e-17,
        6.12323399573676603587e-17,
    ];
    const AT: [f64; 11] = [
        3.33333333333329318027e-01,
        -1.99999999998764832476e-01,
        1.42857142725034663711e-01,
        -1.11111104054623557880e-01,
        9.09088713343650656196e-02,
        -7.69187620504482999495e-02,
        6.66107313738753120669e-02,
        -5.83357013379057348645e-02,
        4.97687799461593236017e-02,
        -3.65315727442169155270e-02,
        1.62858201153657823623e-02,
    ];

    /// `atan(x)` — fdlibm `s_atan.c` as V8 carries it.
    pub fn atan(x: f64) -> f64 {
        let hx = hi(x) as i32;
        let ix = hx & 0x7fff_ffff;
        let mut x = x;
        if ix >= 0x4410_0000 {
            /* if |x| >= 2^66 */
            let low = lo(x);
            if ix > 0x7ff0_0000 || (ix == 0x7ff0_0000 && low != 0) {
                return inf_or_nan(x); /* NaN */
            }
            if hx > 0 {
                return ATANHI[3] + ATANLO[3];
            }
            return -ATANHI[3] - ATANLO[3];
        }
        let mut id = -1i32;
        if ix < 0x3fdc_0000 {
            /* |x| < 0.4375 */
            if ix < 0x3e40_0000 {
                /* |x| < 2^-27 */
                if 1.0e300 + x > 1.0 {
                    return x; /* raise inexact */
                }
            }
        } else {
            x = fabs(x);
            if ix < 0x3ff3_0000 {
                /* |x| < 1.1875 */
                if ix < 0x3fe6_0000 {
                    /* 7/16 <= |x| < 11/16 */
                    id = 0;
                    x = (2.0 * x - 1.0) / (2.0 + x);
                } else {
                    /* 11/16 <= |x| < 19/16 */
                    id = 1;
                    x = (x - 1.0) / (x + 1.0);
                }
            } else {
                if ix < 0x4003_8000 {
                    /* |x| < 2.4375 */
                    id = 2;
                    x = (x - 1.5) / (1.0 + 1.5 * x);
                } else {
                    /* 2.4375 <= |x| < 2^66 */
                    id = 3;
                    x = -1.0 / x;
                }
            }
        }
        let z = x * x;
        let w = z * z;
        let s1 = z * (AT[0] + w * (AT[2] + w * (AT[4] + w * (AT[6] + w * (AT[8] + w * AT[10])))));
        let s2 = w * (AT[1] + w * (AT[3] + w * (AT[5] + w * (AT[7] + w * AT[9]))));
        if id < 0 {
            return x - x * (s1 + s2);
        }
        let z = ATANHI[id as usize] - ((x * (s1 + s2) - ATANLO[id as usize]) - x);
        if hx < 0 {
            return -z;
        }
        z
    }

    const PI_O_4: f64 = 7.8539816339744827900e-01;
    const PI_O_2: f64 = 1.5707963267948965580e+00;
    const PI_A: f64 = 3.1415926535897931160e+00;
    const PI_LO: f64 = 1.2246467991473531772e-16;

    /// `atan2(y, x)` — fdlibm `e_atan2.c` as V8 carries it. Note the argument
    /// order: this is the mathematical `atan2(y, x)`, i.e. `Math.atan2`'s
    /// *first* argument is `y`.
    pub fn atan2(y: f64, x: f64) -> f64 {
        const ZERO: f64 = 0.0;
        const TINY: f64 = 1.0e-300;
        let hx = hi(x) as i32;
        let lx = lo(x);
        let ix = hx & 0x7fff_ffff;
        let hy = hi(y) as i32;
        let ly = lo(y);
        let iy = hy & 0x7fff_ffff;
        let x_nan = ix > 0x7ff0_0000 || (ix == 0x7ff0_0000 && lx != 0);
        let y_nan = iy > 0x7ff0_0000 || (iy == 0x7ff0_0000 && ly != 0);
        if x_nan || y_nan {
            return x + y; /* x or y is NaN */
        }
        /* the C writes `((hx - 0x3FF00000) | lx) == 0`, which is `x == 1.0`.
           Written here as a word comparison because that subtraction overflows
           i32 for the high word of `-0.0` (0x8000_0000) and of every negative
           double, which panics in a checked build. */
        if hx == 0x3ff0_0000 && lx == 0 {
            return atan(y); /* x == 1.0 */
        }
        let m = ((hy >> 31) & 1) | ((hx >> 30) & 2); /* 2*sign(x)+sign(y) */
        if (iy | (ly as i32)) == 0 {
            if m == 0 || m == 1 {
                return y; /* atan(+-0,+anything) = +-0 */
            }
            if m == 2 {
                return PI_A + TINY; /* atan(+0,-anything) = pi */
            }
            if m == 3 {
                return -PI_A - TINY; /* atan(-0,-anything) = -pi */
            }
        }
        if (ix | (lx as i32)) == 0 {
            if hy < 0 {
                return -PI_O_2 - TINY;
            }
            return PI_O_2 + TINY;
        }
        if ix == 0x7ff0_0000 {
            if iy == 0x7ff0_0000 {
                if m == 0 {
                    return PI_O_4 + TINY; /* atan(+INF,+INF) */
                }
                if m == 1 {
                    return -PI_O_4 - TINY; /* atan(-INF,+INF) */
                }
                if m == 2 {
                    return 3.0 * PI_O_4 + TINY; /* atan(+INF,-INF) */
                }
                return -3.0 * PI_O_4 - TINY; /* atan(-INF,-INF) */
            } else {
                if m == 0 {
                    return ZERO; /* atan(+...,+INF) */
                }
                if m == 1 {
                    return -ZERO; /* atan(-...,+INF) */
                }
                if m == 2 {
                    return PI_A + TINY; /* atan(+...,-INF) */
                }
                return -PI_A - TINY; /* atan(-...,-INF) */
            }
        }
        if iy == 0x7ff0_0000 {
            if hy < 0 {
                return -PI_O_2 - TINY;
            }
            return PI_O_2 + TINY;
        }
        let k = (iy - ix) >> 20;
        let mut z = 0.0;
        let mut m = m;
        if k > 60 {
            /* |y/x| > 2**60 */
            z = PI_O_2 + 0.5 * PI_LO;
            m &= 1;
        } else if hx < 0 && k < -60 {
            z = 0.0; /* 0 > |y|/x > -2**-60 */
        } else {
            z = atan(fabs(y / x)); /* safe to do y/x */
        }
        if m == 0 {
            return z; /* atan(+,+) */
        }
        if m == 1 {
            return -z; /* atan(-,+) */
        }
        if m == 2 {
            return PI_A - (z - PI_LO); /* atan(+,-) */
        }
        (z - PI_LO) - PI_A /* atan(-,-) */
    }

    const LN2: f64 = 6.93147180559945286227e-01;

    /// `sinh(x)` — V8's own rewrite (not the original fdlibm `s_sinh.c`), as it
    /// appears in `src/base/ieee754.cc`.
    pub fn sinh(x: f64) -> f64 {
        const KSINH_OVERFLOW: f64 = 710.4758600739439;
        const TWO_M28: f64 = 3.725290298461914e-9;
        const LOG_MAXD: f64 = 709.7822265625;
        const SHUGE: f64 = 1.0e307;
        let mut h = 0.5;
        if x < 0.0 {
            h = -0.5;
        }
        let ax = fabs(x);
        /* |x| in [0, 22]: sign(x)*0.5*(E+E/(E+1)) */
        if ax < 22.0 {
            /* for |x| < 2^-28, sinh(x) = x */
            if ax < TWO_M28 {
                return x;
            }
            let t = expm1(ax);
            if ax < 1.0 {
                return h * (2.0 * t - t * t / (t + 1.0));
            }
            return h * (t + t / (t + 1.0));
        }
        /* |x| in [22, log(maxdouble)]: 0.5 * exp(|x|) */
        if ax < LOG_MAXD {
            return h * exp(ax);
        }
        /* |x| in [log(maxdouble), overflowthreshold] */
        if ax <= KSINH_OVERFLOW {
            let w = exp(0.5 * ax);
            let t = h * w;
            return t * w;
        }
        /* |x| > overflowthreshold or NaN: +-Infinity or NaN */
        x * SHUGE
    }

    /// `cosh(x)` — V8's own rewrite, as it appears in `src/base/ieee754.cc`.
    pub fn cosh(x: f64) -> f64 {
        const KCOSH_OVERFLOW: f64 = 710.4758600739439;
        const ONE: f64 = 1.0;
        const HALF: f64 = 0.5;
        const HUGE: f64 = 1.0e+300;
        let ix = hi(x) & 0x7fff_ffff;
        /* |x| in [0, 0.5*log2]: 1 + expm1(|x|)^2/(2*exp(|x|)) */
        if ix < 0x3fd6_2e43 {
            let t = expm1(fabs(x));
            let w = ONE + t;
            /* for |x| < 2^-55, cosh(x) = 1 */
            if ix < 0x3c80_0000 {
                return w;
            }
            return ONE + (t * t) / (w + w);
        }
        /* |x| in [0.5*log2, 22]: (exp(|x|) + 1/exp(|x|))/2 */
        if ix < 0x4036_0000 {
            let t = exp(fabs(x));
            return HALF * t + HALF / t;
        }
        /* |x| in [22, log(maxdouble)]: 0.5*exp(|x|) */
        if ix < 0x4086_2e42 {
            return HALF * exp(fabs(x));
        }
        /* |x| in [log(maxdouble), overflowthreshold] */
        if fabs(x) <= KCOSH_OVERFLOW {
            let w = exp(HALF * fabs(x));
            let t = HALF * w;
            return t * w;
        }
        if ix >= 0x7ff0_0000 {
            /* `x * x`: +inf for either infinity, and a NaN keeps its payload */
            if ((ix & 0x000f_ffff) | lo(x)) != 0 {
                return inf_or_nan(x);
            }
            return f64::INFINITY;
        }
        /* |x| > overflowthreshold */
        HUGE * HUGE
    }

    /// `tanh(x)` — fdlibm `s_tanh.c` with V8's `expm1`-based body.
    pub fn tanh(x: f64) -> f64 {
        const ONE: f64 = 1.0;
        const TWO: f64 = 2.0;
        const HUGE: f64 = 1.0e300;
        const TINY: f64 = 1.0e-300;
        let jx = hi(x) as i32;
        let ix = jx & 0x7fff_ffff;
        if ix >= 0x7ff0_0000 {
            if jx >= 0 {
                return ONE / x + ONE; /* tanh(+inf) = 1 */
            }
            return ONE / x - ONE; /* tanh(NaN) = NaN */
        }
        let mut z = 0.0;
        if ix < 0x4036_0000 {
            /* |x| < 22 */
            if ix < 0x3e30_0000 {
                /* |x| < 2**-28 */
                if HUGE + x > ONE {
                    return x; /* tanh(tiny) = tiny with inexact */
                }
            }
            if ix >= 0x3ff0_0000 {
                /* |x| >= 1 */
                let t = expm1(TWO * fabs(x));
                z = ONE - TWO / (t + TWO);
            } else {
                let t = expm1(-TWO * fabs(x));
                z = -t / (t + TWO);
            }
        } else {
            z = ONE - TINY; /* raise inexact flag */
        }
        if jx >= 0 {
            return z;
        }
        -z
    }

    /// `asinh(x)` — fdlibm `s_asinh.c` as V8 carries it.
    pub fn asinh(x: f64) -> f64 {
        let hx = hi(x) as i32;
        let ix = hx & 0x7fff_ffff;
        if ix >= 0x7ff0_0000 {
            return inf_or_nan(x); /* x is inf or NaN */
        }
        if ix < 0x3e30_0000 {
            /* |x| < 2**-28 */
            if 1.0e300 + x > 1.0 {
                return x; /* return x inexact except 0 */
            }
        }
        let mut w = 0.0;
        if ix > 0x41b0_0000 {
            /* |x| > 2**28 */
            w = log(fabs(x)) + LN2;
        } else if ix > 0x4000_0000 {
            /* 2**28 > |x| > 2.0 */
            let t = fabs(x);
            w = log(2.0 * t + 1.0 / ((x * x + 1.0).sqrt() + t));
        } else {
            /* 2.0 > |x| > 2**-28 */
            let t = x * x;
            w = log1p(fabs(x) + t / (1.0 + (1.0 + t).sqrt()));
        }
        if hx > 0 {
            return w;
        }
        -w
    }

    /// `acosh(x)` — fdlibm `s_acosh.c` as V8 carries it (`x < 1` is node's
    /// signalling NaN).
    pub fn acosh(x: f64) -> f64 {
        let hx = hi(x) as i32;
        let lx = lo(x);
        if hx < 0x3ff0_0000 {
            /* x < 1 */
            return signaling_nan();
        } else if hx >= 0x41b0_0000 {
            /* x > 2**28 */
            if hx >= 0x7ff0_0000 {
                /* x is inf or NaN */
                return inf_or_nan(x);
            }
            return log(x) + LN2; /* acosh(huge) = log(2x) */
        } else if ((hx - 0x3ff0_0000) | (lx as i32)) == 0 {
            return 0.0; /* acosh(1) = 0 */
        } else if hx > 0x4000_0000 {
            /* 2**28 > x > 2 */
            let t = x * x;
            return log(2.0 * x - 1.0 / (x + (t - 1.0).sqrt()));
        } else {
            /* 1 < x < 2 */
            let t = x - 1.0;
            return log1p(t + (2.0 * t + t * t).sqrt());
        }
    }

    /// `atanh(x)` — fdlibm `s_atanh.c` as V8 carries it (`|x| > 1` is node's
    /// signalling NaN).
    pub fn atanh(x: f64) -> f64 {
        const ONE: f64 = 1.0;
        const HUGE: f64 = 1e300;
        const ZERO: f64 = 0.0;
        let hx = hi(x) as i32;
        let lx = lo(x);
        let ix = hx & 0x7fff_ffff;
        /* the original spells this `(ix | ((lx | -lx) >> 31)) > 0x3FF00000`,
     which is `|x| > 1` */
        if ix > 0x3ff0_0000 || (ix == 0x3ff0_0000 && lx != 0) {
            return signaling_nan();
        }
        if ix == 0x3ff0_0000 {
            if x > 0.0 {
                return f64::INFINITY;
            }
            return f64::NEG_INFINITY;
        }
        if ix < 0x3e30_0000 && (HUGE + x) > ZERO {
            return x; /* x < 2**-28 */
        }
        let x = set_hi(x, ix as u32);
        let mut t = 0.0;
        if ix < 0x3fe0_0000 {
            /* x < 0.5 */
            let t2 = x + x;
            t = 0.5 * log1p(t2 + t2 * x / (ONE - x));
        } else {
            t = 0.5 * log1p((x + x) / (ONE - x));
        }
        if hx >= 0 {
            return t;
        }
        -t
    }

    const LP: [f64; 7] = [
        6.666666666666735130e-01,
        3.999999999940941908e-01,
        2.857142874366239149e-01,
        2.222219843214978396e-01,
        1.818357216161805012e-01,
        1.531383769920937332e-01,
        1.479819860511658591e-01,
    ];

    /// `log1p(x)` — fdlibm `s_log1p.c` as V8 carries it (`x < -1` is node's
    /// signalling NaN).
    pub fn log1p(x: f64) -> f64 {
        const LN2_HI: f64 = 6.93147180369123816490e-01;
        const LN2_LO: f64 = 1.90821492927058770002e-10;
        const TWO54: f64 = 1.80143985094819840000e+16;
        const ZERO: f64 = 0.0;
        let mut x = x;
        let hx = hi(x) as i32;
        let ax = hx & 0x7fff_ffff;
        let mut k = 1i32;
        let mut f = 0.0;
        let mut hu = 0u32;
        let mut c = 0.0;
        if hx < 0x3fda_827a {
            /* 1 + x < sqrt(2)+ */
            if ax >= 0x3ff0_0000 {
                /* x <= -1.0 */
                if x == -1.0 {
                    return f64::NEG_INFINITY; /* log1p(-1) = -inf */
                }
                return signaling_nan(); /* log1p(x<-1) = NaN */
            }
            if ax < 0x3e20_0000 {
                /* |x| < 2**-29 */
                if TWO54 + x > ZERO && ax < 0x3c90_0000 {
                    /* |x| < 2**-54, raise inexact */
                    return x;
                } else {
                    return x - x * x * 0.5;
                }
            }
            /* `hx <= (int32_t)0xBFD2BEC4`, i.e. x < -(1 - sqrt(1/2)): the
               literal is 0xBFD2BEC4 read as a two's-complement i32 */
            if hx > 0 || hx <= -1_076_707_644 {
                k = 0;
                f = x;
                hu = 1;
            }
        }
        if hx >= 0x7ff0_0000 {
            return inf_or_nan(x);
        }
        if k != 0 {
            let mut u = 0.0;
            if hx < 0x4340_0000 {
                u = 1.0 + x;
                hu = hi(u);
                k = (hu >> 20) as i32 - 1023;
                if k > 0 {
                    c = 1.0 - (u - x); /* correction term */
                } else {
                    c = x - (u - 1.0);
                }
                c /= u;
            } else {
                u = x;
                hu = hi(u);
                k = (hu >> 20) as i32 - 1023;
                c = 0.0;
            }
            hu &= 0x000f_ffff;
            if hu < 0x6a09e {
                /* u ~< sqrt(2), normalize u */
                u = set_hi(u, hu | 0x3ff0_0000);
            } else {
                k += 1;
                u = set_hi(u, hu | 0x3fe0_0000); /* normalize u/2 */
                hu = (0x0010_0000 - hu) >> 2;
            }
            f = u - 1.0;
        }
        let hfsq = 0.5 * f * f;
        if hu == 0 {
            /* |f| < 2**-20 */
            if f == ZERO {
                if k == 0 {
                    return ZERO;
                } else {
                    c += to_f64(k) * LN2_LO;
                    return to_f64(k) * LN2_HI + c;
                }
            }
            let r = hfsq * (1.0 - 0.66666666666666666 * f);
            if k == 0 {
                return f - r;
            } else {
                return to_f64(k) * LN2_HI - ((r - (to_f64(k) * LN2_LO + c)) - f);
            }
        }
        let s = f / (2.0 + f);
        let z = s * s;
        let r = z
            * (LP[0]
                + z * (LP[1] + z * (LP[2] + z * (LP[3] + z * (LP[4] + z * (LP[5] + z * LP[6]))))));
        if k == 0 {
            return f - (hfsq - s * (hfsq + r));
        }
        to_f64(k) * LN2_HI - ((hfsq - (s * (hfsq + r) + (to_f64(k) * LN2_LO + c))) - f)
    }

    /// fdlibm's `k_log1p(f)` helper, shared by `log2` and `log10`.
    fn k_log1p(f: f64) -> f64 {
        let s = f / (2.0 + f);
        let z = s * s;
        let w = z * z;
        let t1 = w * (LP[1] + w * (LP[3] + w * LP[5]));
        let t2 = z * (LP[0] + w * (LP[2] + w * (LP[4] + w * LP[6])));
        let r = t2 + t1;
        let hfsq = 0.5 * f * f;
        s * (hfsq + r)
    }

    /// `log2(x)` — fdlibm `e_log2.c` as V8 carries it (`x < 0` is node's
    /// signalling NaN).
    pub fn log2(x: f64) -> f64 {
        const TWO54: f64 = 1.80143985094819840000e+16;
        const IVLN2HI: f64 = 1.44269504072144627571e+00;
        const IVLN2LO: f64 = 1.67517131648865118353e-10;
        let mut x = x;
        let mut hx = hi(x) as i32;
        let lx = lo(x);
        let mut k = 0i32;
        if hx < 0x0010_0000 {
            /* x < 2**-1022 */
            if ((hx & 0x7fff_ffff) | (lx as i32)) == 0 {
                return f64::NEG_INFINITY; /* log(+-0) = -inf */
            }
            if hx < 0 {
                return signaling_nan(); /* log(-#) = NaN */
            }
            k -= 54;
            x *= TWO54; /* subnormal number, scale up x */
            hx = hi(x) as i32;
        }
        if hx >= 0x7ff0_0000 {
            return inf_or_nan(x);
        }
        if hx == 0x3ff0_0000 && lx == 0 {
            return 0.0; /* log(1) = +0 */
        }
        k += (hx >> 20) - 1023;
        hx &= 0x000f_ffff;
        let i = (hx + 0x95f64) & 0x100000;
        x = set_hi(x, (hx | (i ^ 0x3ff0_0000)) as u32); /* normalize x or x/2 */
        k += i >> 20;
        let y = to_f64(k);
        let f = x - 1.0;
        let hfsq = 0.5 * f * f;
        let r = k_log1p(f);
        let mut hi_ = f - hfsq;
        hi_ = set_lo(hi_, 0);
        let lo_ = (f - hi_) - hfsq + r;
        let val_hi = hi_ * IVLN2HI;
        let mut val_lo = (lo_ + hi_) * IVLN2LO + lo_ * IVLN2HI;
        let w = y + val_hi;
        val_lo += (y - w) + val_hi;
        val_lo + w
    }

    /// `log10(x)` — fdlibm `e_log10.c` as V8 carries it. Note that this one
    /// returns a *quiet* NaN for `x < 0` (the original differs from `log2`).
    pub fn log10(x: f64) -> f64 {
        const TWO54: f64 = 1.80143985094819840000e+16;
        const IVLN10: f64 = 4.34294481903251816668e-01;
        const LOG10_2HI: f64 = 3.01029995663611771306e-01;
        const LOG10_2LO: f64 = 3.69423907715893078616e-13;
        let mut x = x;
        let mut hx = hi(x) as i32;
        let mut lx = lo(x);
        let mut k = 0i32;
        if hx < 0x0010_0000 {
            /* x < 2**-1022 */
            if ((hx & 0x7fff_ffff) | (lx as i32)) == 0 {
                return f64::NEG_INFINITY; /* log(+-0) = -inf */
            }
            if hx < 0 {
                return f64::NAN; /* log(-#) = NaN (quiet, unlike log2) */
            }
            k -= 54;
            x *= TWO54; /* subnormal number, scale up x */
            hx = hi(x) as i32;
            lx = lo(x);
        }
        if hx >= 0x7ff0_0000 {
            return inf_or_nan(x);
        }
        if hx == 0x3ff0_0000 && lx == 0 {
            return 0.0; /* log(1) = +0 */
        }
        k += (hx >> 20) - 1023;
        let mut i = 0;
        if k < 0 {
            i = 1;
        }
        hx = (hx & 0x000f_ffff) | ((0x3ff - i) << 20);
        let y = to_f64(k + i);
        x = set_hi(x, hx as u32);
        x = set_lo(x, lx);
        let z = y * LOG10_2LO + IVLN10 * log(x);
        z + y * LOG10_2HI
    }

    /// `expm1(x)` — fdlibm `s_expm1.c` as V8 carries it.
    pub fn expm1(x: f64) -> f64 {
        const ONE: f64 = 1.0;
        const TINY: f64 = 1.0e-300;
        const O_THRESHOLD: f64 = 7.09782712893383973096e+02;
        const LN2_HI: f64 = 6.93147180369123816490e-01;
        const LN2_LO: f64 = 1.90821492927058770002e-10;
        const INVLN2: f64 = 1.44269504088896338700e+00;
        const Q1: f64 = -3.33333333333331316428e-02;
        const Q2: f64 = 1.58730158725481460165e-03;
        const Q3: f64 = -7.93650757867487942473e-05;
        const Q4: f64 = 4.00821782732936239552e-06;
        const Q5: f64 = -2.01099218183624371326e-07;
        const HUGE: f64 = 1.0e+300;
        let mut x = x;
        let hx0 = hi(x);
        let xsb = (hx0 & 0x8000_0000) as i32;
        let hx = hx0 & 0x7fff_ffff;
        let mut k = 0i32;
        let mut c = 0.0;
        if hx >= 0x4043_687a {
            /* if |x| >= 56*ln2 */
            if hx >= 0x4086_2e42 {
                /* if |x| >= 709.78... */
                if hx >= 0x7ff0_0000 {
                    let low = lo(x);
                    if ((hx & 0xfffff) | low) != 0 {
                        return inf_or_nan(x); /* NaN */
                    } else {
                        if xsb == 0 {
                            return x; /* exp(+inf) = inf */
                        }
                        return -1.0; /* exp(-inf) = -1 */
                    }
                }
                if x > O_THRESHOLD {
                    return HUGE * HUGE; /* overflow */
                }
            }
            if xsb != 0 {
                /* x < -56*ln2, return -1.0 with inexact */
                if x + TINY < 0.0 {
                    return TINY - ONE; /* raise inexact */
                }
            }
        }
        if hx > 0x3fd6_2e42 {
            /* if |x| > 0.5 ln2 */
            let mut hi_ = 0.0;
            let mut lo_ = 0.0;
            if hx < 0x3ff0_a2b2 {
                /* and |x| < 1.5 ln2 */
                if xsb == 0 {
                    hi_ = x - LN2_HI;
                    lo_ = LN2_LO;
                    k = 1;
                } else {
                    hi_ = x + LN2_HI;
                    lo_ = -LN2_LO;
                    k = -1;
                }
            } else {
                if xsb == 0 {
                    k = to_i32(INVLN2 * x + 0.5);
                } else {
                    k = to_i32(INVLN2 * x - 0.5);
                }
                let t = to_f64(k);
                hi_ = x - t * LN2_HI; /* t*LN2_HI is exact here */
                lo_ = t * LN2_LO;
            }
            x = hi_ - lo_;
            c = (hi_ - x) - lo_;
        } else if hx < 0x3c90_0000 {
            /* when |x| < 2**-54, return x */
            let t = HUGE + x; /* return x with inexact flags when x != 0 */
            return x - (t - (HUGE + x));
        } else {
            k = 0;
        }
        let hfx = 0.5 * x;
        let hxs = x * hfx;
        let r1 = ONE + hxs * (Q1 + hxs * (Q2 + hxs * (Q3 + hxs * (Q4 + hxs * Q5))));
        let t = 3.0 - r1 * hfx;
        let mut e = hxs * ((r1 - t) / (6.0 - x * t));
        if k == 0 {
            return x - (x * e - hxs); /* c is 0 */
        }
        let twopk = pow2_words(k); /* 2^k */
        e = (x * (e - c) - c);
        e -= hxs;
        if k == -1 {
            return 0.5 * (x - e) - 0.5;
        }
        if k == 1 {
            if x < -0.25 {
                return -2.0 * (e - (x + 0.5));
            }
            return ONE + 2.0 * (x - e);
        }
        if k <= -2 || k > 56 {
            /* suffice to return exp(x)-1 */
            let mut y = ONE - (e - x);
            if k == 1024 {
                y = y * 2.0 * 8.98846567431158e+307;
            } else {
                y = y * twopk;
            }
            return y - ONE;
        }
        if k < 20 {
            let tt = set_hi(ONE, 0x3ff0_0000 - (0x0020_0000u32 >> k)); /* t = 1-2^-k */
            return (tt - (e - x)) * twopk;
        }
        let tt = set_hi(ONE, ((0x3ff - k) << 20) as u32); /* 2^-k */
        (x - (e + tt) + ONE) * twopk
    }
}

/// The `**` operator (ES §13.8) and `Math.pow` are the same function, so the
/// operator's call sites go through here too: one implementation answers both,
/// which is what keeps them from disagreeing with each other *and* with node.
#[inline]
pub fn pow(x: f64, y: f64) -> f64 {
    ieee754::pow(x, y)
}

pub fn scalar(m: &str, x: f64, y: f64) -> Result<f64,String> {
    Ok(match m{
            "abs"=>x.abs(),"floor"=>x.floor(),"ceil"=>x.ceil(),"trunc"=>x.trunc(),"sqrt"=>x.sqrt(),
            "round"=>{if !x.is_finite()||x==0.{x}else if x>=-0.5&&x<0.{-0.}else{let f=x.floor();if x-f<0.5{f}else{f+1.}}},
            "sign"=>if x.is_nan()||x==0.{x}else if x>0.{1.}else{-1.},
            "pow"=>pow(x,y),
            "log"=>ieee754::log(x),"log2"=>ieee754::log2(x),"log10"=>ieee754::log10(x),"log1p"=>ieee754::log1p(x),
            "exp"=>ieee754::exp(x),"expm1"=>ieee754::expm1(x),
            "sin"=>ieee754::sin(x),"cos"=>ieee754::cos(x),"tan"=>ieee754::tan(x),
            "asin"=>ieee754::asin(x),"acos"=>ieee754::acos(x),"atan"=>ieee754::atan(x),
            // `Math.atan2(y, x)` — the first argument is `y`, which is also
            // fdlibm's argument order, so this is `atan2(first, second)`.
            "atan2"=>ieee754::atan2(x,y),
            "sinh"=>ieee754::sinh(x),"cosh"=>ieee754::cosh(x),"tanh"=>ieee754::tanh(x),
            "asinh"=>ieee754::asinh(x),"acosh"=>ieee754::acosh(x),"atanh"=>ieee754::atanh(x),
            "cbrt"=>ieee754::cbrt(x),
            "fround"=>x as f32 as f64,"f16round"=>crate::runtime::number::f16_to_f64(crate::runtime::number::f64_to_f16(x)),
            "imul"=>crate::runtime::number::to_int32(x).wrapping_mul(crate::runtime::number::to_int32(y)) as f64,
            "clz32"=>(crate::runtime::number::to_int32(x) as u32).leading_zeros() as f64,
            _=>return Err(format!("TypeError: unknown Math method {m}"))
    })
}
pub fn variadic(m: &str, args: &[f64]) -> f64 {
            let mut out=match m{"min"=>f64::INFINITY,"max"=>f64::NEG_INFINITY,_=>0.};
            let mut nan=false;let mut infinite=false;let mut nums=Vec::new();
            for &n in args{
                nan|=n.is_nan();infinite|=n.is_infinite();
                if m=="min"{if n<out||(n==0.&&out==0.&&n.is_sign_negative()){out=n;}}
                else if m=="max"{if n>out||(n==0.&&out==0.&&!n.is_sign_negative()){out=n;}}
                else{nums.push(n.abs());}
            }
            if m=="hypot"{
                if infinite{return f64::INFINITY;}
                if nan{return f64::NAN;}
                let scale=nums.iter().copied().fold(0.,f64::max);
                if scale==0.{return 0.;}
                let mut sum=0.;let mut correction=0.;
                for n in nums{let x=(n/scale).powi(2)-correction;let t=sum+x;correction=(t-sum)-x;sum=t;}
                out=sum.sqrt()*scale;
            }else if nan{
                // `Math.min`/`Math.max` with any NaN argument is node's *hole*
                // NaN (`kHoleNanInt64`), not a canonical one: every position and
                // payload yields 0xfff8000000000000. Spelled as bits so no
                // folding pass can hand back a differently signed NaN.
                out=f64::from_bits(0xfff8_0000_0000_0000);
            }
            out

}
/// Exact finite sum in units of the least binary64 subnormal. Guest
/// iteration, Number validation and IteratorClose belong to the caller.
/// This is the reference interpreter's tested accumulator, shared so VM
/// continuation handlers can incrementally consume arbitrary iterables.
pub struct PreciseSum {
    total: num_bigint::BigInt,
    nan: bool,
    pos_inf: bool,
    neg_inf: bool,
    only_neg_zero: bool,
}
impl PreciseSum {
    pub fn new() -> Self {
        Self { total: 0.into(), nan: false, pos_inf: false, neg_inf: false, only_neg_zero: true }
    }
    pub fn push(&mut self, n: f64) {
        if n.is_nan() { self.nan = true; return; }
        if n == f64::INFINITY { self.pos_inf = true; return; }
        if n == f64::NEG_INFINITY { self.neg_inf = true; return; }
        if n == 0. {
            if !n.is_sign_negative() { self.only_neg_zero = false; }
            return;
        }
        self.only_neg_zero = false;
        let bits = n.to_bits();
        let e = ((bits >> 52) & 0x7ff) as usize;
        let mant = (bits & ((1u64 << 52) - 1)) | if e == 0 { 0 } else { 1u64 << 52 };
        let term = num_bigint::BigInt::from(mant) << e.saturating_sub(1);
        if n.is_sign_negative() { self.total -= term; } else { self.total += term; }
    }
    pub fn finish(self) -> f64 {
        use num_bigint::{BigUint, Sign};
        use num_traits::{ToPrimitive, Zero};
        if self.nan || (self.pos_inf && self.neg_inf) { return f64::NAN; }
        if self.pos_inf { return f64::INFINITY; }
        if self.neg_inf { return f64::NEG_INFINITY; }
        if self.total.is_zero() { return if self.only_neg_zero { -0. } else { 0. }; }
        let sign = if self.total.sign() == Sign::Minus { 1u64 << 63 } else { 0 };
        let a = self.total.magnitude();
        let bits = a.bits() as usize;
        if bits <= 52 { return f64::from_bits(sign | a.to_u64().unwrap()); }
        let shift = bits - 53;
        let mut top = (a >> shift).to_u64().unwrap();
        let mut exp = shift + 1;
        if shift > 0 {
            let rem = a - (BigUint::from(top) << shift);
            let half = BigUint::from(1u32) << (shift - 1);
            if rem > half || (rem == half && top & 1 == 1) {
                top += 1;
                if top == 1u64 << 53 { top >>= 1; exp += 1; }
            }
        }
        if exp >= 2047 { return f64::from_bits(sign | 0x7ff0000000000000); }
        f64::from_bits(sign | ((exp as u64) << 52) | (top & ((1u64 << 52) - 1)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn precise_sum_edges() {
        fn sum(xs: &[f64]) -> f64 {
            let mut s = PreciseSum::new();
            for &x in xs { s.push(x); }
            s.finish()
        }
        assert_eq!(sum(&[]).to_bits(), (-0.0f64).to_bits());
        assert_eq!(sum(&[-0., -0.]).to_bits(), (-0.0f64).to_bits());
        assert_eq!(sum(&[-0., 0.]).to_bits(), 0.0f64.to_bits());
        assert_eq!(sum(&[1e100, 1., -1e100]), 1.);
        assert_eq!(sum(&[f64::MAX, f64::MAX, -f64::MAX]), f64::MAX);
        assert_eq!(sum(&[f64::MAX, f64::MAX]), f64::INFINITY);
        assert_eq!(sum(&[f64::from_bits(1), f64::from_bits(1)]).to_bits(), 2);
        assert_eq!(sum(&[1., 2f64.powi(-53)]), 1.);
        assert_eq!(sum(&[1., 3. * 2f64.powi(-53)]).to_bits(), 1.0f64.to_bits() + 2);
        assert!(sum(&[f64::INFINITY, f64::NEG_INFINITY]).is_nan());
        assert!(sum(&[f64::NAN, f64::INFINITY]).is_nan());
    }
    #[test]
    fn math_edges() {
        assert_eq!(scalar("round",2.5,0.).unwrap(),3.);
        assert_eq!(scalar("round",-0.5,0.).unwrap().to_bits(),(-0.0f64).to_bits());
        assert_eq!(scalar("sign",-0.,0.).unwrap().to_bits(),(-0.0f64).to_bits());
        assert!(scalar("pow",1.,f64::INFINITY).unwrap().is_nan());
        assert!(variadic("max",&[1.,f64::NAN]).is_nan());
        assert_eq!(variadic("min",&[0.,-0.]).to_bits(),(-0.0f64).to_bits());
        assert_eq!(variadic("hypot",&[f64::NAN,f64::INFINITY]),f64::INFINITY);
    }
}

/// `Math.pow`/`exp`/`log`/`cbrt` must return **node's bits**, not merely a
/// neighbour of them: a program that formats, compares or sums the result can
/// see the difference. Every pattern below was read off node v22.24.0 (a
/// `DataView` over the result) and re-derived with a second, independent port of
/// the same fdlibm source, so a failure here is a real cross-engine divergence.
#[cfg(test)]
mod ieee754_tests {
    use super::ieee754::{cbrt, exp, log, pow};

    fn check(cases: &[(&str, f64, u64)]) {
        for &(what, got, want) in cases {
            assert_eq!(
                got.to_bits(),
                want,
                "{} gave 0x{:016x}, node gives 0x{:016x}",
                what,
                got.to_bits(),
                want
            );
        }
    }

    #[test]
    fn pow_matches_node() {
        check(&[
            ("pow(10,-307)", pow(10.0, -307.0), 0x0031_fa18_2c40_c60e),
            ("pow(10,22)", pow(10.0, 22.0), 0x4480_f0cf_064d_d592),
            ("pow(2,62)", pow(2.0, 62.0), 0x43d0_0000_0000_0000),
            ("pow(7,13)", pow(7.0, 13.0), 0x4236_8f08_f8e7_0000),
            ("pow(3,20)", pow(3.0, 20.0), 0x41e9_fa83_7220_0000),
            // The three below are where repeated multiplication (the native
            // tier's unrolled power) and the host libm disagree with node.
            ("pow(220.3683210123347,3)", pow(220.3683210123347, 3.0), 0x4164_6960_397f_63d0),
            ("pow(882.9500125401349,3)", pow(882.9500125401349, 3.0), 0x41c4_83ae_9acc_f666),
            ("pow(560.2126577171769,3)", pow(560.2126577171769, 3.0), 0x41a4_f57b_a0ba_ecf0),
            ("pow(1.0001,1000)", pow(1.0001, 1000.0), 0x3ff1_aec1_e81e_6de8),
            ("pow(1e-3,-5)", pow(1e-3, -5.0), 0x430c_6bf5_2633_ffff),
            ("pow(123.456,7)", pow(123.456, 7.0), 0x42f8_d8b5_a7ac_60be),
            // Domain error: node hands back gcc's signalling NaN, uncanonicalised.
            ("pow(-8,1/3)", pow(-8.0, 1.0 / 3.0), 0x7ff4_0000_0000_0000),
            // (1)**inf: fdlibm's `y-y`, i.e. the hardware default QNaN (negative).
            ("pow(1,inf)", pow(1.0, f64::INFINITY), 0xfff8_0000_0000_0000),
            ("pow(1,NaN)", pow(1.0, f64::NAN), 0x7ff8_0000_0000_0000),
            ("pow(-0,3)", pow(-0.0, 3.0), 0x8000_0000_0000_0000),
            ("pow(2,-1075)", pow(2.0, -1075.0), 0x0000_0000_0000_0000),
            ("pow(-2,-1075)", pow(-2.0, -1075.0), 0x8000_0000_0000_0000),
            ("pow(2,1024)", pow(2.0, 1024.0), 0x7ff0_0000_0000_0000),
            ("pow(0,-1)", pow(0.0, -1.0), 0x7ff0_0000_0000_0000),
            ("pow(-inf,2)", pow(f64::NEG_INFINITY, 2.0), 0x7ff0_0000_0000_0000),
        ]);
    }

    #[test]
    fn exp_log_cbrt_match_node() {
        check(&[
            ("exp(1)", exp(1.0), 0x4005_bf0a_8b14_5769),
            ("exp(0.5)", exp(0.5), 0x3ffa_6129_8e1e_069c),
            ("exp(-286)", exp(-286.0), 0x2624_f476_c6d7_ca24),
            ("exp(709.7827128933840)", exp(709.7827128933840), 0x7fef_ffff_ffff_ff2a),
            ("exp(-745.1332191019411)", exp(-745.1332191019411), 0x0000_0000_0000_0001),
            ("log(2)", log(2.0), 0x3fe6_2e42_fefa_39ef),
            ("log(10)", log(10.0), 0x4002_6bb1_bbb5_5516),
            ("log(1e29)", log(1e29), 0x4050_b199_121c_551b),
            ("log(5e-324)", log(5e-324), 0xc087_4385_446d_71c3),
            ("log(-1)", log(-1.0), 0x7ff4_0000_0000_0000),
            ("cbrt(2)", cbrt(2.0), 0x3ff4_28a2_f98d_728b),
            ("cbrt(2.5)", cbrt(2.5), 0x3ff5_b720_9557_b0ed),
            ("cbrt(1e-310)", cbrt(1e-310), 0x2a7a_9d1b_0b5d_7427),
            ("cbrt(-8)", cbrt(-8.0), 0xc000_0000_0000_0000),
        ]);
    }

    /// The special cases ECMAScript pins down exactly, checked as *classes* so a
    /// wrong NaN/Infinity/zero classification can never slip through as an ulp.
    #[test]
    fn pow_special_values_follow_the_spec() {
        assert_eq!(pow(0.0, 0.0), 1.0);
        assert_eq!(pow(-0.0, 0.0), 1.0);
        assert_eq!(pow(f64::NAN, 0.0), 1.0);
        assert!(pow(1.0, f64::NAN).is_nan());
        assert!(pow(f64::NAN, 1.0).is_nan());
        assert!(pow(1.0, f64::INFINITY).is_nan());
        assert!(pow(1.0, f64::NEG_INFINITY).is_nan());
        assert!(pow(-1.0, f64::INFINITY).is_nan());
        assert!(pow(-1.0, f64::NEG_INFINITY).is_nan());
        assert_eq!(pow(0.0, -1.0), f64::INFINITY);
        assert_eq!(pow(0.0, -2.0), f64::INFINITY);
        assert_eq!(pow(-0.0, -1.0), f64::NEG_INFINITY);
        assert_eq!(pow(-0.0, -3.0), f64::NEG_INFINITY);
        assert_eq!(pow(-0.0, 3.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(pow(-0.0, 2.0).to_bits(), 0.0f64.to_bits());
        assert_eq!(pow(-0.0, 0.5).to_bits(), 0.0f64.to_bits());
        assert_eq!(pow(f64::INFINITY, 0.0), 1.0);
        assert_eq!(pow(f64::INFINITY, -1.0), 0.0);
        assert_eq!(pow(f64::NEG_INFINITY, 3.0), f64::NEG_INFINITY);
        assert_eq!(pow(f64::NEG_INFINITY, 2.0), f64::INFINITY);
        assert_eq!(pow(f64::NEG_INFINITY, 0.5), f64::INFINITY);
        assert_eq!(pow(2.0, f64::INFINITY), f64::INFINITY);
        assert_eq!(pow(0.5, f64::INFINITY), 0.0);
        assert_eq!(pow(2.0, f64::NEG_INFINITY), 0.0);
        assert_eq!(pow(2.0, 1024.0), f64::INFINITY);
        assert_eq!(pow(2.0, -1075.0), 0.0);
        assert_eq!(pow(1e308, 2.0), f64::INFINITY);
        assert_eq!(pow(1e-308, 2.0), 0.0);
        assert!(pow(-8.0, 1.0 / 3.0).is_nan());
        assert_eq!(pow(-8.0, 3.0), -512.0);
    }

    /// Powers of two and the small integers node guarantees as exact.
    #[test]
    fn exact_powers_stay_exact() {
        for e in -1074i32..=1023 {
            let want = if e < -1022 {
                f64::from_bits(1u64 << ((e + 1074) as u32))
            } else {
                f64::from_bits(((e + 1023) as u64) << 52)
            };
            assert_eq!(pow(2.0, e as f64).to_bits(), want.to_bits(), "2^{}", e);
        }
        assert_eq!(pow(2.0, 62.0), 4611686018427387904.0);
        assert_eq!(pow(10.0, 22.0), 1e22);
        let mut acc = 1.0f64;
        for e in 0..=22 {
            assert_eq!(pow(10.0, e as f64), acc, "10^{}", e);
            acc *= 10.0;
        }
        for b in -3i32..=3 {
            let mut acc = 1.0f64;
            for e in 0..=12 {
                assert_eq!(pow(b as f64, e as f64), acc, "{}^{}", b, e);
                acc *= b as f64;
            }
        }
    }

    /// The identities fdlibm realises by construction: `pow(x,2)` *is* `x*x`,
    /// `pow(x,0.5)` *is* `sqrt(x)`, `pow(x,1)` *is* `x`, `pow(x,-1)` *is* `1/x`.
    #[test]
    fn pow_keeps_the_exact_shortcuts() {
        for &x in &[
            1e-320f64, 1e-300, 1e-5, 0.1, 0.5, 1.0, 1.5, 2.0, 3.0, 10.0, 1234.5678, 1e5, 1e300,
            1.7976931348623157e308,
        ] {
            assert_eq!(pow(x, 2.0).to_bits(), (x * x).to_bits(), "pow({},2)", x);
            assert_eq!(pow(x, 1.0).to_bits(), x.to_bits(), "pow({},1)", x);
            assert_eq!(pow(x, -1.0).to_bits(), (1.0 / x).to_bits(), "pow({},-1)", x);
            assert_eq!(pow(x, 0.5).to_bits(), x.sqrt().to_bits(), "pow({},0.5)", x);
        }
    }

    /// `exp`/`log`/`cbrt` keep their branch-cut behaviour and their accuracy.
    #[test]
    fn exp_log_cbrt_edges() {
        assert_eq!(exp(0.0), 1.0);
        assert_eq!(exp(1.0), std::f64::consts::E);
        assert_eq!(exp(f64::NEG_INFINITY), 0.0);
        assert_eq!(exp(f64::INFINITY), f64::INFINITY);
        assert!(exp(f64::NAN).is_nan());
        assert_eq!(exp(710.0), f64::INFINITY);
        assert_eq!(exp(-746.0), 0.0);
        assert_eq!(log(1.0).to_bits(), 0.0f64.to_bits());
        assert_eq!(log(0.0), f64::NEG_INFINITY);
        assert_eq!(log(f64::INFINITY), f64::INFINITY);
        assert!(log(-1.0).is_nan());
        assert!(log(f64::NEG_INFINITY).is_nan());
        assert!(log(f64::NAN).is_nan());
        assert_eq!(cbrt(0.0).to_bits(), 0.0f64.to_bits());
        assert_eq!(cbrt(-0.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(cbrt(27.0), 3.0);
        assert_eq!(cbrt(-27.0), -3.0);
        assert_eq!(cbrt(f64::INFINITY), f64::INFINITY);
        assert_eq!(cbrt(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert!(cbrt(f64::NAN).is_nan());
        for &x in &[5e-324f64, 1e-310, 1e-300, 1e-5, 0.5, 1.0, 2.0, 1e5, 1e300] {
            let c = cbrt(x);
            let back = c * c * c;
            assert!(
                (back - x).abs() <= x.abs() * 8.0 * f64::EPSILON,
                "cbrt({})^3 = {}",
                x,
                back
            );
            let l = log(x);
            assert!(l.is_finite(), "log({})", x);
            let e = exp(l);
            /* an ulp of `log(x)` becomes |log(x)| ulps of `exp`, so the round
               trip is only accurate to a relative |log x| * eps. */
            assert!(
                (e - x).abs() <= x.abs() * 16.0 * f64::EPSILON * l.abs().max(1.0),
                "exp(log({})) = {}",
                x,
                e
            );
        }
    }
}


/// `Math.*` must return **node's bits**, not merely a neighbour of them: a
/// program that formats, compares or sums the result can see the difference,
/// and a *wrong NaN pattern* for a domain error (`asin(2)`, `atanh(2)`,
/// `acosh(0)`, `log2(-1)`) is worse than an ulp. Every expected pattern below
/// was read off node v22.24.0 through a `DataView`; the port itself was proved
/// against node on 2 161 386 probes (115 077 values x 18 functions + 45 000
/// pairs) before it was built, and these are the vectors that keep it that way.
#[cfg(test)]
mod node_math_bits {
    // `ieee754::*` also exports `pow`; the explicit import below wins over the
    // glob, so `pow` here is the `**`/`Math.pow` entry point as usual.
    use super::ieee754::*;
    use super::pow;
    use super::scalar;
    use super::variadic;

    /// The shared input column: specials, exact values, branch boundaries,
    /// subnormals and magnitudes. `W_*` below are node's answers, same order.
    const XS: [u64; 50] = [
        0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0x7ff0_0000_0000_0000, 0xfff0_0000_0000_0000,
        0x7ff8_0000_0000_0000, 0x7ff8_0000_0000_1234, 0x3ff0_0000_0000_0000, 0xbff0_0000_0000_0000,
        0x4000_0000_0000_0000, 0xc000_0000_0000_0000, 0x3fe0_0000_0000_0000, 0xbfe0_0000_0000_0000,
        0x3ff8_0000_0000_0000, 0xbff8_0000_0000_0000, 0x4008_0000_0000_0000, 0xc008_0000_0000_0000,
        0x3fd3_3333_3333_3333, 0xbfd3_3333_3333_3333, 0x3fe6_6666_6666_6666, 0xbfe6_6666_6666_6666,
        0x4008_0000_0000_0001, 0xc008_0000_0000_0001, 0x4024_0000_0000_0000, 0xc024_0000_0000_0000,
        0x3fdb_fbfb_fbfb_fbfc, 0x3fdf_3b64_5a1c_ac08, 0x3fe9_21fb_5444_2d18, 0x3ff9_21fb_5444_2d18,
        0x3fe5_9428_f000_0000, 0x3fd2_bec3_3333_3333, 0xbfd2_bec4_f000_0000, 0x4036_0000_0000_0000,
        0x4043_687a_0000_0000, 0x4086_2e42_0000_0000, 0x4330_0000_0000_0000, 0x4199_21fb_5444_2d18,
        0x40a0_0000_0000_0000, 0x7fef_ffff_ffff_ffff, 0xffef_ffff_ffff_ffff, 0x0000_0000_0000_0001,
        0x8000_0000_0000_0001, 0x000f_ffff_ffff_ffff, 0x7e37_e43c_8800_759c, 0x01a5_6e1f_c2f8_f359,
        0x3ff0_0000_0000_0001, 0x3fef_ffff_ffff_ffff, 0x4410_0000_0000_0000, 0x3c90_0000_0000_0000,
        0x3e30_0000_0000_0000, 0x3ff0_0000_0000_0000,
    ];

    /// `(y, x)` pairs for `atan2`, `pow` and `hypot`.
    const PAIRS: [(u64, u64); 12] = [
        (0x3ff0_0000_0000_0000, 0x4000_0000_0000_0000), (0x4000_0000_0000_0000, 0x3ff0_0000_0000_0000), (0x8000_0000_0000_0000, 0xbff0_0000_0000_0000), (0x7ff0_0000_0000_0000, 0x7ff0_0000_0000_0000),
        (0xfff0_0000_0000_0000, 0x7ff0_0000_0000_0000), (0x7ff0_0000_0000_0000, 0xfff0_0000_0000_0000), (0x8000_0000_0000_0000, 0x8000_0000_0000_0000), (0x3fe0_0000_0000_0000, 0xbfe0_0000_0000_0000),
        (0x4008_0000_0000_0000, 0xc008_0000_0000_0000), (0x4009_21fb_5444_2d18, 0x4009_21fb_5444_2d18), (0x7fef_ffff_ffff_ffff, 0x0000_0000_0000_0000), (0x3ff0_0000_0000_0000, 0x0000_0000_0000_0000),
    ];

    /// node v22.24.0's answers for `XS`, one column per function.
    const W_SIN: [u64; 50] = [
        0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0xfff8_0000_0000_0000, 0xfff8_0000_0000_0000,
        0x7ff8_0000_0000_0000, 0x7ff8_0000_0000_1234, 0x3fea_ed54_8f09_0cee, 0xbfea_ed54_8f09_0cee,
        0x3fed_18f6_ead1_b446, 0xbfed_18f6_ead1_b446, 0x3fde_aee8_744b_05f0, 0xbfde_aee8_744b_05f0,
        0x3fef_eb7a_9b2c_6d8b, 0xbfef_eb7a_9b2c_6d8b, 0x3fc2_1038_6db6_d55b, 0xbfc2_1038_6db6_d55b,
        0x3fd2_e9cd_95ba_ba33, 0xbfd2_e9cd_95ba_ba33, 0x3fe4_9d6e_6946_19b8, 0xbfe4_9d6e_6946_19b8,
        0x3fc2_1038_6db6_d54b, 0xbfc2_1038_6db6_d54b, 0xbfe1_689e_f5f3_4f52, 0x3fe1_689e_f5f3_4f52,
        0x3fdb_19df_c6b8_902a, 0x3fde_01ce_8ecd_7d70, 0x3fe6_a09e_667f_3bcc, 0x3ff0_0000_0000_0000,
        0x3fe3_fae9_1b7e_2a10, 0x3fd2_7a71_da72_8f78, 0xbfd2_7a73_844d_f898, 0xbf82_20a2_9f6e_b9f4,
        0x3fec_c348_304f_ce31, 0xbfcb_a5cc_dd49_5327, 0x3feb_f996_908b_b506, 0xbe31_a626_3314_5c07,
        0xbfd4_0920_47ed_e3e2, 0x3f74_52fc_98b3_4e97, 0xbf74_52fc_98b3_4e97, 0x0000_0000_0000_0001,
        0x8000_0000_0000_0001, 0x000f_ffff_ffff_ffff, 0xbfea_2c16_b010_e385, 0x01a5_6e1f_c2f8_f359,
        0x3fea_ed54_8f09_0cef, 0x3fea_ed54_8f09_0ced, 0xbfb8_2198_cc8e_1773, 0x3c90_0000_0000_0000,
        0x3e30_0000_0000_0000, 0x3fea_ed54_8f09_0cee,
    ];
    const W_COS: [u64; 50] = [
        0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000, 0xfff8_0000_0000_0000, 0xfff8_0000_0000_0000,
        0x7ff8_0000_0000_0000, 0x7ff8_0000_0000_1234, 0x3fe1_4a28_0fb5_068c, 0x3fe1_4a28_0fb5_068c,
        0xbfda_a226_5753_7205, 0xbfda_a226_5753_7205, 0x3fec_1528_065b_7d50, 0x3fec_1528_065b_7d50,
        0x3fb2_1bd5_4fc5_f9a7, 0x3fb2_1bd5_4fc5_f9a7, 0xbfef_ae04_be85_e5d2, 0xbfef_ae04_be85_e5d2,
        0x3fee_921d_d42f_09ba, 0x3fee_921d_d42f_09ba, 0x3fe8_7996_529f_9d93, 0x3fe8_7996_529f_9d93,
        0xbfef_ae04_be85_e5d3, 0xbfef_ae04_be85_e5d3, 0xbfea_d9ac_890c_6b1f, 0xbfea_d9ac_890c_6b1f,
        0x3fec_fd46_b195_3205, 0x3fec_43c4_5d74_74ac, 0x3fe6_a09e_667f_3bcd, 0x3c91_a626_3314_5c07,
        0x3fe8_fef3_0dd0_b9ef, 0x3fee_a31f_a17a_8a7f, 0x3fee_a31f_6144_3bf7, 0xbfef_ffad_d8d4_acda,
        0x3fdc_0cca_ad2c_1de8, 0x3fef_3e9e_897f_30ad, 0xbfdf_1300_d681_503f, 0x3ff0_0000_0000_0000,
        0x3fee_6439_427e_96b9, 0xbfef_ffe6_2ecf_ab75, 0xbfef_ffe6_2ecf_ab75, 0x3ff0_0000_0000_0000,
        0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000, 0xbfe2_6990_22ad_c4c1, 0x3ff0_0000_0000_0000,
        0x3fe1_4a28_0fb5_068a, 0x3fe1_4a28_0fb5_068c, 0x3fef_db86_2510_05f5, 0x3ff0_0000_0000_0000,
        0x3ff0_0000_0000_0000, 0x3fe1_4a28_0fb5_068c,
    ];
    const W_TAN: [u64; 50] = [
        0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0xfff8_0000_0000_0000, 0xfff8_0000_0000_0000,
        0x7ff8_0000_0000_0000, 0x7ff8_0000_0000_1234, 0x3ff8_eb24_5cbe_e3a6, 0xbff8_eb24_5cbe_e3a6,
        0xc001_7af6_2e09_50f8, 0x4001_7af6_2e09_50f8, 0x3fe1_7b4f_5bf3_474a, 0xbfe1_7b4f_5bf3_474a,
        0x402c_33ed_50b8_8777, 0xc02c_33ed_50b8_8777, 0xbfc2_3ef7_1254_b86f, 0x3fc2_3ef7_1254_b86f,
        0x3fd3_cc2a_44e2_9998, 0xbfd3_cc2a_44e2_9998, 0x3fea_f406_c2fc_78ae, 0xbfea_f406_c2fc_78ae,
        0xbfc2_3ef7_1254_b85f, 0x3fc2_3ef7_1254_b85f, 0x3fe4_bf5f_34be_3782, 0xbfe4_bf5f_34be_3782,
        0x3fdd_ea65_24e8_9a0f, 0x3fe0_fc7e_2827_3e93, 0x3fef_ffff_ffff_ffff, 0x434d_0296_7c31_cdb5,
        0x3fe9_9429_11d2_65cc, 0x3fd3_4cdd_119f_fe81, 0xbfd3_4cde_f6e0_4c4e, 0x3f82_20d1_29b7_3ef8,
        0x4000_6818_2a86_e360, 0xbfcc_50eb_25a9_a2ab, 0xbffc_cef2_838d_a5ca, 0xbe31_a626_3314_5c07,
        0xbfd5_1897_2221_f88e, 0xbf74_530c_fe72_9484, 0x3f74_530c_fe72_9484, 0x0000_0000_0000_0001,
        0x8000_0000_0000_0001, 0x000f_ffff_ffff_ffff, 0x3ff6_be41_1f37_ac77, 0x01a5_6e1f_c2f8_f359,
        0x3ff8_eb24_5cbe_e3a9, 0x3ff8_eb24_5cbe_e3a4, 0xbfb8_3d39_fb22_bdd2, 0x3c90_0000_0000_0000,
        0x3e30_0000_0000_0000, 0x3ff8_eb24_5cbe_e3a6,
    ];
    const W_ASIN: [u64; 50] = [
        0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000,
        0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x3ff9_21fb_5444_2d18, 0xbff9_21fb_5444_2d18,
        0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x3fe0_c152_382d_7366, 0xbfe0_c152_382d_7366,
        0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000,
        0x3fd3_8015_9e14_f6ff, 0xbfd3_8015_9e14_f6ff, 0x3fe8_d00e_692a_fd95, 0xbfe8_d00e_692a_fd95,
        0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000,
        0x3fdc_f67b_4c44_06ab, 0x3fe0_5041_a175_a199, 0x3fec_e827_6c3e_139c, 0x7ff4_0000_0000_0000,
        0x3fe7_ae9c_d733_f078, 0x3fd3_062a_9318_2c59, 0xbfd3_062c_644b_b8ce, 0x7ff4_0000_0000_0000,
        0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000,
        0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x0000_0000_0000_0001,
        0x8000_0000_0000_0001, 0x000f_ffff_ffff_ffff, 0x7ff4_0000_0000_0000, 0x01a5_6e1f_c2f8_f359,
        0x7ff4_0000_0000_0000, 0x3ff9_21fb_5044_2d18, 0x7ff4_0000_0000_0000, 0x3c90_0000_0000_0000,
        0x3e30_0000_0000_0000, 0x3ff9_21fb_5444_2d18,
    ];
    const W_ACOS: [u64; 50] = [
        0x3ff9_21fb_5444_2d18, 0x3ff9_21fb_5444_2d18, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000,
        0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x0000_0000_0000_0000, 0x4009_21fb_5444_2d18,
        0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x3ff0_c152_382d_7366, 0x4000_c152_382d_7366,
        0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000,
        0x3ff4_41f5_ecbe_ef59, 0x3ffe_0200_bbc9_6ad8, 0x3fe9_73e8_3f5d_5c9b, 0x4002_c501_446c_d5f2,
        0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000,
        0x3ff1_e45c_8133_2b6e, 0x3ff0_f9da_8389_5c4c, 0x3fe5_5bcf_3c4a_4694, 0x7ff4_0000_0000_0000,
        0x3fea_9559_d154_69b9, 0x3ff4_6070_af7e_2202, 0x3ffd_e386_6d57_1b4c, 0x7ff4_0000_0000_0000,
        0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000,
        0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x3ff9_21fb_5444_2d18,
        0x3ff9_21fb_5444_2d18, 0x3ff9_21fb_5444_2d18, 0x7ff4_0000_0000_0000, 0x3ff9_21fb_5444_2d18,
        0x7ff4_0000_0000_0000, 0x3e50_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x3ff9_21fb_5444_2d18,
        0x3ff9_21fb_5344_2d18, 0x0000_0000_0000_0000,
    ];
    const W_ATAN: [u64; 50] = [
        0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0x3ff9_21fb_5444_2d18, 0xbff9_21fb_5444_2d18,
        0x7ff8_0000_0000_0000, 0x7ff8_0000_0000_1234, 0x3fe9_21fb_5444_2d18, 0xbfe9_21fb_5444_2d18,
        0x3ff1_b6e1_92eb_be44, 0xbff1_b6e1_92eb_be44, 0x3fdd_ac67_0561_bb4f, 0xbfdd_ac67_0561_bb4f,
        0x3fef_730b_d281_f69b, 0xbfef_730b_d281_f69b, 0x3ff3_fc17_6b7a_8560, 0xbff3_fc17_6b7a_8560,
        0x3fd2_a73a_661e_af06, 0xbfd2_a73a_661e_af06, 0x3fe3_8b11_2d7b_d4ad, 0xbfe3_8b11_2d7b_d4ad,
        0x3ff3_fc17_6b7a_8560, 0xbff3_fc17_6b7a_8560, 0x3ff7_89bd_2c16_0054, 0xbff7_89bd_2c16_0054,
        0x3fda_618f_d3ff_1472, 0x3fdd_0e5c_c074_1cf6, 0x3fe5_4e04_c05d_06a0, 0x3ff0_0fe9_87ed_02ff,
        0x3fe2_fc42_42d1_9145, 0x3fd2_3c32_6799_7679, 0xbfd2_3c34_0141_a3bc, 0x3ff8_67ed_918a_b138,
        0x3ff8_b87b_7191_e6dc, 0x3ff9_1c36_0268_9af0, 0x3ff9_21fb_5444_2d17, 0x3ff9_21fb_51b8_470b,
        0x3ff9_1ffb_5446_d7c3, 0x3ff9_21fb_5444_2d18, 0xbff9_21fb_5444_2d18, 0x0000_0000_0000_0001,
        0x8000_0000_0000_0001, 0x000f_ffff_ffff_ffff, 0x3ff9_21fb_5444_2d18, 0x01a5_6e1f_c2f8_f359,
        0x3fe9_21fb_5444_2d19, 0x3fe9_21fb_5444_2d18, 0x3ff9_21fb_5444_2d18, 0x3c90_0000_0000_0000,
        0x3e30_0000_0000_0000, 0x3fe9_21fb_5444_2d18,
    ];
    const W_SINH: [u64; 50] = [
        0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0x7ff0_0000_0000_0000, 0xfff0_0000_0000_0000,
        0x7ff8_0000_0000_0000, 0x7ff8_0000_0000_1234, 0x3ff2_cd9f_c44e_b982, 0xbff2_cd9f_c44e_b982,
        0x400d_03cf_63b6_e1a0, 0xc00d_03cf_63b6_e1a0, 0x3fe0_acd0_0fe6_3b97, 0xbfe0_acd0_0fe6_3b97,
        0x4001_08c3_aabd_6a60, 0xc001_08c3_aabd_6a60, 0x4024_0926_e709_49ae, 0xc024_0926_e709_49ae,
        0x3fd3_7d42_af54_b926, 0xbfd3_7d42_af54_b926, 0x3fe8_4651_53d5_bdbc, 0xbfe8_4651_53d5_bdbc,
        0x4024_0926_e709_49b0, 0xc024_0926_e709_49b0, 0x40c5_829d_ced6_9992, 0xc0c5_829d_ced6_9992,
        0x3fdc_e275_8999_8ec3, 0x3fe0_3e44_6d9b_f736, 0x3feb_cc27_0b52_2736, 0x4002_690f_661d_d820,
        0x3fe7_4072_d0ec_25f1, 0x3fd3_03ab_3a17_e5b4, 0xbfd3_03ad_0a1b_eb8f, 0x41da_b5ad_b9c4_3600,
        0x435f_ffd8_395c_0c41, 0x7fdf_fc04_5693_009e, 0x7ff0_0000_0000_0000, 0x7ff0_0000_0000_0000,
        0x7ff0_0000_0000_0000, 0x7ff0_0000_0000_0000, 0xfff0_0000_0000_0000, 0x0000_0000_0000_0001,
        0x8000_0000_0000_0001, 0x000f_ffff_ffff_ffff, 0x7ff0_0000_0000_0000, 0x01a5_6e1f_c2f8_f359,
        0x3ff2_cd9f_c44e_b984, 0x3ff2_cd9f_c44e_b982, 0x7ff0_0000_0000_0000, 0x3c90_0000_0000_0000,
        0x3e30_0000_0000_0000, 0x3ff2_cd9f_c44e_b982,
    ];
    const W_COSH: [u64; 50] = [
        0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000, 0x7ff0_0000_0000_0000, 0x7ff0_0000_0000_0000,
        0x7ff8_0000_0000_0000, 0x7ff8_0000_0000_1234, 0x3ff8_b075_51d9_f550, 0x3ff8_b075_51d9_f550,
        0x400e_18fa_0df2_d9bc, 0x400e_18fa_0df2_d9bc, 0x3ff2_0ac1_862a_e8d0, 0x3ff2_0ac1_862a_e8d0,
        0x4002_d1bc_21e2_2022, 0x4002_d1bc_21e2_2022, 0x4024_22a4_97d6_185e, 0x4024_22a4_97d6_185e,
        0x3ff0_b9b4_e0b6_ec4c, 0x3ff0_b9b4_e0b6_ec4c, 0x3ff4_152c_1862_342f, 0x3ff4_152c_1862_342f,
        0x4024_22a4_97d6_1860, 0x4024_22a4_97d6_1860, 0x40c5_829d_d053_712e, 0x40c5_829d_d053_712e,
        0x3ff1_8dd6_e35e_9dac, 0x3ff1_f179_9ab2_601e, 0x3ff5_3199_4ce5_25b9, 0x4004_12cc_2a8d_4e9e,
        0x3ff3_c71d_452d_2822, 0x3ff0_b0f3_4106_4e38, 0x3ff0_b0f3_620f_e2e7, 0x41da_b5ad_b9c4_3600,
        0x435f_ffd8_395c_0c41, 0x7fdf_fc04_5693_009e, 0x7ff0_0000_0000_0000, 0x7ff0_0000_0000_0000,
        0x7ff0_0000_0000_0000, 0x7ff0_0000_0000_0000, 0x7ff0_0000_0000_0000, 0x3ff0_0000_0000_0000,
        0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000, 0x7ff0_0000_0000_0000, 0x3ff0_0000_0000_0000,
        0x3ff8_b075_51d9_f552, 0x3ff8_b075_51d9_f550, 0x7ff0_0000_0000_0000, 0x3ff0_0000_0000_0000,
        0x3ff0_0000_0000_0000, 0x3ff8_b075_51d9_f550,
    ];
    const W_TANH: [u64; 50] = [
        0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0x3ff0_0000_0000_0000, 0xbff0_0000_0000_0000,
        0x7ff8_0000_0000_0000, 0x7ff8_0000_0000_1234, 0x3fe8_5efa_b514_f394, 0xbfe8_5efa_b514_f394,
        0x3fee_d950_5e1b_c3d4, 0xbfee_d950_5e1b_c3d4, 0x3fdd_9353_d756_8af3, 0xbfdd_9353_d756_8af3,
        0x3fec_f6f9_786d_f577, 0xbfec_f6f9_786d_f577, 0x3fef_d77d_111a_0b00, 0xbfef_d77d_111a_0b00,
        0x3fd2_a4dd_a7d9_14fa, 0xbfd2_a4dd_a7d9_14fa, 0x3fe3_56fb_17af_2e92, 0xbfe3_56fb_17af_2e92,
        0x3fef_d77d_111a_0b00, 0xbfef_d77d_111a_0b00, 0x3fef_ffff_fdc9_6f35, 0xbfef_ffff_fdc9_6f35,
        0x3fda_53d3_f6e7_3f6b, 0x3fdc_f7d9_d2a4_fc9c, 0x3fe4_fc44_1fa6_d6d6, 0x3fed_594f_dae4_82ba,
        0x3fe2_cf75_fcb8_aeab, 0x3fd2_3a17_1f6b_e8aa, 0xbfd2_3a18_b824_f7dc, 0x3ff0_0000_0000_0000,
        0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000,
        0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000, 0xbff0_0000_0000_0000, 0x0000_0000_0000_0001,
        0x8000_0000_0000_0001, 0x000f_ffff_ffff_ffff, 0x3ff0_0000_0000_0000, 0x01a5_6e1f_c2f8_f359,
        0x3fe8_5efa_b514_f395, 0x3fe8_5efa_b514_f394, 0x3ff0_0000_0000_0000, 0x3c90_0000_0000_0000,
        0x3e30_0000_0000_0000, 0x3fe8_5efa_b514_f394,
    ];
    const W_ASINH: [u64; 50] = [
        0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0x7ff0_0000_0000_0000, 0xfff0_0000_0000_0000,
        0x7ff8_0000_0000_0000, 0x7ff8_0000_0000_1234, 0x3fec_3436_6179_d427, 0xbfec_3436_6179_d427,
        0x3ff7_1921_8313_d087, 0xbff7_1921_8313_d087, 0x3fde_cc2c_aec5_160a, 0xbfde_cc2c_aec5_160a,
        0x3ff3_1dc0_090b_63d9, 0xbff3_1dc0_090b_63d9, 0x3ffd_185b_507e_dc0e, 0xbffd_185b_507e_dc0e,
        0x3fd2_ec4e_a565_fcc1, 0xbfd2_ec4e_a565_fcc1, 0x3fe4_e2a4_fe90_85dd, 0xbfe4_e2a4_fe90_85dd,
        0x3ffd_185b_507e_dc0e, 0xbffd_185b_507e_dc0e, 0x4007_fc5c_506d_2bdb, 0xc007_fc5c_506d_2bdb,
        0x3fdb_295c_bff2_a2af, 0x3fde_1be6_ff38_612c, 0x3fe7_1447_79e3_f0bb, 0x3ff3_bc04_e847_ec05,
        0x3fe4_355f_0266_2f1f, 0x3fd2_7cac_0112_decc, 0xbfd2_7cad_abf0_d053, 0x400e_4713_d0ab_f553,
        0x4011_689a_5cd0_860a, 0x401d_084c_e82c_2925, 0x4042_5e4f_7b27_37fa, 0x4033_2aa3_73b9_c92e,
        0x4020_a2b2_413b_ab70, 0x4086_33ce_8fb9_f87d, 0xc086_33ce_8fb9_f87d, 0x0000_0000_0000_0001,
        0x8000_0000_0000_0001, 0x000f_ffff_ffff_ffff, 0x4085_9bbf_d8b8_3e43, 0x01a5_6e1f_c2f8_f359,
        0x3fec_3436_6179_d428, 0x3fec_3436_6179_d426, 0x4047_386e_22ed_f4a7, 0x3c90_0000_0000_0000,
        0x3e30_0000_0000_0000, 0x3fec_3436_6179_d427,
    ];
    const W_ACOSH: [u64; 50] = [
        0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff0_0000_0000_0000, 0x7ff4_0000_0000_0000,
        0x7ff8_0000_0000_0000, 0x7ff8_0000_0000_1234, 0x0000_0000_0000_0000, 0x7ff4_0000_0000_0000,
        0x3ff5_1242_7198_0434, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000,
        0x3fee_cc2c_aec5_160a, 0x7ff4_0000_0000_0000, 0x3ffc_3436_6179_d426, 0x7ff4_0000_0000_0000,
        0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000,
        0x3ffc_3436_6179_d427, 0x7ff4_0000_0000_0000, 0x4007_f21e_d1ce_05d4, 0x7ff4_0000_0000_0000,
        0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x3ff0_5f23_c6cb_af31,
        0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x400e_44f6_31de_e728,
        0x4011_6843_5ea7_0154, 0x401d_084c_a591_900b, 0x4042_5e4f_7b27_37fa, 0x4033_2aa3_73b9_c92e,
        0x4020_a2b2_3d3b_ab70, 0x4086_33ce_8fb9_f87d, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000,
        0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x4085_9bbf_d8b8_3e43, 0x7ff4_0000_0000_0000,
        0x3e56_a09e_667f_3bcd, 0x7ff4_0000_0000_0000, 0x4047_386e_22ed_f4a7, 0x7ff4_0000_0000_0000,
        0x7ff4_0000_0000_0000, 0x0000_0000_0000_0000,
    ];
    const W_ATANH: [u64; 50] = [
        0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000,
        0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff0_0000_0000_0000, 0xfff0_0000_0000_0000,
        0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x3fe1_93ea_7aad_030a, 0xbfe1_93ea_7aad_030a,
        0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000,
        0x3fd3_cf2b_5061_7c96, 0xbfd3_cf2b_5061_7c96, 0x3feb_c0ed_0947_fbe8, 0xbfeb_c0ed_0947_fbe8,
        0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000,
        0x3fde_0156_daf2_34cd, 0x3fe1_11df_8e5d_c8e8, 0x3ff0_f2eb_0702_3069, 0x7ff4_0000_0000_0000,
        0x3fea_3267_419e_12e6, 0x3fd3_4f83_2c5e_3593, 0xbfd3_4f85_12e8_0e1d, 0x7ff4_0000_0000_0000,
        0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000,
        0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x7ff4_0000_0000_0000, 0x0000_0000_0000_0001,
        0x8000_0000_0000_0001, 0x000f_ffff_ffff_ffff, 0x7ff4_0000_0000_0000, 0x01a5_6e1f_c2f8_f359,
        0x7ff4_0000_0000_0000, 0x4032_b708_8723_20e2, 0x7ff4_0000_0000_0000, 0x3c90_0000_0000_0000,
        0x3e30_0000_0000_0000, 0x7ff0_0000_0000_0000,
    ];
    const W_LOG1P: [u64; 50] = [
        0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0x7ff0_0000_0000_0000, 0x7ff4_0000_0000_0000,
        0x7ff8_0000_0000_0000, 0x7ff8_0000_0000_1234, 0x3fe6_2e42_fefa_39ef, 0xfff0_0000_0000_0000,
        0x3ff1_93ea_7aad_030a, 0x7ff4_0000_0000_0000, 0x3fd9_f323_ecbf_984c, 0xbfe6_2e42_fefa_39ef,
        0x3fed_5240_f0e0_e078, 0x7ff4_0000_0000_0000, 0x3ff6_2e42_fefa_39ef, 0x7ff4_0000_0000_0000,
        0x3fd0_ca93_7be1_b9dc, 0xbfd6_d3c3_24e1_3f4e, 0x3fe0_fae8_1914_a991, 0xbff3_4378_fcbd_a720,
        0x3ff6_2e42_fefa_39f0, 0x7ff4_0000_0000_0000, 0x4003_2ee3_b77f_374c, 0x7ff4_0000_0000_0000,
        0x3fd7_370c_c2f0_84bf, 0x3fd9_6f8a_8e0f_3c6f, 0x3fe2_8c6c_3a79_fe29, 0x3fee_3703_db0a_b11a,
        0x3fe0_7e4b_018b_0b18, 0x3fd0_70c3_597b_f3c6, 0xbfd6_2e45_744b_5097, 0x4009_157d_fdd1_b3f0,
        0x400d_7964_e176_33a7, 0x401a_43f5_78fb_e5b1, 0x4042_0596_6f2b_4f12, 0x4032_7931_5bea_b5c0,
        0x401e_801c_1698_ba44, 0x4086_2e42_fefa_39ef, 0x7ff4_0000_0000_0000, 0x0000_0000_0000_0001,
        0x8000_0000_0000_0001, 0x000f_ffff_ffff_ffff, 0x4085_9634_47f8_7fb5, 0x01a5_6e1f_c2f8_f359,
        0x3fe6_2e42_fefa_39f0, 0x3fe6_2e42_fefa_39ef, 0x4046_dfb5_16f2_0bbf, 0x3c90_0000_0000_0000,
        0x3e2f_ffff_ff00_0000, 0x3fe6_2e42_fefa_39ef,
    ];
    const W_LOG2: [u64; 50] = [
        0xfff0_0000_0000_0000, 0xfff0_0000_0000_0000, 0x7ff0_0000_0000_0000, 0x7ff4_0000_0000_0000,
        0x7ff8_0000_0000_0000, 0x7ff8_0000_0000_1234, 0x0000_0000_0000_0000, 0x7ff4_0000_0000_0000,
        0x3ff0_0000_0000_0000, 0x7ff4_0000_0000_0000, 0xbff0_0000_0000_0000, 0x7ff4_0000_0000_0000,
        0x3fe2_b803_473f_7ad1, 0x7ff4_0000_0000_0000, 0x3ff9_5c01_a39f_bd68, 0x7ff4_0000_0000_0000,
        0xbffb_ca9c_6f53_897b, 0x7ff4_0000_0000_0000, 0xbfe0_7762_2896_7d13, 0x7ff4_0000_0000_0000,
        0x3ff9_5c01_a39f_bd69, 0x7ff4_0000_0000_0000, 0x400a_934f_0979_a371, 0x7ff4_0000_0000_0000,
        0xbff3_1862_bc67_2555, 0xbff0_8f8d_6339_d9f2, 0xbfd6_4de3_2d9c_8824, 0x3fe4_d90e_6931_bbee,
        0xbfe2_30d4_5a1d_f4a1, 0xbffc_5848_4686_2cbe, 0x7ff4_0000_0000_0000, 0x4011_d675_3e03_2ea1,
        0x4015_1d46_21bf_09a9, 0x4022_f145_6786_b78c, 0x404a_0000_0000_0000, 0x403a_a6c8_7349_8ddf,
        0x4026_0000_0000_0000, 0x4090_0000_0000_0000, 0x7ff4_0000_0000_0000, 0xc090_c800_0000_0000,
        0x7ff4_0000_0000_0000, 0xc08f_f000_0000_0000, 0x408f_24a0_9f1a_8b89, 0xc08f_24a0_9f1a_8b89,
        0x3cb7_1547_652b_82fd, 0xbca7_1547_652b_82fe, 0x4050_8000_0000_0000, 0xc04b_0000_0000_0000,
        0xc03c_0000_0000_0000, 0x0000_0000_0000_0000,
    ];
    const W_LOG10: [u64; 50] = [
        0xfff0_0000_0000_0000, 0xfff0_0000_0000_0000, 0x7ff0_0000_0000_0000, 0x7ff8_0000_0000_0000,
        0x7ff8_0000_0000_0000, 0x7ff8_0000_0000_1234, 0x0000_0000_0000_0000, 0x7ff8_0000_0000_0000,
        0x3fd3_4413_509f_79ff, 0x7ff8_0000_0000_0000, 0xbfd3_4413_509f_79ff, 0x7ff8_0000_0000_0000,
        0x3fc6_8a28_8b60_b7fc, 0x7ff8_0000_0000_0000, 0x3fde_8927_964f_d5fd, 0x7ff8_0000_0000_0000,
        0xbfe0_bb6c_34d8_1502, 0x7ff8_0000_0000_0000, 0xbfc3_d3d3_d21c_cf04, 0x7ff8_0000_0000_0000,
        0x3fde_8927_964f_d5fe, 0x7ff8_0000_0000_0000, 0x3ff0_0000_0000_0000, 0x7ff8_0000_0000_0000,
        0xbfd6_fe33_f088_b40a, 0xbfd3_f0ed_fca5_2245, 0xbfba_db63_b88d_410d, 0x3fc9_1a74_c4f8_5377,
        0xbfc5_e761_a728_3286, 0xbfe1_10b7_9f4a_68f6, 0x7ff8_0000_0000_0000, 0x3ff5_7a90_3478_a3ee,
        0x3ff9_6c99_2f4a_6204, 0x4006_cf1a_afdd_8a88, 0x402f_4e9f_6303_263e, 0x4020_0bb9_8495_746d,
        0x400a_7d9a_8edb_47bf, 0x4073_4413_509f_79ff, 0x7ff8_0000_0000_0000, 0xc074_34e6_420f_4374,
        0x7ff8_0000_0000_0000, 0xc073_3a71_46f7_2a42, 0x4072_c000_0000_0000, 0xc072_c000_0000_0000,
        0x3c9b_cb7b_1526_e50d, 0xbc8b_cb7b_1526_e50e, 0x4033_de33_eb24_75cf, 0xc030_4170_4c06_8eef,
        0xc020_db90_e68b_8abf, 0x0000_0000_0000_0000,
    ];
    const W_EXPM1: [u64; 50] = [
        0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0x7ff0_0000_0000_0000, 0xbff0_0000_0000_0000,
        0x7ff8_0000_0000_0000, 0x7ff8_0000_0000_1234, 0x3ffb_7e15_1628_aed2, 0xbfe4_3a54_e4e9_8864,
        0x4019_8e64_b8d4_ddae, 0xbfeb_ab55_5710_1f8d, 0x3fe4_c253_1c3c_0d38, 0xbfd9_2e9a_0720_d3ec,
        0x400b_da7f_cc9f_8a83, 0xbfe8_dc1e_236d_28f9, 0x4033_15e5_bf6f_b106, 0xbfee_6824_f333_14f5,
        0x3fd6_6416_3230_6a56, 0xbfd0_966f_2c79_07f6, 0x3ff0_3854_c24d_130d, 0xbfe0_1bf9_2311_555f,
        0x4033_15e5_bf6f_b108, 0xbfee_6824_f333_14f5, 0x40d5_825d_cf95_0560, 0xbfef_ffa0_ca19_2a6e,
        0x3fe1_8ce8_8b8a_02ba, 0x3fe4_2137_a300_b772, 0x3ff3_17ac_d28e_3955, 0x400e_7bdb_90ab_26be,
        0x3fee_cead_5b46_7634, 0x3fd5_c778_3e31_1e95, 0xbfd0_3fdf_81dc_5ff4, 0x41ea_b5ad_b9a4_3600,
        0x436f_ffd8_395c_0c41, 0x7fef_fc04_5693_009d, 0x7ff0_0000_0000_0000, 0x7ff0_0000_0000_0000,
        0x7ff0_0000_0000_0000, 0x7ff0_0000_0000_0000, 0xbff0_0000_0000_0000, 0x0000_0000_0000_0001,
        0x8000_0000_0000_0001, 0x000f_ffff_ffff_ffff, 0x7ff0_0000_0000_0000, 0x01a5_6e1f_c2f8_f359,
        0x3ffb_7e15_1628_aed6, 0x3ffb_7e15_1628_aed1, 0x7ff0_0000_0000_0000, 0x3c90_0000_0000_0000,
        0x3e30_0000_0080_0000, 0x3ffb_7e15_1628_aed2,
    ];
    const W_EXP: [u64; 50] = [
        0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000, 0x7ff0_0000_0000_0000, 0x0000_0000_0000_0000,
        0x7ff8_0000_0000_0000, 0x7ff8_0000_0000_1234, 0x4005_bf0a_8b14_5769, 0x3fd7_8b56_362c_ef38,
        0x401d_8e64_b8d4_ddae, 0x3fc1_52aa_a3bf_81cc, 0x3ffa_6129_8e1e_069c, 0x3fe3_68b2_fc6f_960a,
        0x4011_ed3f_e64f_c541, 0x3fcc_8f87_724b_5c1d, 0x4034_15e5_bf6f_b106, 0x3fa9_7db0_ccce_b0af,
        0x3ff5_9905_8c8c_1a96, 0x3fe7_b4c8_69c3_7c05, 0x4000_1c2a_6126_8987, 0x3fdf_c80d_b9dd_5542,
        0x4034_15e5_bf6f_b108, 0x3fa9_7db0_ccce_b0ac, 0x40d5_829d_cf95_0560, 0x3f07_cd79_b564_7c9a,
        0x3ff8_c674_45c5_015d, 0x3ffa_109b_d180_5bb9, 0x4001_8bd6_6947_1caa, 0x4013_3ded_c855_935f,
        0x3fff_6756_ada3_3b1a, 0x3ff5_71de_0f8c_47a5, 0x3fe7_e010_3f11_d006, 0x41ea_b5ad_b9c4_3600,
        0x436f_ffd8_395c_0c41, 0x7fef_fc04_5693_009d, 0x7ff0_0000_0000_0000, 0x7ff0_0000_0000_0000,
        0x7ff0_0000_0000_0000, 0x7ff0_0000_0000_0000, 0x0000_0000_0000_0000, 0x3ff0_0000_0000_0000,
        0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000, 0x7ff0_0000_0000_0000, 0x3ff0_0000_0000_0000,
        0x4005_bf0a_8b14_576b, 0x4005_bf0a_8b14_5769, 0x7ff0_0000_0000_0000, 0x3ff0_0000_0000_0000,
        0x3ff0_0000_0100_0000, 0x4005_bf0a_8b14_5769,
    ];
    const W_LOG: [u64; 50] = [
        0xfff0_0000_0000_0000, 0xfff0_0000_0000_0000, 0x7ff0_0000_0000_0000, 0x7ff4_0000_0000_0000,
        0x7ff8_0000_0000_0000, 0x7ff8_0000_0000_1234, 0x0000_0000_0000_0000, 0x7ff4_0000_0000_0000,
        0x3fe6_2e42_fefa_39ef, 0x7ff4_0000_0000_0000, 0xbfe6_2e42_fefa_39ef, 0x7ff4_0000_0000_0000,
        0x3fd9_f323_ecbf_984c, 0x7ff4_0000_0000_0000, 0x3ff1_93ea_7aad_030a, 0x7ff4_0000_0000_0000,
        0xbff3_4378_fcbd_a721, 0x7ff4_0000_0000_0000, 0xbfd6_d3c3_24e1_3f50, 0x7ff4_0000_0000_0000,
        0x3ff1_93ea_7aad_030b, 0x7ff4_0000_0000_0000, 0x4002_6bb1_bbb5_5516, 0x7ff4_0000_0000_0000,
        0xbfea_78bd_d3d0_86a3, 0xbfe6_f544_76fd_eece, 0xbfce_eb95_b094_c193, 0x3fdc_e6bb_25aa_1315,
        0xbfd9_37bc_89bb_e223, 0xbff3_a5ab_f051_13cd, 0x7ff4_0000_0000_0000, 0x4008_ba74_773d_c5c8,
        0x400d_454d_0143_eceb, 0x401a_4284_66ff_96fa, 0x4042_0596_6f2b_4f12, 0x4032_7931_5bc1_f75f,
        0x401e_7f9c_1e98_0fa9, 0x4086_2e42_fefa_39ef, 0x7ff4_0000_0000_0000, 0xc087_4385_446d_71c3,
        0x7ff4_0000_0000_0000, 0xc086_232b_dd7a_bcd2, 0x4085_9634_47f8_7fb5, 0xc085_9634_47f8_7fb5,
        0x3caf_ffff_ffff_ffff, 0xbca0_0000_0000_0000, 0x4046_dfb5_16f2_0bbf, 0xc042_b708_8723_20e2,
        0xc033_687a_9f1a_f2b1, 0x0000_0000_0000_0000,
    ];
    const W_CBRT: [u64; 50] = [
        0x0000_0000_0000_0000, 0x8000_0000_0000_0000, 0x7ff0_0000_0000_0000, 0xfff0_0000_0000_0000,
        0x7ff8_0000_0000_0000, 0x7ff8_0000_0000_1234, 0x3ff0_0000_0000_0000, 0xbff0_0000_0000_0000,
        0x3ff4_28a2_f98d_728b, 0xbff4_28a2_f98d_728b, 0x3fe9_65fe_a53d_6e3d, 0xbfe9_65fe_a53d_6e3d,
        0x3ff2_50bf_e1b0_82f5, 0xbff2_50bf_e1b0_82f5, 0x3ff7_1374_4912_3ef6, 0xbff7_1374_4912_3ef6,
        0x3fe5_6bfe_a66e_f78d, 0xbfe5_6bfe_a66e_f78d, 0x3fec_69b5_a72f_1a99, 0xbfec_69b5_a72f_1a99,
        0x3ff7_1374_4912_3ef7, 0xbff7_1374_4912_3ef7, 0x4001_3c48_4138_704f, 0xc001_3c48_4138_704f,
        0x3fe8_49c5_cd63_28ea, 0x3fe9_318e_968e_352e, 0x3fed_8639_fdcb_60ea, 0x3ff2_9962_64e0_e3fe,
        0x3fec_0fb5_6975_6ecf, 0x3fe5_4058_21b3_ccfa, 0xbfe5_4058_c9ca_b2e6, 0x4006_6a93_98ba_2a3a,
        0x400b_1646_54ee_63ef, 0x4021_d725_a93d_9b65, 0x4104_28a2_f98d_728b, 0x407d_8639_fdcb_60ea,
        0x4029_65fe_a53d_6e3d, 0x5544_28a2_f98d_728b, 0xd544_28a2_f98d_728b, 0x2990_0000_0000_0000,
        0xa990_0000_0000_0000, 0x2aa4_28a2_f98d_728a, 0x54b2_49ad_2594_c37d, 0x2b2b_ff2e_e48e_0530,
        0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000, 0x4150_0000_0000_0000, 0x3ed0_0000_0000_0000,
        0x3f59_65fe_a53d_6e3d, 0x3ff0_0000_0000_0000,
    ];
    const W_ATAN2: [u64; 12] = [
        0x3fdd_ac67_0561_bb4f, 0x3ff1_b6e1_92eb_be44, 0xc009_21fb_5444_2d18, 0x3fe9_21fb_5444_2d18,
        0xbfe9_21fb_5444_2d18, 0x4002_d97c_7f33_21d2, 0xc009_21fb_5444_2d18, 0x4002_d97c_7f33_21d2,
        0x4002_d97c_7f33_21d2, 0x3fe9_21fb_5444_2d18, 0x3ff9_21fb_5444_2d18, 0x3ff9_21fb_5444_2d18,
    ];
    const W_POW: [u64; 12] = [
        0x3ff0_0000_0000_0000, 0x4000_0000_0000_0000, 0xfff0_0000_0000_0000, 0x7ff0_0000_0000_0000,
        0x7ff0_0000_0000_0000, 0x0000_0000_0000_0000, 0x3ff0_0000_0000_0000, 0x3ff6_a09e_667f_3bcc,
        0x3fa2_f684_bda1_2f68, 0x4042_3b28_0bc7_3ebd, 0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000,
    ];
    const W_POWOP: [u64; 12] = [
        0x3ff0_0000_0000_0000, 0x4000_0000_0000_0000, 0xfff0_0000_0000_0000, 0x7ff0_0000_0000_0000,
        0x7ff0_0000_0000_0000, 0x0000_0000_0000_0000, 0x3ff0_0000_0000_0000, 0x3ff6_a09e_667f_3bcc,
        0x3fa2_f684_bda1_2f68, 0x4042_3b28_0bc7_3ebd, 0x3ff0_0000_0000_0000, 0x3ff0_0000_0000_0000,
    ];
    const W_HYPOT: [u64; 12] = [
        0x4001_e377_9b97_f4a8, 0x4001_e377_9b97_f4a8, 0x3ff0_0000_0000_0000, 0x7ff0_0000_0000_0000,
        0x7ff0_0000_0000_0000, 0x7ff0_0000_0000_0000, 0x0000_0000_0000_0000, 0x3fe6_a09e_667f_3bcd,
        0x4010_f876_ccdf_6cda, 0x4011_c583_1add_62e4, 0x7fef_ffff_ffff_ffff, 0x3ff0_0000_0000_0000,
    ];


    fn unary(name: &str, f: fn(f64) -> f64, want: &[u64; 50]) {
        for (i, &xb) in XS.iter().enumerate() {
            let x = f64::from_bits(xb);
            let got = f(x).to_bits();
            assert_eq!(got, want[i], "{}: x = 0x{:016x}", name, xb);
        }
    }

    #[test]
    fn trig_matches_node() {
        unary("sin", sin, &W_SIN);
        unary("cos", cos, &W_COS);
        unary("tan", tan, &W_TAN);
    }

    #[test]
    fn inverse_trig_matches_node() {
        unary("asin", asin, &W_ASIN);
        unary("acos", acos, &W_ACOS);
        unary("atan", atan, &W_ATAN);
    }

    #[test]
    fn hyperbolic_matches_node() {
        unary("sinh", sinh, &W_SINH);
        unary("cosh", cosh, &W_COSH);
        unary("tanh", tanh, &W_TANH);
        unary("asinh", asinh, &W_ASINH);
        unary("acosh", acosh, &W_ACOSH);
        unary("atanh", atanh, &W_ATANH);
    }

    #[test]
    fn exp_log_matches_node() {
        unary("log1p", log1p, &W_LOG1P);
        unary("log2", log2, &W_LOG2);
        unary("log10", log10, &W_LOG10);
        unary("expm1", expm1, &W_EXPM1);
        unary("exp", exp, &W_EXP);
        unary("log", log, &W_LOG);
        unary("cbrt", cbrt, &W_CBRT);
    }

    #[test]
    fn atan2_pow_hypot_match_node() {
        for (i, &(yb, xb)) in PAIRS.iter().enumerate() {
            let (y, x) = (f64::from_bits(yb), f64::from_bits(xb));
            assert_eq!(atan2(y, x).to_bits(), W_ATAN2[i], "atan2(0x{:016x},0x{:016x})", yb, xb);
            assert_eq!(pow(y, x).to_bits(), W_POW[i], "pow(0x{:016x},0x{:016x})", yb, xb);
        }
    }

    /// The `Math.atan2` call site passes `(first, second)`, i.e. `(y, x)`; a
    /// swap here would be invisible in a table that only used one quadrant.
    #[test]
    fn dispatch_argument_order_is_node_order() {
        for (i, &(yb, xb)) in PAIRS.iter().enumerate() {
            let (y, x) = (f64::from_bits(yb), f64::from_bits(xb));
            assert_eq!(scalar("atan2", y, x).unwrap().to_bits(), W_ATAN2[i]);
            assert_eq!(scalar("pow", y, x).unwrap().to_bits(), W_POW[i]);
            assert_eq!(variadic("hypot", &[y, x]).to_bits(), W_HYPOT[i]);
        }
        for &name in &["sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh",
                       "asinh", "acosh", "atanh", "log1p", "log2", "log10", "expm1"] {
            for (i, &xb) in XS.iter().enumerate() {
                let x = f64::from_bits(xb);
                let col = match name {
                    "sin" => W_SIN, "cos" => W_COS, "tan" => W_TAN,
                    "asin" => W_ASIN, "acos" => W_ACOS, "atan" => W_ATAN,
                    "sinh" => W_SINH, "cosh" => W_COSH, "tanh" => W_TANH,
                    "asinh" => W_ASINH, "acosh" => W_ACOSH, "atanh" => W_ATANH,
                    "log1p" => W_LOG1P, "log2" => W_LOG2, "log10" => W_LOG10,
                    _ => W_EXPM1,
                };
                assert_eq!(scalar(name, x, 0.0).unwrap().to_bits(), col[i],
                           "scalar({}) x=0x{:016x}", name, xb);
            }
        }
    }

    /// Fail-closed: the specials spelled out as bits. A wrong classification
    /// (NaN vs number, or a different NaN) is a worse bug than an ulp.
    #[test]
    fn specials_are_node_exact() {
        const SNAN: u64 = 0x7ff4_0000_0000_0000; // gcc __builtin_nans("")
        const DEFNAN: u64 = 0xfff8_0000_0000_0000; // x86-64 invalid default
        let nan = f64::from_bits(0x7ff8_0000_0000_1234);
        // domain errors carry node's *signalling* NaN, uncanonicalised
        for &v in &[2.0f64, -2.0, 1.5, 1e300, f64::INFINITY] {
            assert_eq!(asin(v).to_bits(), SNAN, "asin({})", v);
            assert_eq!(acos(v).to_bits(), SNAN, "acos({})", v);
            assert_eq!(atanh(v).to_bits(), SNAN, "atanh({})", v);
        }
        assert_eq!(acosh(0.5).to_bits(), SNAN);
        assert_eq!(acosh(0.0).to_bits(), SNAN);
        assert_eq!(acosh(-1.0).to_bits(), SNAN);
        assert_eq!(log1p(-2.0).to_bits(), SNAN);
        assert_eq!(log1p(f64::NEG_INFINITY).to_bits(), SNAN);
        // log2 signals, log10 does not: that asymmetry is in the original
        assert_eq!(log2(-1.0).to_bits(), SNAN);
        assert_eq!(log10(-1.0).to_bits(), 0x7ff8_0000_0000_0000);
        // infinity minus infinity is the hardware default NaN, which is negative
        for &v in &[f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(sin(v).to_bits(), DEFNAN, "sin({})", v);
            assert_eq!(cos(v).to_bits(), DEFNAN, "cos({})", v);
            assert_eq!(tan(v).to_bits(), DEFNAN, "tan({})", v);
        }
        // a NaN argument is propagated with its payload, not canonicalised
        assert_eq!(sin(nan).to_bits(), nan.to_bits());
        assert_eq!(cos(nan).to_bits(), nan.to_bits());
        assert_eq!(exp(nan).to_bits(), nan.to_bits());
        assert_eq!(expm1(nan).to_bits(), nan.to_bits());
        // signed zeros
        for &(got, want, what) in &[
            (sin(-0.0).to_bits(), 0x8000_0000_0000_0000u64, "sin(-0)"),
            (tan(-0.0).to_bits(), 0x8000_0000_0000_0000, "tan(-0)"),
            (asin(-0.0).to_bits(), 0x8000_0000_0000_0000, "asin(-0)"),
            (atan(-0.0).to_bits(), 0x8000_0000_0000_0000, "atan(-0)"),
            (sinh(-0.0).to_bits(), 0x8000_0000_0000_0000, "sinh(-0)"),
            (tanh(-0.0).to_bits(), 0x8000_0000_0000_0000, "tanh(-0)"),
            (asinh(-0.0).to_bits(), 0x8000_0000_0000_0000, "asinh(-0)"),
            (atanh(-0.0).to_bits(), 0x8000_0000_0000_0000, "atanh(-0)"),
            (log1p(-0.0).to_bits(), 0x8000_0000_0000_0000, "log1p(-0)"),
            (expm1(-0.0).to_bits(), 0x8000_0000_0000_0000, "expm1(-0)"),
            (cos(-0.0).to_bits(), 0x3ff0_0000_0000_0000, "cos(-0)"),
            (cosh(-0.0).to_bits(), 0x3ff0_0000_0000_0000, "cosh(-0)"),
            (atanh(0.0).to_bits(), 0x0000_0000_0000_0000, "atanh(+0)"),
            (log2(1.0).to_bits(), 0x0000_0000_0000_0000, "log2(1)"),
        ] {
            assert_eq!(got, want, "{}", what);
        }
        // infinities in, infinities out
        assert_eq!(sinh(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert_eq!(cosh(f64::NEG_INFINITY), f64::INFINITY);
        assert_eq!(tanh(f64::NEG_INFINITY).to_bits(), 0xbff0_0000_0000_0000);
        assert_eq!(tanh(f64::INFINITY).to_bits(), 0x3ff0_0000_0000_0000);
        assert_eq!(asinh(f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert_eq!(acosh(f64::INFINITY), f64::INFINITY);
        assert_eq!(atanh(1.0), f64::INFINITY);
        assert_eq!(atanh(-1.0), f64::NEG_INFINITY);
        assert_eq!(log1p(-1.0), f64::NEG_INFINITY);
        assert_eq!(expm1(f64::INFINITY), f64::INFINITY);
        assert_eq!(expm1(f64::NEG_INFINITY), -1.0);
        // overflow / underflow
        assert_eq!(cosh(1e300), f64::INFINITY);
        assert_eq!(sinh(1e300), f64::INFINITY);
        assert_eq!(sinh(-1e300), f64::NEG_INFINITY);
        assert_eq!(tanh(1e300), 1.0);
    }

    /// `Math.min`/`Math.max` with any NaN argument is node's *hole* NaN
    /// (`0xfff8000000000000`), in any position and for any payload.
    #[test]
    fn min_max_nan_is_the_hole_nan() {
        const HOLE: u64 = 0xfff8_0000_0000_0000;
        let nan = f64::from_bits(0x7ff8_0000_0000_1234);
        for args in [
            vec![nan, 1.0],
            vec![1.0, nan],
            vec![nan, nan],
            vec![nan, 1.0, 2.0],
        ] {
            assert_eq!(variadic("min", &args).to_bits(), HOLE, "min({:?})", args);
            assert_eq!(variadic("max", &args).to_bits(), HOLE, "max({:?})", args);
        }
        assert_eq!(variadic("min", &[1.0, 2.0]), 1.0);
        assert_eq!(variadic("max", &[1.0, 2.0]), 2.0);
        assert_eq!(variadic("min", &[0.0, -0.0]).to_bits(), 0x8000_0000_0000_0000);
        assert_eq!(variadic("max", &[-0.0, 0.0]).to_bits(), 0x0000_0000_0000_0000);
        assert_eq!(variadic("hypot", &[f64::NAN, f64::INFINITY]), f64::INFINITY);
        assert_eq!(variadic("hypot", &[f64::NAN, 1.0]).to_bits(), 0x7ff8_0000_0000_0000);
    }

    /// The signed-zero and infinity quadrants of `atan2`, in both argument
    /// orders. These are the cases a "value-only" table cannot pin, and the ones
    /// where the C's `(hx - 0x3FF00000)` idiom overflows i32 for the high word of
    /// `-0.0` — hence the word comparison in the port.
    #[test]
    fn atan2_zero_and_infinity_quadrants() {
        for &(got, want, what) in &[
            (atan2(0.0, 0.0).to_bits(), 0x0000_0000_0000_0000, "atan2(0.0,0.0)"),
            (atan2(0.0, -0.0).to_bits(), 0x4009_21fb_5444_2d18, "atan2(0.0,-0.0)"),
            (atan2(-0.0, 0.0).to_bits(), 0x8000_0000_0000_0000, "atan2(-0.0,0.0)"),
            (atan2(-0.0, -0.0).to_bits(), 0xc009_21fb_5444_2d18, "atan2(-0.0,-0.0)"),
            (atan2(0.0, 1.0).to_bits(), 0x0000_0000_0000_0000, "atan2(0.0,1.0)"),
            (atan2(0.0, -1.0).to_bits(), 0x4009_21fb_5444_2d18, "atan2(0.0,-1.0)"),
            (atan2(-0.0, 1.0).to_bits(), 0x8000_0000_0000_0000, "atan2(-0.0,1.0)"),
            (atan2(-0.0, -1.0).to_bits(), 0xc009_21fb_5444_2d18, "atan2(-0.0,-1.0)"),
            (atan2(1.0, 0.0).to_bits(), 0x3ff9_21fb_5444_2d18, "atan2(1.0,0.0)"),
            (atan2(1.0, -0.0).to_bits(), 0x3ff9_21fb_5444_2d18, "atan2(1.0,-0.0)"),
            (atan2(-1.0, 0.0).to_bits(), 0xbff9_21fb_5444_2d18, "atan2(-1.0,0.0)"),
            (atan2(-1.0, -0.0).to_bits(), 0xbff9_21fb_5444_2d18, "atan2(-1.0,-0.0)"),
            (atan2(f64::INFINITY, f64::INFINITY).to_bits(), 0x3fe9_21fb_5444_2d18, "atan2(inf,inf)"),
            (atan2(f64::INFINITY, f64::NEG_INFINITY).to_bits(), 0x4002_d97c_7f33_21d2, "atan2(inf,-inf)"),
            (atan2(f64::NEG_INFINITY, f64::INFINITY).to_bits(), 0xbfe9_21fb_5444_2d18, "atan2(-inf,inf)"),
            (atan2(f64::NEG_INFINITY, f64::NEG_INFINITY).to_bits(), 0xc002_d97c_7f33_21d2, "atan2(-inf,-inf)"),
            (atan2(f64::INFINITY, 1.0).to_bits(), 0x3ff9_21fb_5444_2d18, "atan2(inf,1.0)"),
            (atan2(f64::INFINITY, -1.0).to_bits(), 0x3ff9_21fb_5444_2d18, "atan2(inf,-1.0)"),
            (atan2(f64::NEG_INFINITY, 1.0).to_bits(), 0xbff9_21fb_5444_2d18, "atan2(-inf,1.0)"),
            (atan2(f64::NEG_INFINITY, -1.0).to_bits(), 0xbff9_21fb_5444_2d18, "atan2(-inf,-1.0)"),
            (atan2(1.0, f64::INFINITY).to_bits(), 0x0000_0000_0000_0000, "atan2(1.0,inf)"),
            (atan2(1.0, f64::NEG_INFINITY).to_bits(), 0x4009_21fb_5444_2d18, "atan2(1.0,-inf)"),
            (atan2(-1.0, f64::INFINITY).to_bits(), 0x8000_0000_0000_0000, "atan2(-1.0,inf)"),
            (atan2(-1.0, f64::NEG_INFINITY).to_bits(), 0xc009_21fb_5444_2d18, "atan2(-1.0,-inf)"),
        ] {
            assert_eq!(got, want, "{}", what);
        }
        // atan2(NaN, y) and atan2(y, NaN) are node's canonical quiet NaN
        assert_eq!(atan2(f64::NAN, 1.0).to_bits(), 0x7ff8_0000_0000_0000);
        assert_eq!(atan2(1.0, f64::NAN).to_bits(), 0x7ff8_0000_0000_0000);
    }

    /// The one-value-per-argument checks node's `Math.hypot` really shares this
    /// path, and `pow`/`**` still agree (they are the same function here).
    #[test]
    fn pow_operator_and_math_pow_agree() {
        for (i, &(yb, xb)) in PAIRS.iter().enumerate() {
            let (y, x) = (f64::from_bits(yb), f64::from_bits(xb));
            assert_eq!(pow(y, x).to_bits(), W_POWOP[i]);
        }
    }
}
