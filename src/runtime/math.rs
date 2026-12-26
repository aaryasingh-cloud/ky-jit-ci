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
//! Remaining host-libm users in this file (`log2`, `log10`, `expm1`, `log1p`,
//! the trigonometric and hyperbolic families, `hypot`) still differ from node by
//! an ulp on the same class of inputs; porting them is the same mechanical job
//! and is tracked separately.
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
            return x + x;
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
            "log"=>ieee754::log(x),"log2"=>x.log2(),"log10"=>x.log10(),"log1p"=>x.ln_1p(),"exp"=>ieee754::exp(x),"expm1"=>x.exp_m1(),
            "sin"=>x.sin(),"cos"=>x.cos(),"tan"=>x.tan(),"asin"=>x.asin(),"acos"=>x.acos(),"atan"=>x.atan(),"atan2"=>x.atan2(y),
            "sinh"=>x.sinh(),"cosh"=>x.cosh(),"tanh"=>x.tanh(),"asinh"=>x.asinh(),"acosh"=>x.acosh(),"atanh"=>x.atanh(),"cbrt"=>ieee754::cbrt(x),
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
            }else if nan{out=f64::NAN;}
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

