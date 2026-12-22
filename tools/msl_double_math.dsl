// ---- double transcendentals: FreeBSD msun (fdlibm) algorithms on the soft binary64 above.
// Developed at SunPro, a Sun Microsystems, Inc. business. Copyright (C) 1993 by Sun
// Microsystems, Inc. All rights reserved. Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice is preserved.
// Each operation below is a correctly rounded binary64 operation, so these compute what fdlibm
// computes with hardware doubles (errors below 1 ulp; sin/cos/tan/pow/erf a little more).
inline D vgre_m_scalbn(D x, int n) {
    const D two54 = 1.80143985094819840000e+16, twom54 = 5.55111512312578270212e-17;
    const D huge = 1.0e+300, tiny = 1.0e-300;
    int hx = vgre_dhw(x);
    uint lx = vgre_dlw(x);
    int k = (hx & 0x7ff00000) >> 20;
    if (k == 0) {
        if ((lx | uint(hx & 0x7fffffff)) == 0u) return x;
        x = x * two54;
        hx = vgre_dhw(x);
        k = ((hx & 0x7ff00000) >> 20) - 54;
    }
    if (k == 0x7ff) return x + x;
    if (n < -50000) return tiny * vgre_dcopysign(tiny, x);
    if (n > 50000) return huge * vgre_dcopysign(huge, x);
    k = k + n;
    if (k > 0x7fe) return huge * vgre_dcopysign(huge, x);
    if (k > 0) return vgre_dsethw(x, (hx & int(0x800fffffu)) | (k << 20));
    if (k <= -54) return tiny * vgre_dcopysign(tiny, x);
    k += 54;
    return vgre_dsethw(x, (hx & int(0x800fffffu)) | (k << 20)) * twom54;
}
inline D vgre_m_exp(D x) {
    const D one = 1.0, o_threshold = 7.09782712893383973096e+02, u_threshold = -7.45133219101941108420e+02;
    const D ln2HI = 6.93147180369123816490e-01, ln2LO = 1.90821492927058770002e-10;
    const D invln2 = 1.44269504088896338700e+00;
    const D P1 = 1.66666666666666019037e-01, P2 = -2.77777777770155933842e-03, P3 = 6.61375632143793436117e-05,
            P4 = -1.65339022054652515390e-06, P5 = 4.13813679705723846039e-08;
    const D huge = 1.0e+300, twom1000 = 9.33263618503218878990e-302;
    D y, hi = 0.0, lo = 0.0, c, t, twopk;
    int k = 0;
    uint hx = uint(vgre_dhw(x));
    const int xsb = int(hx >> 31);
    hx &= 0x7fffffffu;
    if (hx >= 0x40862E42u) {
        if (hx >= 0x7ff00000u) {
            if (((hx & 0xfffffu) | vgre_dlw(x)) != 0u) return x + x;
            return xsb == 0 ? x : 0.0;
        }
        if (x > o_threshold) return huge * huge;
        if (x < u_threshold) return twom1000 * twom1000;
    }
    if (hx > 0x3fd62e42u) {
        if (hx < 0x3FF0A2B2u) {
            hi = xsb == 0 ? x - ln2HI : x + ln2HI;
            lo = xsb == 0 ? ln2LO : -ln2LO;
            k = 1 - xsb - xsb;
        } else {
            k = vgre_m_toi(invln2 * x + (xsb == 0 ? 0.5 : -0.5));
            t = vgre_i2d(k);
            hi = x - t * ln2HI;
            lo = t * ln2LO;
        }
        x = hi - lo;
    } else if (hx < 0x3e300000u) {
        if (huge + x > one) return one + x;
    } else k = 0;
    t = x * x;
    if (k >= -1021) twopk = vgre_dmk(uint(0x3ff + k) << 20, 0u);
    else twopk = vgre_dmk(uint(0x3ff + (k + 1000)) << 20, 0u);
    c = x - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))));
    if (k == 0) return one - ((x * c) / (c - 2.0) - x);
    y = one - ((lo - (x * c) / (2.0 - c)) - hi);
    if (k >= -1021) {
        if (k == 1024) return y * 2.0 * 8.98846567431157953865e+307;
        return y * twopk;
    }
    return y * twopk * twom1000;
}
inline D vgre_m_expm1(D x) {
    const D one = 1.0, tiny = 1.0e-300, huge = 1.0e+300, o_threshold = 7.09782712893383973096e+02;
    const D ln2_hi = 6.93147180369123816490e-01, ln2_lo = 1.90821492927058770002e-10;
    const D invln2 = 1.44269504088896338700e+00;
    const D Q1 = -3.33333333333331316428e-02, Q2 = 1.58730158725481460165e-03, Q3 = -7.93650757867487942473e-05,
            Q4 = 4.00821782732936239552e-06, Q5 = -2.01099218183624371326e-07;
    D y, hi, lo, c = 0.0, t, e, hxs, hfx, r1, twopk;
    int k;
    uint hx = uint(vgre_dhw(x));
    const uint xsb = hx & 0x80000000u;
    hx &= 0x7fffffffu;
    if (hx >= 0x4043687Au) {
        if (hx >= 0x40862E42u) {
            if (hx >= 0x7ff00000u) {
                if (((hx & 0xfffffu) | vgre_dlw(x)) != 0u) return x + x;
                return xsb == 0u ? x : -1.0;
            }
            if (x > o_threshold) return huge * huge;
        }
        if (xsb != 0u) {
            if (x + tiny < 0.0) return tiny - one;
        }
    }
    if (hx > 0x3fd62e42u) {
        if (hx < 0x3FF0A2B2u) {
            if (xsb == 0u) { hi = x - ln2_hi; lo = ln2_lo; k = 1; }
            else { hi = x + ln2_hi; lo = -ln2_lo; k = -1; }
        } else {
            k = vgre_m_toi(invln2 * x + (xsb == 0u ? 0.5 : -0.5));
            t = vgre_i2d(k);
            hi = x - t * ln2_hi;
            lo = t * ln2_lo;
        }
        x = hi - lo;
        c = (hi - x) - lo;
    } else if (hx < 0x3c900000u) {
        t = huge + x;
        return x - (t - (huge + x));
    } else k = 0;
    hfx = 0.5 * x;
    hxs = x * hfx;
    r1 = one + hxs * (Q1 + hxs * (Q2 + hxs * (Q3 + hxs * (Q4 + hxs * Q5))));
    t = 3.0 - r1 * hfx;
    e = hxs * ((r1 - t) / (6.0 - x * t));
    if (k == 0) return x - (x * e - hxs);
    twopk = vgre_dmk(uint(0x3ff + k) << 20, 0u);
    e = (x * (e - c) - c);
    e = e - hxs;
    if (k == -1) return 0.5 * (x - e) - 0.5;
    if (k == 1) {
        if (x < -0.25) return -2.0 * (e - (x + 0.5));
        return one + 2.0 * (x - e);
    }
    if (k <= -2 || k > 56) {
        y = one - (e - x);
        if (k == 1024) y = y * 2.0 * 8.98846567431157953865e+307;
        else y = y * twopk;
        return y - one;
    }
    t = one;
    if (k < 20) {
        t = vgre_dsethw(t, 0x3ff00000 - (0x200000 >> k));
        y = t - (e - x);
        y = y * twopk;
    } else {
        t = vgre_dsethw(t, (0x3ff - k) << 20);
        y = x - (e + t);
        y = y + one;
        y = y * twopk;
    }
    return y;
}
inline D vgre_m_klog1p(D f) {
    const D Lg1 = 6.666666666666735130e-01, Lg2 = 3.999999999940941908e-01, Lg3 = 2.857142874366239149e-01,
            Lg4 = 2.222219843214978396e-01, Lg5 = 1.818357216161805012e-01, Lg6 = 1.531383769920937332e-01,
            Lg7 = 1.479819860511658591e-01;
    D hfsq, s, z, R, w, t1, t2;
    s = f / (2.0 + f);
    z = s * s;
    w = z * z;
    t1 = w * (Lg2 + w * (Lg4 + w * Lg6));
    t2 = z * (Lg1 + w * (Lg3 + w * (Lg5 + w * Lg7)));
    R = t2 + t1;
    hfsq = 0.5 * f * f;
    return s * (hfsq + R);
}
inline D vgre_m_log(D x) {
    const D ln2_hi = 6.93147180369123816490e-01, ln2_lo = 1.90821492927058770002e-10;
    const D two54 = 1.80143985094819840000e+16, zero = 0.0;
    const D Lg1 = 6.666666666666735130e-01, Lg2 = 3.999999999940941908e-01, Lg3 = 2.857142874366239149e-01,
            Lg4 = 2.222219843214978396e-01, Lg5 = 1.818357216161805012e-01, Lg6 = 1.531383769920937332e-01,
            Lg7 = 1.479819860511658591e-01;
    D hfsq, f, s, z, R, w, t1, t2, dk;
    int k, hx, i, j;
    uint lx;
    hx = vgre_dhw(x);
    lx = vgre_dlw(x);
    k = 0;
    if (hx < 0x00100000) {
        if ((uint(hx & 0x7fffffff) | lx) == 0u) return -two54 / zero;
        if (hx < 0) return (x - x) / zero;
        k -= 54;
        x = x * two54;
        hx = vgre_dhw(x);
    }
    if (hx >= 0x7ff00000) return x + x;
    k += (hx >> 20) - 1023;
    hx &= 0x000fffff;
    i = (hx + 0x95f64) & 0x100000;
    x = vgre_dsethw(x, hx | (i ^ 0x3ff00000));
    k += (i >> 20);
    f = x - 1.0;
    if ((0x000fffff & (2 + hx)) < 3) {
        if (f == zero) {
            if (k == 0) return zero;
            dk = vgre_i2d(k);
            return dk * ln2_hi + dk * ln2_lo;
        }
        R = f * f * (0.5 - 0.33333333333333333 * f);
        if (k == 0) return f - R;
        dk = vgre_i2d(k);
        return dk * ln2_hi - ((R - dk * ln2_lo) - f);
    }
    s = f / (2.0 + f);
    dk = vgre_i2d(k);
    z = s * s;
    i = hx - 0x6147a;
    w = z * z;
    j = 0x6b851 - hx;
    t1 = w * (Lg2 + w * (Lg4 + w * Lg6));
    t2 = z * (Lg1 + w * (Lg3 + w * (Lg5 + w * Lg7)));
    i |= j;
    R = t2 + t1;
    if (i > 0) {
        hfsq = 0.5 * f * f;
        if (k == 0) return f - (hfsq - s * (hfsq + R));
        return dk * ln2_hi - ((hfsq - (s * (hfsq + R) + dk * ln2_lo)) - f);
    }
    if (k == 0) return f - s * (f - R);
    return dk * ln2_hi - ((s * (f - R) - dk * ln2_lo) - f);
}
// log2 (base 0) and log10 (base 1): the shared reduction, then the base's constants
inline D vgre_m_log2_10(D x, bool ten) {
    const D two54 = 1.80143985094819840000e+16, zero = 0.0;
    const D ivln2hi = 1.44269504072144627571e+00, ivln2lo = 1.67517131648865118353e-10;
    const D ivln10hi = 4.34294481878168880939e-01, ivln10lo = 2.50829467116452752298e-11;
    const D log10_2hi = 3.01029995663611771306e-01, log10_2lo = 3.69423907715893078616e-13;
    D f, hfsq, hi, lo, r, val_hi, val_lo, w, y, y2;
    int i, k, hx;
    uint lx;
    hx = vgre_dhw(x);
    lx = vgre_dlw(x);
    k = 0;
    if (hx < 0x00100000) {
        if ((uint(hx & 0x7fffffff) | lx) == 0u) return -two54 / zero;
        if (hx < 0) return (x - x) / zero;
        k -= 54;
        x = x * two54;
        hx = vgre_dhw(x);
    }
    if (hx >= 0x7ff00000) return x + x;
    if (hx == 0x3ff00000 && lx == 0u) return zero;
    k += (hx >> 20) - 1023;
    hx &= 0x000fffff;
    i = (hx + 0x95f64) & 0x100000;
    x = vgre_dsethw(x, hx | (i ^ 0x3ff00000));
    k += (i >> 20);
    y = vgre_i2d(k);
    f = x - 1.0;
    hfsq = 0.5 * f * f;
    r = vgre_m_klog1p(f);
    hi = f - hfsq;
    hi = vgre_dsetlw(hi, 0u);
    lo = (f - hi) - hfsq + r;
    if (!ten) {
        val_hi = hi * ivln2hi;
        val_lo = (lo + hi) * ivln2lo + lo * ivln2hi;
        w = y + val_hi;
        val_lo = val_lo + ((y - w) + val_hi);
        val_hi = w;
        return val_lo + val_hi;
    }
    val_hi = hi * ivln10hi;
    y2 = y * log10_2hi;
    val_lo = y * log10_2lo + (lo + hi) * ivln10lo + lo * ivln10hi;
    w = y2 + val_hi;
    val_lo = val_lo + ((y2 - w) + val_hi);
    val_hi = w;
    return val_lo + val_hi;
}
inline D vgre_m_log1p(D x) {
    const D ln2_hi = 6.93147180369123816490e-01, ln2_lo = 1.90821492927058770002e-10;
    const D two54 = 1.80143985094819840000e+16, zero = 0.0;
    const D Lp1 = 6.666666666666735130e-01, Lp2 = 3.999999999940941908e-01, Lp3 = 2.857142874366239149e-01,
            Lp4 = 2.222219843214978396e-01, Lp5 = 1.818357216161805012e-01, Lp6 = 1.531383769920937332e-01,
            Lp7 = 1.479819860511658591e-01;
    D hfsq, f = 0.0, c = 0.0, s, z, R, u, dk;
    int k, hx, hu = 0, ax;
    hx = vgre_dhw(x);
    ax = hx & 0x7fffffff;
    k = 1;
    if (hx < 0x3FDA827A) {
        if (ax >= 0x3ff00000) {
            if (x == -1.0) return -two54 / zero;
            return (x - x) / (x - x);
        }
        if (ax < 0x3e200000) {
            if (two54 + x > zero && ax < 0x3c900000) return x;
            return x - x * x * 0.5;
        }
        if (hx > 0 || hx <= int(0xbfd2bec4u)) { k = 0; f = x; hu = 1; }
    }
    if (hx >= 0x7ff00000) return x + x;
    if (k != 0) {
        if (hx < 0x43400000) {
            u = 1.0 + x;
            hu = vgre_dhw(u);
            k = (hu >> 20) - 1023;
            c = (k > 0) ? 1.0 - (u - x) : x - (u - 1.0);
            c = c / u;
        } else {
            u = x;
            hu = vgre_dhw(u);
            k = (hu >> 20) - 1023;
            c = 0.0;
        }
        hu &= 0x000fffff;
        if (hu < 0x6a09e) {
            u = vgre_dsethw(u, hu | 0x3ff00000);
        } else {
            k += 1;
            u = vgre_dsethw(u, hu | 0x3fe00000);
            hu = (0x00100000 - hu) >> 2;
        }
        f = u - 1.0;
    }
    hfsq = 0.5 * f * f;
    dk = vgre_i2d(k);
    if (hu == 0) {
        if (f == zero) {
            if (k == 0) return zero;
            c = c + dk * ln2_lo;
            return dk * ln2_hi + c;
        }
        R = hfsq * (1.0 - 0.66666666666666666 * f);
        if (k == 0) return f - R;
        return dk * ln2_hi - ((R - (dk * ln2_lo + c)) - f);
    }
    s = f / (2.0 + f);
    z = s * s;
    R = z * (Lp1 + z * (Lp2 + z * (Lp3 + z * (Lp4 + z * (Lp5 + z * (Lp6 + z * Lp7))))));
    if (k == 0) return f - (hfsq - s * (hfsq + R));
    return dk * ln2_hi - ((hfsq - (s * (hfsq + R) + (dk * ln2_lo + c))) - f);
}
inline D vgre_m_pow(D x, D y) {
    const D zero = 0.0, hlf = 0.5, qrtr = 0.25, thrd = 3.3333333333333331e-01, one = 1.0, two = 2.0;
    const D two53 = 9007199254740992.0, huge = 1.0e300, tiny = 1.0e-300;
    const D L1 = 5.99999999999994648725e-01, L2 = 4.28571428578550184252e-01, L3 = 3.33333329818377432918e-01,
            L4 = 2.72728123808534006489e-01, L5 = 2.30660745775561754067e-01, L6 = 2.06975017800338417784e-01;
    const D P1 = 1.66666666666666019037e-01, P2 = -2.77777777770155933842e-03, P3 = 6.61375632143793436117e-05,
            P4 = -1.65339022054652515390e-06, P5 = 4.13813679705723846039e-08;
    const D lg2 = 6.93147180559945286227e-01, lg2_h = 6.93147182464599609375e-01, lg2_l = -1.90465429995776804525e-09;
    const D ovt = 8.0085662595372944372e-17;
    const D cp = 9.61796693925975554329e-01, cp_h = 9.61796700954437255859e-01, cp_l = -7.02846165095275826516e-09;
    const D ivln2 = 1.44269504088896338700e+00, ivln2_h = 1.44269502162933349609e+00, ivln2_l = 1.92596299112661746887e-08;
    D z, ax, z_h, z_l, p_h, p_l;
    D y1, t1, t2, r, s, t, u, v, w;
    int i, j, k, yisint, n;
    int hx, hy, ix, iy;
    uint lx, ly;
    hx = vgre_dhw(x); lx = vgre_dlw(x);
    hy = vgre_dhw(y); ly = vgre_dlw(y);
    ix = hx & 0x7fffffff; iy = hy & 0x7fffffff;
    if ((uint(iy) | ly) == 0u) return one;
    if (hx == 0x3ff00000 && lx == 0u) return one;
    if (ix > 0x7ff00000 || ((ix == 0x7ff00000) && (lx != 0u)) || iy > 0x7ff00000 || ((iy == 0x7ff00000) && (ly != 0u)))
        return x + y;
    yisint = 0;
    if (hx < 0) {
        if (iy >= 0x43400000) yisint = 2;
        else if (iy >= 0x3ff00000) {
            k = (iy >> 20) - 0x3ff;
            if (k > 20) {
                const uint uj = ly >> uint(52 - k);
                if ((uj << uint(52 - k)) == ly) yisint = 2 - int(uj & 1u);
            } else if (ly == 0u) {
                j = iy >> (20 - k);
                if ((j << (20 - k)) == iy) yisint = 2 - (j & 1);
            }
        }
    }
    if (ly == 0u) {
        if (iy == 0x7ff00000) {
            if ((uint(ix - 0x3ff00000) | lx) == 0u) return one;
            else if (ix >= 0x3ff00000) return (hy >= 0) ? y : zero;
            else return (hy < 0) ? -y : zero;
        }
        if (iy == 0x3ff00000) {
            if (hy < 0) return one / x;
            return x;
        }
        if (hy == 0x40000000) return x * x;
        if (hy == 0x3fe00000) {
            if (hx >= 0) return vgre_dsqrt(x);
        }
    }
    ax = vgre_dfabs(x);
    if (lx == 0u) {
        if (ix == 0x7ff00000 || ix == 0 || ix == 0x3ff00000) {
            z = ax;
            if (hy < 0) z = one / z;
            if (hx < 0) {
                if (((ix - 0x3ff00000) | yisint) == 0) {
                    z = (z - z) / (z - z);
                } else if (yisint == 1) z = -z;
            }
            return z;
        }
    }
    n = int((uint(hx) >> 31) - 1u);
    if ((n | yisint) == 0) return (x - x) / (x - x);
    s = one;
    if ((n | (yisint - 1)) == 0) s = -one;
    if (iy > 0x41e00000) {
        if (iy > 0x43f00000) {
            if (ix <= 0x3fefffff) return (hy < 0) ? huge * huge : tiny * tiny;
            if (ix >= 0x3ff00000) return (hy > 0) ? huge * huge : tiny * tiny;
        }
        if (ix < 0x3fefffff) return (hy < 0) ? s * huge * huge : s * tiny * tiny;
        if (ix > 0x3ff00000) return (hy > 0) ? s * huge * huge : s * tiny * tiny;
        t = ax - one;
        w = (t * t) * (hlf - t * (thrd - t * qrtr));
        u = ivln2_h * t;
        v = t * ivln2_l - w * ivln2;
        t1 = u + v;
        t1 = vgre_dsetlw(t1, 0u);
        t2 = v - (t1 - u);
    } else {
        D ss, s2, s_h, s_l, t_h, t_l, bpk, dphk, dplk;
        n = 0;
        if (ix < 0x00100000) { ax = ax * two53; n -= 53; ix = vgre_dhw(ax); }
        n += ((ix) >> 20) - 0x3ff;
        j = ix & 0x000fffff;
        ix = j | 0x3ff00000;
        if (j <= 0x3988E) k = 0;
        else if (j < 0xBB67A) k = 1;
        else { k = 0; n += 1; ix -= 0x00100000; }
        ax = vgre_dsethw(ax, ix);
        bpk = k == 0 ? 1.0 : 1.5;
        dphk = k == 0 ? 0.0 : 5.84962487220764160156e-01;
        dplk = k == 0 ? 0.0 : 1.35003920212974897128e-08;
        u = ax - bpk;
        v = one / (ax + bpk);
        ss = u * v;
        s_h = ss;
        s_h = vgre_dsetlw(s_h, 0u);
        t_h = zero;
        t_h = vgre_dsethw(t_h, ((ix >> 1) | 0x20000000) + 0x00080000 + (k << 18));
        t_l = ax - (t_h - bpk);
        s_l = v * ((u - s_h * t_h) - s_h * t_l);
        s2 = ss * ss;
        r = s2 * s2 * (L1 + s2 * (L2 + s2 * (L3 + s2 * (L4 + s2 * (L5 + s2 * L6)))));
        r = r + s_l * (s_h + ss);
        s2 = s_h * s_h;
        t_h = 3.0 + s2 + r;
        t_h = vgre_dsetlw(t_h, 0u);
        t_l = r - ((t_h - 3.0) - s2);
        u = s_h * t_h;
        v = s_l * t_h + t_l * ss;
        p_h = u + v;
        p_h = vgre_dsetlw(p_h, 0u);
        p_l = v - (p_h - u);
        z_h = cp_h * p_h;
        z_l = cp_l * p_h + p_l * cp + dplk;
        t = vgre_i2d(n);
        t1 = (((z_h + z_l) + dphk) + t);
        t1 = vgre_dsetlw(t1, 0u);
        t2 = z_l - (((t1 - t) - dphk) - z_h);
    }
    y1 = y;
    y1 = vgre_dsetlw(y1, 0u);
    p_l = (y - y1) * t1 + y * t2;
    p_h = y1 * t1;
    z = p_l + p_h;
    j = vgre_dhw(z);
    i = int(vgre_dlw(z));
    if (j >= 0x40900000) {
        if (((j - 0x40900000) | i) != 0) return s * huge * huge;
        if (p_l + ovt > z - p_h) return s * huge * huge;
    } else if ((j & 0x7fffffff) >= 0x4090cc00) {
        if (((j - int(0xc090cc00u)) | i) != 0) return s * tiny * tiny;
        if (p_l <= z - p_h) return s * tiny * tiny;
    }
    i = j & 0x7fffffff;
    k = (i >> 20) - 0x3ff;
    n = 0;
    if (i > 0x3fe00000) {
        n = j + (0x00100000 >> (k + 1));
        k = ((n & 0x7fffffff) >> 20) - 0x3ff;
        t = zero;
        t = vgre_dsethw(t, n & ~(0x000fffff >> k));
        n = ((n & 0x000fffff) | 0x00100000) >> (20 - k);
        if (j < 0) n = -n;
        p_h = p_h - t;
    }
    t = p_l + p_h;
    t = vgre_dsetlw(t, 0u);
    u = t * lg2_h;
    v = (p_l - (t - p_h)) * lg2 + t * lg2_l;
    z = u + v;
    w = v - (z - u);
    t = z * z;
    t1 = z - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))));
    r = (z * t1) / (t1 - two) - (w + z * w);
    z = one - (r - z);
    j = vgre_dhw(z);
    j += int(uint(n) << 20);
    if ((j >> 20) <= 0) z = vgre_m_scalbn(z, n);
    else z = vgre_dsethw(z, j);
    return s * z;
}
// ---- trigonometric functions: argument reduction (Cody-Waite below 2^20 pi/2, Payne-Hanek above)
constant int vgre_m_ipio2[66] = {
    0xA2F983, 0x6E4E44, 0x1529FC, 0x2757D1, 0xF534DD, 0xC0DB62, 0x95993C, 0x439041, 0xFE5163, 0xABDEBB, 0xC561B7,
    0x246E3A, 0x424DD2, 0xE00649, 0x2EEA09, 0xD1921C, 0xFE1DEB, 0x1CB129, 0xA73EE8, 0x8235F5, 0x2EBB44, 0x84E99C,
    0x7026B4, 0x5F7E41, 0x3991D6, 0x398353, 0x39F49C, 0x845F8B, 0xBDF928, 0x3B1FF8, 0x97FFDE, 0x05980F, 0xEF2F11,
    0x8B5A0A, 0x6D1F6D, 0x367ECF, 0x27CB09, 0xB74F46, 0x3F669E, 0x5FEA2D, 0x7527BA, 0xC7EBE5, 0xF17B3D, 0x0739F7,
    0x8A5292, 0xEA6BFB, 0x5FB11F, 0x8D5D08, 0x560330, 0x46FC7B, 0x6BABF0, 0xCFBC20, 0x9AF436, 0x1DA9E3, 0x91615E,
    0xE61B08, 0x659985, 0x5F14A0, 0x68408D, 0xFFD880, 0x4D7327, 0x310606, 0x1556CA, 0x73A8C9, 0x60E27B, 0xC08C6B};
// x[0..nx) the 24-bit chunks of the input scaled by 2^-e0; y[0] + y[1] the remainder; returns n mod 8
inline int vgre_m_kremp(thread D* x, thread D* y, int e0, int nx) {
    const D zero = 0.0, one = 1.0, two24 = 1.67772160000000000000e+07, twon24 = 5.96046447753906250000e-08;
    D PIo2[8] = {1.57079625129699707031e+00, 7.54978941586159635335e-08, 5.39030252995776476554e-15,
                 3.28200341580791294123e-22, 1.27065575308067607349e-29, 1.22933308981111328932e-36,
                 2.73370053816464559624e-44, 2.16741683877804819444e-51};
    int jz, jx, jv, jp, jk, carry, n, iq[20], i, j, k, m, q0, ih;
    D z, fw, f[20], fq[20], q[20];
    jk = 4;
    jp = jk;
    jx = nx - 1;
    jv = (e0 - 3) / 24;
    if (jv < 0) jv = 0;
    q0 = e0 - 24 * (jv + 1);
    j = jv - jx;
    m = jx + jk;
    for (i = 0; i <= m; i++, j++) f[i] = (j < 0) ? zero : vgre_i2d(vgre_m_ipio2[j]);
    for (i = 0; i <= jk; i++) {
        fw = 0.0;
        for (j = 0; j <= jx; j++) fw = fw + x[j] * f[jx + i - j];
        q[i] = fw;
    }
    jz = jk;
    for (;;) {   // recompute
        z = q[jz];
        for (i = 0, j = jz; j > 0; i++, j--) {
            fw = vgre_i2d(vgre_m_toi(twon24 * z));
            iq[i] = vgre_m_toi(z - two24 * fw);
            z = q[j - 1] + fw;
        }
        z = vgre_m_scalbn(z, q0);
        z = z - 8.0 * vgre_dfloor(z * 0.125);
        n = vgre_m_toi(z);
        z = z - vgre_i2d(n);
        ih = 0;
        if (q0 > 0) {
            i = (iq[jz - 1] >> (24 - q0));
            n += i;
            iq[jz - 1] -= i << (24 - q0);
            ih = iq[jz - 1] >> (23 - q0);
        } else if (q0 == 0) ih = iq[jz - 1] >> 23;
        else if (z >= 0.5) ih = 2;
        if (ih > 0) {
            n += 1;
            carry = 0;
            for (i = 0; i < jz; i++) {
                j = iq[i];
                if (carry == 0) {
                    if (j != 0) { carry = 1; iq[i] = 0x1000000 - j; }
                } else iq[i] = 0xffffff - j;
            }
            if (q0 == 1) iq[jz - 1] &= 0x7fffff;
            else if (q0 == 2) iq[jz - 1] &= 0x3fffff;
            if (ih == 2) {
                z = one - z;
                if (carry != 0) z = z - vgre_m_scalbn(one, q0);
            }
        }
        if (z == zero) {
            j = 0;
            for (i = jz - 1; i >= jk; i--) j |= iq[i];
            if (j == 0) {
                for (k = 1; iq[jk - k] == 0; k++) {}
                for (i = jz + 1; i <= jz + k; i++) {
                    f[jx + i] = vgre_i2d(vgre_m_ipio2[jv + i]);
                    fw = 0.0;
                    for (j = 0; j <= jx; j++) fw = fw + x[j] * f[jx + i - j];
                    q[i] = fw;
                }
                jz += k;
                continue;
            }
        }
        break;
    }
    if (z == 0.0) {
        jz -= 1;
        q0 -= 24;
        while (iq[jz] == 0) { jz--; q0 -= 24; }
    } else {
        z = vgre_m_scalbn(z, -q0);
        if (z >= two24) {
            fw = vgre_i2d(vgre_m_toi(twon24 * z));
            iq[jz] = vgre_m_toi(z - two24 * fw);
            jz += 1;
            q0 += 24;
            iq[jz] = vgre_m_toi(fw);
        } else iq[jz] = vgre_m_toi(z);
    }
    fw = vgre_m_scalbn(one, q0);
    for (i = jz; i >= 0; i--) {
        q[i] = fw * vgre_i2d(iq[i]);
        fw = fw * twon24;
    }
    for (i = jz; i >= 0; i--) {
        fw = 0.0;
        for (k = 0; k <= jp && k <= jz - i; k++) fw = fw + PIo2[k] * q[i + k];
        fq[jz - i] = fw;
    }
    fw = 0.0;
    for (i = jz; i >= 0; i--) fw = fw + fq[i];
    y[0] = (ih == 0) ? fw : -fw;
    fw = fq[0] - fw;
    for (i = 1; i <= jz; i++) fw = fw + fq[i];
    y[1] = (ih == 0) ? fw : -fw;
    return n & 7;
}
inline int vgre_m_rempio2(D x, thread D* y) {
    const D zero = 0.0, two24 = 1.67772160000000000000e+07, invpio2 = 6.36619772367581382433e-01;
    const D pio2_1 = 1.57079632673412561417e+00, pio2_1t = 6.07710050650619224932e-11;
    const D pio2_2 = 6.07710050630396597660e-11, pio2_2t = 2.02226624879595063154e-21;
    const D pio2_3 = 2.02226624871116645580e-21, pio2_3t = 8.47842766036889956997e-32;
    D z, w, t, r, fn;
    D tx[3], ty[2];
    int e0, i, j, nx, n, ix, hx;
    hx = vgre_dhw(x);
    ix = hx & 0x7fffffff;
    if (ix <= 0x3fe921fb) { y[0] = x; y[1] = 0.0; return 0; }
    if (ix < 0x413921fb) {   // |x| ~< 2^20 (pi/2): medium size
        fn = vgre_drint(x * invpio2);
        n = vgre_m_toi(fn);
        r = x - fn * pio2_1;
        w = fn * pio2_1t;
        j = ix >> 20;
        y[0] = r - w;
        i = j - ((vgre_dhw(y[0]) >> 20) & 0x7ff);
        if (i > 16) {
            t = r;
            w = fn * pio2_2;
            r = t - w;
            w = fn * pio2_2t - ((t - r) - w);
            y[0] = r - w;
            i = j - ((vgre_dhw(y[0]) >> 20) & 0x7ff);
            if (i > 49) {
                t = r;
                w = fn * pio2_3;
                r = t - w;
                w = fn * pio2_3t - ((t - r) - w);
                y[0] = r - w;
            }
        }
        y[1] = (r - y[0]) - w;
        return n;
    }
    if (ix >= 0x7ff00000) { y[0] = x - x; y[1] = y[0]; return 0; }
    e0 = (ix >> 20) - 1046;
    z = vgre_dmk(uint(ix - int(uint(e0) << 20)), vgre_dlw(x));
    for (i = 0; i < 2; i++) {
        tx[i] = vgre_i2d(vgre_m_toi(z));
        z = (z - tx[i]) * two24;
    }
    tx[2] = z;
    nx = 3;
    while (tx[nx - 1] == zero) nx--;
    n = vgre_m_kremp(tx, ty, e0, nx);
    if (hx < 0) { y[0] = -ty[0]; y[1] = -ty[1]; return -n; }
    y[0] = ty[0];
    y[1] = ty[1];
    return n;
}
inline D vgre_m_ksin(D x, D y, int iy) {
    const D hlf = 5.00000000000000000000e-01, S1 = -1.66666666666666324348e-01, S2 = 8.33333333332248946124e-03,
            S3 = -1.98412698298579493134e-04, S4 = 2.75573137070700676789e-06, S5 = -2.50507602534068634195e-08,
            S6 = 1.58969099521155010221e-10;
    D z, r, v, w;
    z = x * x;
    w = z * z;
    r = S2 + z * (S3 + z * S4) + z * w * (S5 + z * S6);
    v = z * x;
    if (iy == 0) return x + v * (S1 + z * r);
    return x - ((z * (hlf * y - v * r) - y) - v * S1);
}
inline D vgre_m_kcos(D x, D y) {
    const D one = 1.0, C1 = 4.16666666666666019037e-02, C2 = -1.38888888888741095749e-03,
            C3 = 2.48015872894767294178e-05, C4 = -2.75573143513906633035e-07, C5 = 2.08757232129817482790e-09,
            C6 = -1.13596475577881948265e-11;
    D hz, z, r, w;
    z = x * x;
    w = z * z;
    r = z * (C1 + z * (C2 + z * C3)) + w * w * (C4 + z * (C5 + z * C6));
    hz = 0.5 * z;
    w = one - hz;
    return w + (((one - w) - hz) + (z * r - x * y));
}
inline D vgre_m_ktan(D x, D y, int iy) {
    D T[13] = {3.33333333333334091986e-01, 1.33333333333201242699e-01, 5.39682539762260521377e-02,
               2.18694882948595424599e-02, 8.86323982359930005737e-03, 3.59207910759131235356e-03,
               1.45620945432529025516e-03, 5.88041240820264096874e-04, 2.46463134818469906812e-04,
               7.81794442939557092300e-05, 7.14072491382608190305e-05, -1.85586374855275456654e-05,
               2.59073051863633712884e-05};
    const D pio4 = 7.85398163397448278999e-01, pio4lo = 3.06161699786838301793e-17;
    D z, r, v, w, s;
    int ix, hx;
    hx = vgre_dhw(x);
    ix = hx & 0x7fffffff;
    if (ix >= 0x3FE59428) {
        if (hx < 0) { x = -x; y = -y; }
        z = pio4 - x;
        w = pio4lo - y;
        x = z + w;
        y = 0.0;
    }
    z = x * x;
    w = z * z;
    r = T[1] + w * (T[3] + w * (T[5] + w * (T[7] + w * (T[9] + w * T[11]))));
    v = z * (T[2] + w * (T[4] + w * (T[6] + w * (T[8] + w * (T[10] + w * T[12])))));
    s = z * x;
    r = y + z * (s * (r + v) + y);
    r = r + T[0] * s;
    w = x + r;
    if (ix >= 0x3FE59428) {
        v = vgre_i2d(iy);
        return vgre_i2d(1 - ((hx >> 30) & 2)) * (v - 2.0 * (x - (w * w / (w + v) - r)));
    }
    if (iy == 1) return w;
    D a, t;
    z = w;
    z = vgre_dsetlw(z, 0u);
    v = r - (z - x);
    a = -1.0 / w;
    t = a;
    t = vgre_dsetlw(t, 0u);
    s = 1.0 + t * z;
    return t + a * (s + t * v);
}
// which: 0 sin, 1 cos, 2 tan
inline D vgre_m_trig(D x, int which) {
    D y[2];
    const D z = 0.0;
    int n, ix;
    ix = vgre_dhw(x) & 0x7fffffff;
    if (ix <= 0x3fe921fb) {
        if (which == 0) {
            if (ix < 0x3e500000 && vgre_m_toi(x) == 0) return x;
            return vgre_m_ksin(x, z, 0);
        }
        if (which == 1) {
            if (ix < 0x3e46a09e && vgre_m_toi(x) == 0) return 1.0;
            return vgre_m_kcos(x, z);
        }
        if (ix < 0x3e400000 && vgre_m_toi(x) == 0) return x;
        return vgre_m_ktan(x, z, 1);
    }
    if (ix >= 0x7ff00000) return x - x;
    n = vgre_m_rempio2(x, y);
    if (which == 2) return vgre_m_ktan(y[0], y[1], 1 - ((n & 1) << 1));
    switch ((n + which) & 3) {
        case 0: return vgre_m_ksin(y[0], y[1], 1);
        case 1: return vgre_m_kcos(y[0], y[1]);
        case 2: return -vgre_m_ksin(y[0], y[1], 1);
        default: return -vgre_m_kcos(y[0], y[1]);
    }
}
// ---- inverse trigonometric functions
inline D vgre_m_asinr(D t) {   // (asin(sqrt t) - sqrt t) / sqrt t's rational approximation
    const D one = 1.0, pS0 = 1.66666666666666657415e-01, pS1 = -3.25565818622400915405e-01,
            pS2 = 2.01212532134862925881e-01, pS3 = -4.00555345006794114027e-02, pS4 = 7.91534994289814532176e-04,
            pS5 = 3.47933107596021167570e-05, qS1 = -2.40339491173441421878e+00, qS2 = 2.02094576023350569471e+00,
            qS3 = -6.88283971605453293030e-01, qS4 = 7.70381505559019352791e-02;
    const D p = t * (pS0 + t * (pS1 + t * (pS2 + t * (pS3 + t * (pS4 + t * pS5)))));
    const D q = one + t * (qS1 + t * (qS2 + t * (qS3 + t * qS4)));
    return p / q;
}
inline D vgre_m_asin(D x) {
    const D one = 1.0, huge = 1.000e+300, pio2_hi = 1.57079632679489655800e+00, pio2_lo = 6.12323399573676603587e-17,
            pio4_hi = 7.85398163397448278999e-01;
    D t, w, p, q, c, r, s;
    int hx, ix;
    hx = vgre_dhw(x);
    ix = hx & 0x7fffffff;
    if (ix >= 0x3ff00000) {
        if ((uint(ix - 0x3ff00000) | vgre_dlw(x)) == 0u) return x * pio2_hi + x * pio2_lo;
        return (x - x) / (x - x);
    } else if (ix < 0x3fe00000) {
        if (ix < 0x3e500000) {
            if (huge + x > one) return x;
        }
        t = x * x;
        w = vgre_m_asinr(t);
        return x + x * w;
    }
    w = one - vgre_dfabs(x);
    t = w * 0.5;
    r = vgre_m_asinr(t);
    s = vgre_dsqrt(t);
    if (ix >= 0x3FEF3333) {
        t = pio2_hi - (2.0 * (s + s * r) - pio2_lo);
    } else {
        w = s;
        w = vgre_dsetlw(w, 0u);
        c = (t - w * w) / (s + w);
        p = 2.0 * s * r - (pio2_lo - 2.0 * c);
        q = pio4_hi - 2.0 * w;
        t = pio4_hi - (p - q);
    }
    return hx > 0 ? t : -t;
}
inline D vgre_m_acos(D x) {
    const D one = 1.0, pi = 3.14159265358979311600e+00, pio2_hi = 1.57079632679489655800e+00,
            pio2_lo = 6.12323399573676603587e-17;
    D z, r, w, s, c, df;
    int hx, ix;
    hx = vgre_dhw(x);
    ix = hx & 0x7fffffff;
    if (ix >= 0x3ff00000) {
        if ((uint(ix - 0x3ff00000) | vgre_dlw(x)) == 0u) {
            if (hx > 0) return 0.0;
            return pi + 2.0 * pio2_lo;
        }
        return (x - x) / (x - x);
    }
    if (ix < 0x3fe00000) {
        if (ix <= 0x3c600000) return pio2_hi + pio2_lo;
        z = x * x;
        r = vgre_m_asinr(z);
        return pio2_hi - (x - (pio2_lo - x * r));
    } else if (hx < 0) {
        z = (one + x) * 0.5;
        s = vgre_dsqrt(z);
        r = vgre_m_asinr(z);
        w = r * s - pio2_lo;
        return pi - 2.0 * (s + w);
    }
    z = (one - x) * 0.5;
    s = vgre_dsqrt(z);
    df = s;
    df = vgre_dsetlw(df, 0u);
    c = (z - df * df) / (s + df);
    r = vgre_m_asinr(z);
    w = r * s + c;
    return 2.0 * (df + w);
}
inline D vgre_m_atan(D x) {
    D atanhi[4] = {4.63647609000806093515e-01, 7.85398163397448278999e-01, 9.82793723247329054082e-01,
                   1.57079632679489655800e+00};
    D atanlo[4] = {2.26987774529616870924e-17, 3.06161699786838301793e-17, 1.39033110312309984516e-17,
                   6.12323399573676603587e-17};
    D aT[11] = {3.33333333333329318027e-01, -1.99999999998764832476e-01, 1.42857142725034663711e-01,
                -1.11111104054623557880e-01, 9.09088713343650656196e-02, -7.69187620504482999495e-02,
                6.66107313738753120669e-02, -5.83357013379057348645e-02, 4.97687799461593236017e-02,
                -3.65315727442169155270e-02, 1.62858201153657823623e-02};
    const D one = 1.0, huge = 1.0e300;
    D w, s1, s2, z;
    int ix, hx, id;
    hx = vgre_dhw(x);
    ix = hx & 0x7fffffff;
    if (ix >= 0x44100000) {
        if (ix > 0x7ff00000 || (ix == 0x7ff00000 && (vgre_dlw(x) != 0u))) return x + x;
        if (hx > 0) return atanhi[3] + atanlo[3];
        return -atanhi[3] - atanlo[3];
    }
    if (ix < 0x3fdc0000) {
        if (ix < 0x3e400000) {
            if (huge + x > one) return x;
        }
        id = -1;
    } else {
        x = vgre_dfabs(x);
        if (ix < 0x3ff30000) {
            if (ix < 0x3fe60000) { id = 0; x = (2.0 * x - one) / (2.0 + x); }
            else { id = 1; x = (x - one) / (x + one); }
        } else {
            if (ix < 0x40038000) { id = 2; x = (x - 1.5) / (one + 1.5 * x); }
            else { id = 3; x = -1.0 / x; }
        }
    }
    z = x * x;
    w = z * z;
    s1 = z * (aT[0] + w * (aT[2] + w * (aT[4] + w * (aT[6] + w * (aT[8] + w * aT[10])))));
    s2 = w * (aT[1] + w * (aT[3] + w * (aT[5] + w * (aT[7] + w * aT[9]))));
    if (id < 0) return x - x * (s1 + s2);
    z = atanhi[id] - ((x * (s1 + s2) - atanlo[id]) - x);
    return (hx < 0) ? -z : z;
}
inline D vgre_m_atan2(D y, D x) {
    const D tiny = 1.0e-300, zero = 0.0, pi_o_4 = 7.8539816339744827900E-01, pi_o_2 = 1.5707963267948965580E+00,
            pi = 3.1415926535897931160E+00, pi_lo = 1.2246467991473531772E-16;
    D z;
    int k, m, hx, hy, ix, iy;
    uint lx, ly;
    hx = vgre_dhw(x); lx = vgre_dlw(x);
    ix = hx & 0x7fffffff;
    hy = vgre_dhw(y); ly = vgre_dlw(y);
    iy = hy & 0x7fffffff;
    if ((uint(ix) | ((lx | (0u - lx)) >> 31)) > 0x7ff00000u || (uint(iy) | ((ly | (0u - ly)) >> 31)) > 0x7ff00000u)
        return x + y;
    if (hx == 0x3ff00000 && lx == 0u) return vgre_m_atan(y);
    m = ((hy >> 31) & 1) | ((hx >> 30) & 2);
    if ((uint(iy) | ly) == 0u) {
        switch (m) {
            case 0:
            case 1: return y;
            case 2: return pi + tiny;
            default: return -pi - tiny;
        }
    }
    if ((uint(ix) | lx) == 0u) return (hy < 0) ? -pi_o_2 - tiny : pi_o_2 + tiny;
    if (ix == 0x7ff00000) {
        if (iy == 0x7ff00000) {
            switch (m) {
                case 0: return pi_o_4 + tiny;
                case 1: return -pi_o_4 - tiny;
                case 2: return 3.0 * pi_o_4 + tiny;
                default: return -3.0 * pi_o_4 - tiny;
            }
        }
        switch (m) {
            case 0: return zero;
            case 1: return -zero;
            case 2: return pi + tiny;
            default: return -pi - tiny;
        }
    }
    if (iy == 0x7ff00000) return (hy < 0) ? -pi_o_2 - tiny : pi_o_2 + tiny;
    k = (iy - ix) >> 20;
    if (k > 60) {
        z = pi_o_2 + 0.5 * pi_lo;
        m &= 1;
    } else if (hx < 0 && k < -60) z = 0.0;
    else z = vgre_m_atan(vgre_dfabs(y / x));
    switch (m) {
        case 0: return z;
        case 1: return -z;
        case 2: return pi - (z - pi_lo);
        default: return (z - pi_lo) - pi;
    }
}
// ---- hyperbolic functions
inline D vgre_m_sinh(D x) {
    const D one = 1.0, shuge = 1.0e307;
    D t, h, w;
    int ix, jx;
    jx = vgre_dhw(x);
    ix = jx & 0x7fffffff;
    if (ix >= 0x7ff00000) return x + x;
    h = jx < 0 ? -0.5 : 0.5;
    if (ix < 0x40360000) {
        if (ix < 0x3e300000)
            if (shuge + x > one) return x;
        t = vgre_m_expm1(vgre_dfabs(x));
        if (ix < 0x3ff00000) return h * (2.0 * t - t * t / (t + one));
        return h * (t + t / (t + one));
    }
    if (ix < 0x40862E42) return h * vgre_m_exp(vgre_dfabs(x));
    if (ix <= 0x408633CE) {   // exp(|x|/2)^2 / 2 does not overflow early
        w = vgre_m_exp(0.5 * vgre_dfabs(x));
        t = h * w;
        return t * w;
    }
    return x * shuge;
}
inline D vgre_m_cosh(D x) {
    const D one = 1.0, hlf = 0.5, huge = 1.0e300;
    D t, w;
    int ix;
    ix = vgre_dhw(x) & 0x7fffffff;
    if (ix >= 0x7ff00000) return x * x;
    if (ix < 0x3fd62e43) {
        t = vgre_m_expm1(vgre_dfabs(x));
        w = one + t;
        if (ix < 0x3c800000) return w;
        return one + (t * t) / (w + w);
    }
    if (ix < 0x40360000) {
        t = vgre_m_exp(vgre_dfabs(x));
        return hlf * t + hlf / t;
    }
    if (ix < 0x40862E42) return hlf * vgre_m_exp(vgre_dfabs(x));
    if (ix <= 0x408633CE) {
        w = vgre_m_exp(hlf * vgre_dfabs(x));
        t = hlf * w;
        return t * w;
    }
    return huge * huge;
}
inline D vgre_m_tanh(D x) {
    const D tiny = 1.0e-300, one = 1.0, two = 2.0, huge = 1.0e300;
    D t, z;
    int jx, ix;
    jx = vgre_dhw(x);
    ix = jx & 0x7fffffff;
    if (ix >= 0x7ff00000) {
        if (jx >= 0) return one / x + one;
        return one / x - one;
    }
    if (ix < 0x40360000) {
        if (ix < 0x3e300000) {
            if (huge + x > one) return x;
        }
        if (ix >= 0x3ff00000) {
            t = vgre_m_expm1(two * vgre_dfabs(x));
            z = one - two / (t + two);
        } else {
            t = vgre_m_expm1(-two * vgre_dfabs(x));
            z = -t / (t + two);
        }
    } else {
        z = one - tiny;
    }
    return (jx >= 0) ? z : -z;
}
inline D vgre_m_asinh(D x) {
    const D one = 1.0, ln2 = 6.93147180559945286227e-01, huge = 1.0e+300;
    D t, w;
    int hx, ix;
    hx = vgre_dhw(x);
    ix = hx & 0x7fffffff;
    if (ix >= 0x7ff00000) return x + x;
    if (ix < 0x3e300000) {
        if (huge + x > one) return x;
    }
    if (ix > 0x41b00000) {
        w = vgre_m_log(vgre_dfabs(x)) + ln2;
    } else if (ix > 0x40000000) {
        t = vgre_dfabs(x);
        w = vgre_m_log(2.0 * t + one / (vgre_dsqrt(x * x + one) + t));
    } else {
        t = x * x;
        w = vgre_m_log1p(vgre_dfabs(x) + t / (one + vgre_dsqrt(one + t)));
    }
    return hx > 0 ? w : -w;
}
inline D vgre_m_acosh(D x) {
    const D one = 1.0, ln2 = 6.93147180559945286227e-01;
    D t;
    int hx = vgre_dhw(x);
    uint lx = vgre_dlw(x);
    if (hx < 0x3ff00000) return (x - x) / (x - x);
    if (hx >= 0x41b00000) {
        if (hx >= 0x7ff00000) return x + x;
        return vgre_m_log(x) + ln2;
    }
    if ((uint(hx - 0x3ff00000) | lx) == 0u) return 0.0;
    if (hx > 0x40000000) {
        t = x * x;
        return vgre_m_log(2.0 * x - one / (x + vgre_dsqrt(t - one)));
    }
    t = x - one;
    return vgre_m_log1p(t + vgre_dsqrt(2.0 * t + t * t));
}
inline D vgre_m_atanh(D x) {
    const D one = 1.0, huge = 1e300, zero = 0.0;
    D t;
    int hx = vgre_dhw(x), ix;
    uint lx = vgre_dlw(x);
    ix = hx & 0x7fffffff;
    if ((uint(ix) | ((lx | (0u - lx)) >> 31)) > 0x3ff00000u) return (x - x) / (x - x);
    if (ix == 0x3ff00000) return x / zero;
    if (ix < 0x3e300000 && (huge + x) > zero) return x;
    x = vgre_dsethw(x, ix);
    if (ix < 0x3fe00000) {
        t = x + x;
        t = 0.5 * vgre_m_log1p(t + t * x / (one - x));
    } else
        t = 0.5 * vgre_m_log1p((x + x) / (one - x));
    return hx >= 0 ? t : -t;
}
// ---- cube root, hypotenuse, remainders, error function
inline D vgre_m_cbrt(D x) {
    const uint B1 = 715094163u, B2 = 696219795u;
    const D P0 = 1.87595182427177009643, P1 = -1.88497979543377169875, P2 = 1.621429720105354466140,
            P3 = -0.758397934778766047437, P4 = 0.145996192886612446982;
    D r, s, t = 0.0, w;
    uint hx = uint(vgre_dhw(x)), low = vgre_dlw(x);
    const uint sgn = hx & 0x80000000u;
    hx ^= sgn;
    if (hx >= 0x7ff00000u) return x + x;
    if (hx < 0x00100000u) {
        if ((hx | low) == 0u) return x;
        t = vgre_dsethw(t, 0x43500000);
        t = t * x;
        const uint high = uint(vgre_dhw(t));
        t = vgre_dmk(sgn | ((high & 0x7fffffffu) / 3u + B2), 0u);
    } else
        t = vgre_dmk(sgn | (hx / 3u + B1), 0u);
    r = (t * t) * (t / x);
    t = t * ((P0 + r * (P1 + r * P2)) + ((r * r) * r) * (P3 + r * P4));
    {   // round t away from zero to 23 bits: bits + 0x80000000, the low 30 bits cleared
        const uint lo = vgre_dlw(t), nlo = lo + 0x80000000u;
        const uint hi = uint(vgre_dhw(t)) + (nlo < lo ? 1u : 0u);
        t = vgre_dmk(hi, nlo & 0xc0000000u);
    }
    s = t * t;
    r = x / s;
    w = t + t;
    r = (r - t) / (w + r);
    t = t + t * r;
    return t;
}
inline D vgre_m_hypot(D x, D y) {
    D a, b, t1, t2, y1, y2, w;
    int j, k, ha, hb;
    ha = vgre_dhw(x) & 0x7fffffff;
    hb = vgre_dhw(y) & 0x7fffffff;
    if (hb > ha) { a = y; b = x; j = ha; ha = hb; hb = j; }
    else { a = x; b = y; }
    a = vgre_dfabs(a);
    b = vgre_dfabs(b);
    if ((ha - hb) > 0x3c00000) return a + b;
    k = 0;
    if (ha > 0x5f300000) {
        if (ha >= 0x7ff00000) {   // inf or NaN: inf wins over NaN
            w = a + b;
            if (((ha & 0xfffff) | int(vgre_dlw(a))) == 0) w = a;
            if (((hb ^ 0x7ff00000) | int(vgre_dlw(b))) == 0) w = b;
            return w;
        }
        ha -= 0x25800000; hb -= 0x25800000; k += 600;
        a = vgre_dsethw(a, ha);
        b = vgre_dsethw(b, hb);
    }
    if (hb < 0x20b00000) {
        if (hb <= 0x000fffff) {
            if ((uint(hb) | vgre_dlw(b)) == 0u) return a;
            t1 = 0.0;
            t1 = vgre_dsethw(t1, 0x7fd00000);
            b = b * t1;
            a = a * t1;
            k -= 1022;
        } else {
            ha += 0x25800000;
            hb += 0x25800000;
            k -= 600;
            a = vgre_dsethw(a, ha);
            b = vgre_dsethw(b, hb);
        }
    }
    w = a - b;
    if (w > b) {
        t1 = 0.0;
        t1 = vgre_dsethw(t1, ha);
        t2 = a - t1;
        w = vgre_dsqrt(t1 * t1 - (b * (-b) - t2 * (a + t1)));
    } else {
        a = a + a;
        y1 = 0.0;
        y1 = vgre_dsethw(y1, hb);
        y2 = b - y1;
        t1 = 0.0;
        t1 = vgre_dsethw(t1, ha + 0x00100000);
        t2 = a - t1;
        w = vgre_dsqrt(t1 * y1 - (w * (-w) - (t1 * y2 + t2 * b)));
    }
    if (k != 0) {
        t1 = 0.0;
        t1 = vgre_dsethw(t1, (1023 + k) << 20);
        return t1 * w;
    }
    return w;
}
inline int vgre_m_ilogbsub(int hx, uint lx) {   // the exponent of a subnormal's words
    int ix;
    if (hx == 0) {
        ix = -1043;
        for (uint i = lx; i != 0u && (i & 0x80000000u) == 0u; i <<= 1) ix -= 1;
    } else {
        ix = -1022;
        for (uint i = uint(hx) << 11; i != 0u && (i & 0x80000000u) == 0u; i <<= 1) ix -= 1;
    }
    return ix;
}
inline D vgre_m_fmod(D x, D y) {
    const D one = 1.0;
    int hx, hy, hz, ix, iy, n, sx;
    uint lx, ly, lz;
    hx = vgre_dhw(x); lx = vgre_dlw(x);
    hy = vgre_dhw(y); ly = vgre_dlw(y);
    sx = int(uint(hx) & 0x80000000u);
    hx ^= sx;
    hy &= 0x7fffffff;
    const D sz = vgre_dmk(uint(sx), 0u);   // a zero with x's sgn
    if ((uint(hy) | ly) == 0u || (hx >= 0x7ff00000) || ((uint(hy) | ((ly | (0u - ly)) >> 31)) > 0x7ff00000u))
        return (x * y) / (x * y);
    if (hx <= hy) {
        if ((hx < hy) || (lx < ly)) return x;
        if (lx == ly) return sz;
    }
    if (hx < 0x00100000) ix = vgre_m_ilogbsub(hx, lx);
    else ix = (hx >> 20) - 1023;
    if (hy < 0x00100000) iy = vgre_m_ilogbsub(hy, ly);
    else iy = (hy >> 20) - 1023;
    if (ix >= -1022) hx = 0x00100000 | (0x000fffff & hx);
    else {
        n = -1022 - ix;
        if (n <= 31) {
            hx = (hx << n) | int(lx >> uint(32 - n));
            lx <<= uint(n);
        } else {
            hx = int(lx << uint(n - 32));
            lx = 0u;
        }
    }
    if (iy >= -1022) hy = 0x00100000 | (0x000fffff & hy);
    else {
        n = -1022 - iy;
        if (n <= 31) {
            hy = (hy << n) | int(ly >> uint(32 - n));
            ly <<= uint(n);
        } else {
            hy = int(ly << uint(n - 32));
            ly = 0u;
        }
    }
    n = ix - iy;
    while (n-- > 0) {
        hz = hx - hy;
        lz = lx - ly;
        if (lx < ly) hz -= 1;
        if (hz < 0) { hx = hx + hx + int(lx >> 31); lx = lx + lx; }
        else {
            if ((uint(hz) | lz) == 0u) return sz;
            hx = hz + hz + int(lz >> 31);
            lx = lz + lz;
        }
    }
    hz = hx - hy;
    lz = lx - ly;
    if (lx < ly) hz -= 1;
    if (hz >= 0) { hx = hz; lx = lz; }
    if ((uint(hx) | lx) == 0u) return sz;
    while (hx < 0x00100000) {
        hx = hx + hx + int(lx >> 31);
        lx = lx + lx;
        iy -= 1;
    }
    if (iy >= -1022) {
        hx = ((hx - 0x00100000) | ((iy + 1023) << 20));
        x = vgre_dmk(uint(hx | sx), lx);
    } else {
        n = -1022 - iy;
        if (n <= 20) {
            lx = (lx >> uint(n)) | (uint(hx) << uint(32 - n));
            hx >>= n;
        } else if (n <= 31) {
            lx = (uint(hx) << uint(32 - n)) | (lx >> uint(n));
            hx = sx;
        } else {
            lx = uint(hx) >> uint(n - 32);
            hx = sx;
        }
        x = vgre_dmk(uint(hx | sx), lx);
        x = x * one;
    }
    return x;
}
inline D vgre_m_remainder(D x, D p) {
    const D zero = 0.0;
    int hx, hp;
    uint sx, lx, lp;
    D p_half;
    hx = vgre_dhw(x); lx = vgre_dlw(x);
    hp = vgre_dhw(p); lp = vgre_dlw(p);
    sx = uint(hx) & 0x80000000u;
    hp &= 0x7fffffff;
    hx &= 0x7fffffff;
    if (((uint(hp) | lp) == 0u) || (hx >= 0x7ff00000) || ((hp >= 0x7ff00000) && ((uint(hp - 0x7ff00000) | lp) != 0u)))
        return (x * p) / (x * p);
    if (hp <= 0x7fdfffff) x = vgre_m_fmod(x, p + p);
    if ((uint(hx - hp) | (lx - lp)) == 0u) return zero * x;
    x = vgre_dfabs(x);
    p = vgre_dfabs(p);
    if (hp < 0x00200000) {
        if (x + x > p) {
            x = x - p;
            if (x + x >= p) x = x - p;
        }
    } else {
        p_half = 0.5 * p;
        if (x > p_half) {
            x = x - p;
            if (x >= p_half) x = x - p;
        }
    }
    hx = vgre_dhw(x);
    lx = vgre_dlw(x);
    if ((uint(hx & 0x7fffffff) | lx) == 0u) hx = 0;
    return vgre_dsethw(x, int(uint(hx) ^ sx));
}
// erf (complement false) and erfc (true)
inline D vgre_m_erf(D x, bool complement) {
    const D tiny = 1e-300, hlf = 0.5, one = 1.0, two = 2.0;
    const D erx = 8.45062911510467529297e-01, efx = 1.28379167095512586316e-01, efx8 = 1.02703333676410069053e+00;
    const D pp0 = 1.28379167095512558561e-01, pp1 = -3.25042107247001499370e-01, pp2 = -2.84817495755985104766e-02,
            pp3 = -5.77027029648944159157e-03, pp4 = -2.37630166566501626084e-05;
    const D qq1 = 3.97917223959155352819e-01, qq2 = 6.50222499887672944485e-02, qq3 = 5.08130628187576562776e-03,
            qq4 = 1.32494738004321644526e-04, qq5 = -3.96022827877536812320e-06;
    const D pa0 = -2.36211856075265944077e-03, pa1 = 4.14856118683748331666e-01, pa2 = -3.72207876035701323847e-01,
            pa3 = 3.18346619901161753674e-01, pa4 = -1.10894694282396677476e-01, pa5 = 3.54783043256182359371e-02,
            pa6 = -2.16637559486879084300e-03;
    const D qa1 = 1.06420880400844228286e-01, qa2 = 5.40397917702171048937e-01, qa3 = 7.18286544141962662868e-02,
            qa4 = 1.26171219808761642112e-01, qa5 = 1.36370839120290507362e-02, qa6 = 1.19844998467991074170e-02;
    const D ra0 = -9.86494403484714822705e-03, ra1 = -6.93858572707181764372e-01, ra2 = -1.05586262253232909814e+01,
            ra3 = -6.23753324503260060396e+01, ra4 = -1.62396669462573470355e+02, ra5 = -1.84605092906711035994e+02,
            ra6 = -8.12874355063065934246e+01, ra7 = -9.81432934416914548592e+00;
    const D sa1 = 1.96512716674392571292e+01, sa2 = 1.37657754143519042600e+02, sa3 = 4.34565877475229228821e+02,
            sa4 = 6.45387271733267880336e+02, sa5 = 4.29008140027567833386e+02, sa6 = 1.08635005541779435134e+02,
            sa7 = 6.57024977031928170135e+00, sa8 = -6.04244152148580987438e-02;
    const D rb0 = -9.86494292470009928597e-03, rb1 = -7.99283237680523006574e-01, rb2 = -1.77579549177547519889e+01,
            rb3 = -1.60636384855821916062e+02, rb4 = -6.37566443368389627722e+02, rb5 = -1.02509513161107724954e+03,
            rb6 = -4.83519191608651397019e+02;
    const D sb1 = 3.03380607434824582924e+01, sb2 = 3.25792512996573918826e+02, sb3 = 1.53672958608443695994e+03,
            sb4 = 3.19985821950859553908e+03, sb5 = 2.55305040643316442583e+03, sb6 = 4.74528541206955367215e+02,
            sb7 = -2.24409524465858183362e+01;
    int hx, ix;
    D R, S, P, Q, s, y, z, r;
    hx = vgre_dhw(x);
    ix = hx & 0x7fffffff;
    if (ix >= 0x7ff00000) {
        const int i = int((uint(hx) >> 31) << 1);
        return complement ? vgre_i2d(i) + one / x : vgre_i2d(1 - i) + one / x;
    }
    if (ix < 0x3feb0000) {
        if (!complement && ix < 0x3e300000) {
            if (ix < 0x00800000) return (8.0 * x + efx8 * x) / 8.0;
            return x + efx * x;
        }
        if (complement && ix < 0x3c700000) return one - x;
        z = x * x;
        r = pp0 + z * (pp1 + z * (pp2 + z * (pp3 + z * pp4)));
        s = one + z * (qq1 + z * (qq2 + z * (qq3 + z * (qq4 + z * qq5))));
        y = r / s;
        if (!complement) return x + x * y;
        if (hx < 0x3fd00000) return one - (x + x * y);
        r = x * y;
        r = r + (x - hlf);
        return hlf - r;
    }
    if (ix < 0x3ff40000) {
        s = vgre_dfabs(x) - one;
        P = pa0 + s * (pa1 + s * (pa2 + s * (pa3 + s * (pa4 + s * (pa5 + s * pa6)))));
        Q = one + s * (qa1 + s * (qa2 + s * (qa3 + s * (qa4 + s * (qa5 + s * qa6)))));
        if (!complement) return hx >= 0 ? erx + P / Q : -erx - P / Q;
        if (hx >= 0) { z = one - erx; return z - P / Q; }
        z = erx + P / Q;
        return one + z;
    }
    if (!complement && ix >= 0x40180000) return hx >= 0 ? one - tiny : tiny - one;
    if (complement && ix >= 0x403c0000) return hx > 0 ? tiny * tiny : two - tiny;
    x = vgre_dfabs(x);
    s = one / (x * x);
    if (ix < (complement ? 0x4006DB6D : 0x4006DB6E)) {
        R = ra0 + s * (ra1 + s * (ra2 + s * (ra3 + s * (ra4 + s * (ra5 + s * (ra6 + s * ra7))))));
        S = one + s * (sa1 + s * (sa2 + s * (sa3 + s * (sa4 + s * (sa5 + s * (sa6 + s * (sa7 + s * sa8)))))));
    } else {
        if (complement && hx < 0 && ix >= 0x40180000) return two - tiny;
        R = rb0 + s * (rb1 + s * (rb2 + s * (rb3 + s * (rb4 + s * (rb5 + s * rb6)))));
        S = one + s * (sb1 + s * (sb2 + s * (sb3 + s * (sb4 + s * (sb5 + s * (sb6 + s * sb7))))));
    }
    z = x;
    z = vgre_dsetlw(z, 0u);
    r = vgre_m_exp(-z * z - 0.5625) * vgre_m_exp((z - x) * (z + x) + R / S);
    if (!complement) return hx >= 0 ? one - r / x : r / x - one;
    return hx > 0 ? r / x : two - r / x;
}
// ---- sinpi, cospi (FreeBSD msun, Steven G. Kargl), lgamma
inline D vgre_m_ksinpi(D x) {   // sin(pi x), |x| <= 1/4
    const D pi_hi = 3.1415926814079285e+00, pi_lo = -2.7818135228334233e-08;
    D hi = vgre_m_tof(x), lo = x - hi;
    lo = lo * (pi_lo + pi_hi) + hi * pi_lo;
    hi = hi * pi_hi;
    const D s = hi + lo;   // hi + lo renormalized
    lo = lo - (s - hi);
    return vgre_m_ksin(s, lo, 1);
}
inline D vgre_m_kcospi(D x) {   // cos(pi x), |x| <= 1/4
    const D pi_hi = 3.1415926814079285e+00, pi_lo = -2.7818135228334233e-08;
    D hi = vgre_m_tof(x), lo = x - hi;
    lo = lo * (pi_lo + pi_hi) + hi * pi_lo;
    hi = hi * pi_hi;
    const D s = hi + lo;
    lo = lo - (s - hi);
    return vgre_m_kcos(s, lo);
}
// is the integer f (|f| < 2^53, f integral) odd?
inline bool vgre_m_odd(D f) {
    const int hx = vgre_dhw(f) & 0x7fffffff;
    const int e = (hx >> 20) - 0x3ff;
    if (e < 0) return false;
    const int b = 52 - e;   // the bit of the units
    if (b >= 32) return (((hx & 0xfffff) | 0x100000) >> (b - 32) & 1) != 0;
    return ((vgre_dlw(f) >> uint(b)) & 1u) != 0u;
}
// which: 0 sinpi, 1 cospi
inline D vgre_m_trigpi(D x, int which) {
    const D pi_hi = 3.1415926814079285e+00, pi_lo = -2.7818135228334233e-08, zero = 0.0;
    D ax, s, f;
    const uint hx = uint(vgre_dhw(x));
    const uint ix = hx & 0x7fffffffu;
    ax = vgre_dfabs(x);
    if (ix >= 0x7ff00000u) return x - x;
    if (ix >= 0x43300000u) {   // an integer, even above 2^53
        if (which == 0) return vgre_dcopysign(zero, x);
        return ix < 0x43400000u && (vgre_dlw(x) & 1u) != 0u ? -1.0 : 1.0;
    }
    if (which == 0 && ix < 0x3e200000u) {
        if (x == zero) return x;
        D hi = vgre_dsetlw(x, 0u);
        hi = hi * 9007199254740992.0;
        const D lo = x * 9007199254740992.0 - hi;
        s = (pi_lo + pi_hi) * lo + pi_lo * hi + pi_hi * hi;
        return s * 1.1102230246251565e-16;
    }
    if (which == 1 && ix < 0x3e200000u) return 1.0;
    f = vgre_dfloor(ax);
    ax = ax - f;
    bool neg;
    if (which == 0) {
        if (ax == zero) s = 0.0;
        else if (ax < 0.25) s = vgre_m_ksinpi(ax);
        else if (ax < 0.5) s = vgre_m_kcospi(0.5 - ax);
        else if (ax < 0.75) s = vgre_m_kcospi(ax - 0.5);
        else s = vgre_m_ksinpi(1.0 - ax);
        if (ax == zero) return (hx & 0x80000000u) != 0u ? -s : s;
        neg = vgre_m_odd(f) != ((hx & 0x80000000u) != 0u);
    } else {
        if (ax < 0.25) s = ax == zero ? 1.0 : vgre_m_kcospi(ax);
        else if (ax < 0.5) s = vgre_m_ksinpi(0.5 - ax);
        else if (ax == 0.5) return 0.0;
        else if (ax < 0.75) s = -vgre_m_ksinpi(ax - 0.5);
        else s = -vgre_m_kcospi(1.0 - ax);
        neg = vgre_m_odd(f);
    }
    return neg ? -s : s;
}
inline D vgre_m_lgsinpi(D x) {   // -sin(pi x) for x < 0 (lgamma's reflection)
    const D zero = 0.0, one = 1.0, pi = 3.14159265358979311600e+00;
    D y, z, vz;
    int n;
    y = -x;
    vz = y + 4503599627370496.0;
    z = vz - 4503599627370496.0;
    if (z == y) return zero;
    vz = y + 1125899906842624.0;
    n = int(vgre_dlw(vz));
    z = vz - 1125899906842624.0;
    if (z > y) {
        z = z - 0.25;
        n--;
    }
    n &= 7;
    y = y - z + vgre_i2d(n) * 0.25;
    switch (n) {
        case 0: y = vgre_m_ksin(pi * y, zero, 0); break;
        case 1:
        case 2: y = vgre_m_kcos(pi * (0.5 - y), zero); break;
        case 3:
        case 4: y = vgre_m_ksin(pi * (one - y), zero, 0); break;
        case 5:
        case 6: y = -vgre_m_kcos(pi * (y - 1.5), zero); break;
        default: y = vgre_m_ksin(pi * (y - 2.0), zero, 0); break;
    }
    return -y;
}
inline D vgre_m_lgamma(D x) {
    const D zero = 0.0, hlf = 0.5, one = 1.0, pi = 3.14159265358979311600e+00;
    const D a0 = 7.72156649015328655494e-02, a1 = 3.22467033424113591611e-01, a2 = 6.73523010531292681824e-02,
            a3 = 2.05808084325167332806e-02, a4 = 7.38555086081402883957e-03, a5 = 2.89051383673415629091e-03,
            a6 = 1.19270763183362067845e-03, a7 = 5.10069792153511336608e-04, a8 = 2.20862790713908385557e-04,
            a9 = 1.08011567247583939954e-04, a10 = 2.52144565451257326939e-05, a11 = 4.48640949618915160150e-05;
    const D tc = 1.46163214496836224576e+00, tf = -1.21486290535849611461e-01, tt = -3.63867699703950536541e-18;
    const D t0 = 4.83836122723810047042e-01, t1 = -1.47587722994593911752e-01, t2 = 6.46249402391333854778e-02,
            t3 = -3.27885410759859649565e-02, t4 = 1.79706750811820387126e-02, t5 = -1.03142241298341437450e-02,
            t6 = 6.10053870246291332635e-03, t7 = -3.68452016781138256760e-03, t8 = 2.25964780900612472250e-03,
            t9 = -1.40346469989232843813e-03, t10 = 8.81081882437654011382e-04, t11 = -5.38595305356740546715e-04,
            t12 = 3.15632070903625950361e-04, t13 = -3.12754168375120860518e-04, t14 = 3.35529192635519073543e-04;
    const D u0 = -7.72156649015328655494e-02, u1 = 6.32827064025093366517e-01, u2 = 1.45492250137234768737e+00,
            u3 = 9.77717527963372745603e-01, u4 = 2.28963728064692451092e-01, u5 = 1.33810918536787660377e-02;
    const D v1 = 2.45597793713041134822e+00, v2 = 2.12848976379893395361e+00, v3 = 7.69285150456672783825e-01,
            v4 = 1.04222645593369134254e-01, v5 = 3.21709242282423911810e-03;
    const D s0 = -7.72156649015328655494e-02, s1 = 2.14982415960608852501e-01, s2 = 3.25778796408930981787e-01,
            s3 = 1.46350472652464452805e-01, s4 = 2.66422703033638609560e-02, s5 = 1.84028451407337715652e-03,
            s6 = 3.19475326584100867617e-05;
    const D r1 = 1.39200533467621045958e+00, r2 = 7.21935547567138069525e-01, r3 = 1.71933865632803078993e-01,
            r4 = 1.86459191715652901344e-02, r5 = 7.77942496381893596434e-04, r6 = 7.32668430744625636189e-06;
    const D w0 = 4.18938533204672725052e-01, w1 = 8.33333333333329678849e-02, w2 = -2.77777777728775536470e-03,
            w3 = 7.93650558643019558500e-04, w4 = -5.95187557450339963135e-04, w5 = 8.36339918996282139126e-04,
            w6 = -1.63092934096575273989e-03;
    D nadj = 0.0, p, p1, p2, p3, q, r, t, w, y = 0.0, z;
    int i = 0, ix;
    const int hx = vgre_dhw(x);
    const int lx = int(vgre_dlw(x));
    ix = hx & 0x7fffffff;
    if (ix >= 0x7ff00000) return x * x;
    if (ix < 0x3c700000) {
        if ((ix | lx) == 0) return one / zero;
        return -vgre_m_log(vgre_dfabs(x));
    }
    if (hx < 0) {
        if (ix >= 0x43300000) return one / zero;
        t = vgre_m_lgsinpi(x);
        if (t == zero) return one / zero;
        nadj = vgre_m_log(pi / vgre_dfabs(t * x));
        x = -x;
    }
    if ((((ix - 0x3ff00000) | lx) == 0) || (((ix - 0x40000000) | lx) == 0)) r = 0.0;
    else if (ix < 0x40000000) {
        if (ix <= 0x3feccccc) {
            r = -vgre_m_log(x);
            if (ix >= 0x3FE76944) { y = one - x; i = 0; }
            else if (ix >= 0x3FCDA661) { y = x - (tc - one); i = 1; }
            else { y = x; i = 2; }
        } else {
            r = zero;
            if (ix >= 0x3FFBB4C3) { y = 2.0 - x; i = 0; }
            else if (ix >= 0x3FF3B4C4) { y = x - tc; i = 1; }
            else { y = x - one; i = 2; }
        }
        if (i == 0) {
            z = y * y;
            p1 = a0 + z * (a2 + z * (a4 + z * (a6 + z * (a8 + z * a10))));
            p2 = z * (a1 + z * (a3 + z * (a5 + z * (a7 + z * (a9 + z * a11)))));
            p = y * p1 + p2;
            r = r + (p - y / 2.0);
        } else if (i == 1) {
            z = y * y;
            w = z * y;
            p1 = t0 + w * (t3 + w * (t6 + w * (t9 + w * t12)));
            p2 = t1 + w * (t4 + w * (t7 + w * (t10 + w * t13)));
            p3 = t2 + w * (t5 + w * (t8 + w * (t11 + w * t14)));
            p = z * p1 - (tt - w * (p2 + y * p3));
            r = r + (tf + p);
        } else {
            p1 = y * (u0 + y * (u1 + y * (u2 + y * (u3 + y * (u4 + y * u5)))));
            p2 = one + y * (v1 + y * (v2 + y * (v3 + y * (v4 + y * v5))));
            r = r + (p1 / p2 - y / 2.0);
        }
    } else if (ix < 0x40200000) {
        i = vgre_m_toi(x);
        y = x - vgre_i2d(i);
        p = y * (s0 + y * (s1 + y * (s2 + y * (s3 + y * (s4 + y * (s5 + y * s6))))));
        q = one + y * (r1 + y * (r2 + y * (r3 + y * (r4 + y * (r5 + y * r6)))));
        r = y / 2.0 + p / q;
        z = one;
        if (i >= 7) z = z * (y + 6.0);
        if (i >= 6) z = z * (y + 5.0);
        if (i >= 5) z = z * (y + 4.0);
        if (i >= 4) z = z * (y + 3.0);
        if (i >= 3) {
            z = z * (y + 2.0);
            r = r + vgre_m_log(z);
        }
    } else if (ix < 0x43700000) {
        t = vgre_m_log(x);
        z = one / x;
        y = z * z;
        w = w0 + z * (w1 + y * (w2 + y * (w3 + y * (w4 + y * (w5 + y * w6)))));
        r = (x - hlf) * (t - one) + w;
    } else
        r = x * (vgre_m_log(x) - one);
    if (hx < 0) r = nadj - r;
    return r;
}
inline D vgre_m_sinpi(D x) { return vgre_m_trigpi(x, 0); }
inline D vgre_m_cospi(D x) { return vgre_m_trigpi(x, 1); }
// ---- tgamma (FreeBSD msun bsdsrc: b_tgamma.c, b_log.c, b_exp.c)
constant D vgre_m_logFh[129] = {
    0.0, 0.007782140442060381, 0.015504186535963527, 0.02316705928154761,
    0.030771658666765234, 0.038318864302141264, 0.045809536031242715, 0.053244514518837605,
    0.06062462181648698, 0.06795066190852594, 0.07522342123752424, 0.08244366921098845,
    0.08961215868976069, 0.09672962645845473, 0.10379679368156758, 0.11081436634026431,
    0.11778303565643, 0.1247034785010328, 0.13157635778861732, 0.13840232285929233,
    0.14518200984457508, 0.15191604202573217, 0.15860503017665906, 0.16524957289539088,
    0.17185025692651834, 0.1784076574726896, 0.1849223384938341, 0.19139485299956505,
    0.19782574332975855, 0.2042155414287663, 0.21056476910735, 0.21687393830052315,
    0.22314355131402408, 0.22937410106487732, 0.23556607131286, 0.24171993688696602,
    0.2478361639045943, 0.25391520998073247, 0.25995752443668607, 0.265963548496984,
    0.27193371548401046, 0.2778684510030871, 0.28376817313073843, 0.28963329258294834,
    0.29546421289342106, 0.3012613305781997, 0.30702503529482783, 0.3127557100042395,
    0.3184537311180975, 0.32411946865431673, 0.32975328637257917, 0.33535554192076233,
    0.3409265869704541, 0.3464667673461008, 0.35197642315688427, 0.3574558889222317,
    0.3629054936891407, 0.36832556115859916, 0.3737164097938148, 0.37907835293481185,
    0.3844116989102986, 0.38971675114044046, 0.3949938082405424, 0.40024316412745975,
    0.4054651081078191, 0.4106599249853389, 0.4158278951435932, 0.4209692946442374,
    0.42608439531068143, 0.43117346481813, 0.4362367667745275, 0.44127456080514094,
    0.44628710262804816, 0.45127464413963025, 0.4562374334818742, 0.4611757151224083,
    0.46608972992453346, 0.4709797152190731, 0.4758459048698569, 0.4806885293455707,
    0.4855078157816024, 0.49030398804552533, 0.49507726679803454, 0.4998278695566114,
    0.5045560107519123, 0.5092619017905236, 0.5139457511013461, 0.5186077642083546,
    0.5232481437651586, 0.5278670896204858, 0.532464798869114, 0.5370414658973459,
    0.5415972824321216, 0.5461324375974073, 0.5506471179523942, 0.5551415075406112,
    0.5596157879353996, 0.5640701382853877, 0.5685047353526897, 0.5729197535620187,
    0.5773153650352469, 0.5816917396350618, 0.5860490450031648, 0.590387446602108,
    0.5947071077462169, 0.5990081896452466, 0.6032908514389419, 0.6075552502243227,
    0.6118015411066153, 0.6160298772156239, 0.6202404097512044, 0.6244332880123693,
    0.6286086594227527, 0.6327666695706284, 0.636907462236195, 0.6410311794206791,
    0.6451379613736208, 0.649227946625615, 0.6533012720119586, 0.6573580727090302,
    0.6613984822452039, 0.6654226325445052, 0.6694306539429817, 0.6734226752123504,
    0.6773988235909201, 0.6813592248072382, 0.6853040030982811, 0.6892332812385575,
    0.6931471805601177,
};
constant D vgre_m_logFt[129] = {
    0.0, -5.43229938420049e-15, 1.72745674997061e-15, -1.323017818229233e-14,
    -1.154527628289872e-14, -4.665294699583e-15, 5.14884957268581e-14, -2.532168943117445e-14,
    -5.213620639136504e-14, -1.819506003016881e-14, 6.329065958724544e-14, 8.614512936087814e-14,
    -7.355770219435027e-14, 9.638067658552277e-14, 7.598636597194141e-14, 2.57999912830699e-14,
    -4.654729747598444e-14, -7.556920687451336e-14, 1.0195735223708472e-13, -1.7319034406422305e-13,
    -7.718001336828099e-14, 1.0980754099855238e-13, -2.047235780046195e-14, -8.372091099235912e-14,
    1.4088127937111135e-13, 1.2869017157588258e-13, 1.7788850778198106e-13, 6.440856150696891e-14,
    1.6132822667240823e-13, -7.540916511956188e-14, -3.650718883179e-16, 9.120937249914984e-14,
    1.856757095979601e-13, -3.149265065191483e-14, -9.30945949519689e-14, 1.7914338601329117e-13,
    -1.302979717330866e-14, 2.309738521758694e-13, 2.3999540484211735e-13, 1.5393776174455408e-13,
    -3.687042831583768e-13, 3.692037508208009e-13, -9.383417223663699e-14, 9.43339818951269e-14,
    4.148131870425857e-13, -3.792316480209314e-14, 8.403156304792425e-14, -3.426293434828543e-13,
    4.3712191957429144e-13, -1.0475750058776541e-13, -1.1118671389559323e-13, 3.754957725725985e-13,
    1.3912841212197566e-13, 1.077574303757264e-13, 2.9391859187648e-13, -4.2790509060060775e-13,
    2.2774076114039556e-13, 1.0849569622967912e-13, -2.3073801945705757e-13, 1.5761203773969435e-13,
    3.345710269544082e-14, -4.152515806343612e-13, 3.2655698896907146e-13, -4.4704265010452445e-13,
    3.452764795203977e-13, -7.048962392109747e-14, 1.1776978751369214e-13, -1.0774341461609578e-13,
    2.186334329321591e-13, 2.413263949133313e-13, 3.90574622098307e-13, -2.657067920356075e-13,
    3.713514191959202e-13, -1.7166921336082432e-13, -2.8658285157914353e-13, -2.3812542263446807e-13,
    6.576659768580061e-14, -2.821014384618127e-13, 1.0701931762114254e-13, 1.811934636644111e-13,
    9.840465278232627e-14, -3.314915028275254e-13, -1.8302857356041668e-13, -1.620740015674495e-13,
    4.83033149495532e-13, -7.156055317238212e-13, 8.882123951857185e-13, -3.0900580513238243e-13,
    -6.10765519728515e-13, 3.565996966334783e-13, 3.5782396591276384e-13, -4.622608700154458e-13,
    6.227976291722515e-13, 7.283894727206574e-13, 2.680964661521167e-13, -1.0960825046059278e-13,
    2.311949383800537e-14, -5.846905800529924e-13, -2.103748251144494e-14, -2.332318294558741e-13,
    -4.2333694288141915e-13, -4.3933937969737843e-13, 4.1341647073835564e-13, 6.841763641591467e-14,
    4.758553400443064e-13, 8.367967867475769e-13, -8.576373464665864e-13, 2.1913281229340092e-13,
    -6.224284253643115e-13, -1.098359432543843e-13, 6.531043137763365e-13, -4.758019902171077e-13,
    -3.785425126545704e-13, 4.0939233218678666e-13, 8.742438391485829e-13, 2.521818845684288e-13,
    -3.608131360422557e-14, -5.05185559242809e-13, 7.869940332335531e-13, -6.702087696194906e-13,
    1.6108575753932459e-13, 5.852718843625151e-13, -3.524675729790479e-13, -1.8372084495629058e-13,
    8.860668981349492e-13, 6.64862680714687e-13, 6.383161517064652e-13, 2.514423072837607e-13,
    -1.7239444525614835e-13,
};
// log(x) as hi + lo, for finite x > 0 (b_log.c's __log__D)
inline D vgre_m_logD(D x, thread D& lo) {
    const D A1 = 8.3333333333333329e-02, A2 = 1.2499999999943598e-02, A3 = 2.2321527525957776e-03;
    int m, j;
    D F, f, g, q, u, v, u1, u2;
    int hx = vgre_dhw(x);
    if ((hx & 0x7ff00000) == 0) {   // subnormal: scale into the normal range first
        x = x * 18014398509481984.0;
        hx = vgre_dhw(x);
        m = ((hx >> 20) & 0x7ff) - 1023 - 54;
    } else m = ((hx >> 20) & 0x7ff) - 1023;
    g = vgre_dsethw(x, (hx & 0x800fffff) | 0x3ff00000);   // in [1, 2)
    j = vgre_m_toi(128.0 * (g - 1.0) + 0.5);
    F = 0.0078125 * vgre_i2d(j) + 1.0;
    f = g - F;
    g = 1.0 / (2.0 * F + f);
    u = 2.0 * f * g;
    v = u * u;
    q = u * v * (A1 + v * (A2 + v * A3));
    if ((m | j) != 0) {
        u1 = u + 513.0;
        u1 = u1 - 513.0;
    } else
        u1 = vgre_m_tof(u);
    u2 = (2.0 * (f - F * u1) - u1 * f) * g;
    u1 = u1 + (vgre_i2d(m) * vgre_m_logFh[128] + vgre_m_logFh[j]);
    u2 = u2 + vgre_m_logFt[j];
    u2 = u2 + q;
    u2 = u2 + vgre_m_logFt[128] * vgre_i2d(m);
    const D a = vgre_m_tof(u1 + u2);
    lo = (u1 - a) + u2;
    return a;
}
// exp(x + c) for |c| << |x| (b_exp.c's __exp__D)
inline D vgre_m_expD(D x, D c) {
    const D p1 = 1.6666666666666660e-01, p2 = -2.7777777777564776e-03, p3 = 6.6137564717940088e-05,
            p4 = -1.6534060280704225e-06, p5 = 4.1437773411069054e-08;
    const D ln2hi = 0.6931471803691238, ln2lo = 1.9082149292705877e-10, lnhuge = 716.0210375184236, lntiny = -751.3715437269807, invln2 = 1.4426950408889634;
    D hi, lo, z;
    int k;
    if (x != x) return x;
    if (x > lnhuge) return 1.0e300 * 1.0e300;
    if (x < lntiny) return 1.0e-300 * 1.0e-300;
    z = invln2 * x;
    k = vgre_m_toi(z + vgre_dcopysign(0.5, x));
    hi = x - vgre_i2d(k) * ln2hi;
    lo = vgre_i2d(k) * ln2lo - c;
    x = hi - lo;
    z = x * x;
    c = x - z * (p1 + z * (p2 + z * (p3 + z * (p4 + z * p5))));
    c = (x * c) / (2.0 - c);
    return vgre_m_scalbn(1.0 + (hi - (lo - c)), k);
}
// log(Gamma(x)) - as hi + lo - for x >= 6
inline D vgre_m_lgamD(D x, thread D& rb) {
    const D ln2pi_hi = 0.41894531250000000, ln2pi_lo = -6.7792953272582197e-6,
            Pa0 = 8.3333333333333329e-02, Pa1 = -2.7777777777735404e-03, Pa2 = 7.9365079044114095e-04,
            Pa3 = -5.9523715464225254e-04, Pa4 = 8.4161391899445698e-04, Pa5 = -1.9065246069191080e-03,
            Pa6 = 5.9047708485785158e-03, Pa7 = -1.6484018705183290e-02;
    D p, z, thi, tlo, xhi, xlo, ua, ub;
    z = 1.0 / (x * x);
    p = Pa0 + z * (Pa1 + z * (Pa2 + z * (Pa3 + z * (Pa4 + z * (Pa5 + z * (Pa6 + z * Pa7))))));
    p = p / x;
    ua = vgre_m_logD(x, ub);
    ua = ua - 1.0;
    x = x - 0.5;
    xhi = vgre_m_tof(x);
    xlo = x - xhi;
    thi = xhi * ua;
    tlo = xlo * ua + x * ub;
    tlo = tlo + ln2pi_lo;
    tlo = tlo + p;
    ua = ln2pi_hi + tlo;
    ua = ua + thi;
    ub = thi - ua;
    ub = ub + ln2pi_hi;
    ub = ub + tlo;
    rb = ub;
    return ua;
}
// the rational approximation of Gamma near its minimum, as hi + lo
inline D vgre_m_ratgam(D z, D c, thread D& rb) {
    const D a0_hi = 8.8560319441088875e-01, a0_lo = -4.9642368725563397e-17,
            P0 = 6.2138957182182086e-1, P1 = 2.6575719865153347e-1, P2 = 5.5385944642991746e-3,
            P3 = 1.3845669830409657e-3, P4 = 2.4065995003271137e-3,
            Q0 = 1.4501953125000000e+0, Q1 = 1.0625852194801617e+0, Q2 = -2.0747456194385994e-1,
            Q3 = -1.4673413178200542e-1, Q4 = 3.0787817615617552e-2, Q5 = 5.1244934798066622e-3,
            Q6 = -1.7601274143166700e-3, Q7 = 9.3502102357378894e-5, Q8 = 6.1327550747244396e-6;
    D p, q, thi, tlo, ra, b;
    q = Q0 + z * (Q1 + z * (Q2 + z * (Q3 + z * (Q4 + z * (Q5 + z * (Q6 + z * (Q7 + z * Q8)))))));
    p = P0 + z * (P1 + z * (P2 + z * (P3 + z * P4)));
    p = p / q;
    thi = vgre_m_tof(z);
    tlo = (z - thi) + c;
    tlo = tlo * (thi + z);
    thi = thi * thi;
    q = thi;
    thi = vgre_m_tof(thi);
    tlo = tlo + (q - thi);
    ra = vgre_m_tof(p);
    b = p - ra;
    tlo = tlo * p + thi * b + a0_lo;
    thi = thi * ra;
    ra = vgre_m_tof(thi + a0_hi);
    rb = ((a0_hi - ra) + thi) + tlo;
    return ra;
}
// Gamma(x) for 0 < x (and x not tiny)
inline D vgre_m_tgpos(D x) {
    const D left = -0.3955078125, x0 = 4.6163214496836236e-1, xmax = 171.624376956302725;
    D t, y, ym1, ya, yb, ra, rb, d, xhi, xlo;
    if (x >= 6.0) {
        if (x > xmax) return 1.0e300 * 1.0e300;
        ya = vgre_m_lgamD(x, yb);
        return vgre_m_expD(ya, yb);
    }
    if (x >= 1.0 + left + x0) {   // small_gam
        y = x - 1.0;
        if (y <= 1.0 + (left + x0)) {
            ya = vgre_m_ratgam(y - x0, 0.0, yb);
            return ya + yb;
        }
        ra = vgre_m_tof(y);
        ya = ra - 1.0;
        y = y - 1.0;
        yb = y - ya;
        rb = yb;
        for (ym1 = y - 1.0; ym1 > left + x0; ) {
            t = ra * ya;
            rb = ra * yb + y * rb;
            ra = vgre_m_tof(t);
            rb = rb + (t - ra);
            y = ym1;
            ym1 = ym1 - 1.0;
            ya = ya - 1.0;
        }
        ya = vgre_m_ratgam(y - x0, 0.0, yb);
        y = rb * (ya + yb) + ra * yb;
        y = y + ya * ra;
        return y;
    }
    // smaller_gam
    if (x < x0 + left) {
        t = vgre_m_tof(x);
        d = (t + x) * (x - t);
        t = t * t;
        xhi = vgre_m_tof(t + x);
        xlo = x - xhi;
        xlo = xlo + t;
        xlo = xlo + d;
        t = 1.0 - x0;
        t = t + x;
        d = 1.0 - x0;
        d = d - t;
        d = d + x;
        x = xhi + xlo;
    } else {
        xhi = vgre_m_tof(x);
        xlo = x - xhi;
        t = x - x0;
        d = -x0 - t;
        d = d + x;
    }
    ra = vgre_m_ratgam(t, d, rb);
    d = vgre_m_tof(ra / x);
    ra = ra - d * xhi;
    ra = ra - d * xlo;
    ra = ra + rb;
    return d + ra / x;
}
inline D vgre_m_tgamma(D x) {
    const D zero = 0.0, iota = 1.3877787807814457e-17, pi = 3.14159265358979311600e+00;   // iota = 2^-56
    D y, z, la, lb, sa, sb;
    bool neg;
    if (x > iota) return vgre_m_tgpos(x);
    if (x > -iota) return 1.0 / x;
    if ((vgre_dhw(x) & 0x7ff00000) == 0x7ff00000) return x - x;   // NaN, or -inf
    // neg_gam
    y = -vgre_dfloor(-x);   // ceil(x)
    if (y == x) return (x - x) / zero;
    z = y - x;
    if (z > 0.5) z = 1.0 - z;
    y = y * 0.5;
    neg = y == -vgre_dfloor(-y);
    if (z < 0.25) z = vgre_m_sinpi(z);
    else z = vgre_m_cospi(0.5 - z);
    if (x < -170.0) {
        if (x < -190.0) return neg ? -0.0 : 0.0;
        y = 1.0 - x;
        la = vgre_m_lgamD(y, lb);
        sa = vgre_m_logD(pi / z, sb);
        la = la - sa;
        lb = lb - sb;
        y = -(la + lb);
        z = -((y + la) + lb);   // the rounding error of y (b_tgamma.c adds it with the wrong sign: 290 ulps at -170.5)
        y = vgre_m_expD(y, z);
        return neg ? -y : y;
    }
    y = 1.0 - x;
    if (1.0 - y == x) y = vgre_m_tgpos(y);
    else y = -x * vgre_m_tgpos(-x);
    if (neg) y = -y;
    return pi / (y * z);
}
// ---- the CUDA names (codegen maps a double call to these)
inline D vgre_m_log2(D x) { return vgre_m_log2_10(x, false); }
inline D vgre_m_log10(D x) { return vgre_m_log2_10(x, true); }
inline D vgre_m_sin(D x) { return vgre_m_trig(x, 0); }
inline D vgre_m_cos(D x) { return vgre_m_trig(x, 1); }
inline D vgre_m_tan(D x) { return vgre_m_trig(x, 2); }
inline D vgre_m_exp2(D x) { return vgre_m_pow(2.0, x); }
inline D vgre_m_exp10(D x) { return vgre_m_pow(10.0, x); }
inline D vgre_m_rsqrt(D x) { return 1.0 / vgre_dsqrt(x); }
inline D vgre_m_rcbrt(D x) { return 1.0 / vgre_m_cbrt(x); }
inline D vgre_m_erf1(D x) { return vgre_m_erf(x, false); }
inline D vgre_m_erfc(D x) { return vgre_m_erf(x, true); }
