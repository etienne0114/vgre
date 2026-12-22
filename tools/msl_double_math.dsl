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
