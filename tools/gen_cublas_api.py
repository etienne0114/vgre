#!/usr/bin/env python3
"""Generate src/api/cublas/cublas_api.cpp: every cuBLAS function of NVIDIA's cublas_api.h on
NVIDIA's signature (tools/cublas_api_signatures.json, from tools/extract_cublas_signatures.py),
each a thin wrapper over src/api/cublas/blas_engine.h / cublas_ext.h.

usage: tools/gen_cublas_api.py   (rewrites src/api/cublas/cublas_api.cpp)

Functions kept in the hand-written files (handle state, the logger, the float / double GEMM
with its blocked kernels) are listed in KEEP. A few VGRE extensions that predate the NVIDIA
signatures (batched forms NVIDIA does not have) are generated from EXTRA.
"""
import json
import os
import re

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIGS = json.load(open(os.path.join(REPO, 'tools', 'cublas_api_signatures.json')))
OUT = os.path.join(REPO, 'src', 'api', 'cublas', 'cublas_api.cpp')

KEEP = {
    'cublasCreate_v2', 'cublasDestroy_v2', 'cublasGetVersion_v2', 'cublasSetStream_v2', 'cublasGetStream_v2',
    'cublasSetMathMode', 'cublasGetMathMode', 'cublasSetAtomicsMode', 'cublasGetAtomicsMode',
    'cublasSetWorkspace_v2', 'cublasLoggerConfigure', 'cublasSetLoggerCallback', 'cublasGetLoggerCallback',
    'cublasSgemm_v2', 'cublasDgemm_v2',
}

E = {'S': 'float', 'D': 'double', 'C': 'std::complex<float>', 'Z': 'std::complex<double>'}
R = {'S': 'float', 'D': 'double', 'C': 'float', 'Z': 'double'}
DT = {'S': 0, 'D': 1, 'C': 4, 'Z': 5}

# NVIDIA types -> the shim's (same ABI): enums are ints, handles pointers
TYPE_SUBST = [
    (r'\bcublasHandle_t\b', 'cublasHandle_t'),
    (r'\bcudaDataType_t\b', 'int'), (r'\bcudaDataType\b', 'int'), (r'\bcublasComputeType_t\b', 'int'),
    (r'\bcublasGemmAlgo_t\b', 'int'), (r'\blibraryPropertyType\b', 'int'),
    (r'\bcublasEmulationStrategy_t\b', 'int'), (r'\bcudaEmulationSpecialValuesSupport\b', 'int'),
    (r'\bcudaEmulationMantissaControl\b', 'int'), (r'\bcublasPointerMode_t\b', 'int'),
]


def ctype(t):
    for a, b in TYPE_SUBST:
        t = re.sub(a, b, t)
    return t


def decl(name, sig, override_name=None):
    ps = []
    for pn, pt in sig['params']:
        t = ctype(pt)
        if t.endswith('*') or t.endswith('* const'):
            ps.append('%s%s' % (t if t.endswith('*') else t, pn) if t.endswith('*') else '%s %s' % (t, pn))
        else:
            ps.append('%s %s' % (t, pn))
    ret = ctype(sig['ret'])
    return '%s %s(%s)' % (ret, override_name or name, ', '.join(ps) if ps else 'void')


def hdecl(name, sig):
    ps = ', '.join('%s%s%s' % (t, '' if t.endswith('*') else ' ', n) for n, t in sig['params']) or 'void'
    return '%s %s(%s)' % (sig['ret'], name, ps)


def is_ptr(t):
    return '*' in t or '[' in t


def hook(sig):
    """VGRE_HOST_ARGS naming every pointer parameter (arrays of pointers with their count)."""
    names = []
    count = None
    for pn, pt in sig['params']:
        if pn in ('batchCount', 'batchSize'):
            count = pn
    for pn, pt in sig['params']:
        if pn == 'handle' or not is_ptr(pt):
            continue
        stars = pt.count('*')
        base = re.sub(r'\b(const|volatile)\b', ' ', pt.split('*')[0]).strip()
        plain = re.match(r'^(void|char|int|long long|float|double|__half|__nv_bfloat16|cuComplex|cuDoubleComplex|'
                         r'unsigned char|int64_t|size_t|cublasOperation_t)$', base)
        if not plain or stars > 2:
            return 'VGRE_HOST_ACCESS();'
        if stars == 2:
            if pn in ('Aarray', 'Barray', 'Carray', 'xarray', 'yarray', 'TauArray', 'A', 'B', 'C', 'Ainv'):
                if count is None:
                    return 'VGRE_HOST_ACCESS();'
                names.append('VGRE_PTR_ARRAY(%s, %s)' % (pn, total_count(sig, count)))
                continue
            return 'VGRE_HOST_ACCESS();'
        names.append(pn)
    return 'VGRE_HOST_ARGS(%s);' % ', '.join(names)


def total_count(sig, count):
    return count


def pnames(sig):
    return [p[0] for p in sig['params']]


# ── bodies ───────────────────────────────────────────────────────────────────
def L(letter):
    return E[letter]


def body(name, sig):
    """C++ statements for `name`, or None when not generated."""
    n = name[len('cublas'):]
    n = re.sub(r'_64$', '', n)
    n = re.sub(r'_v2$', '', n)
    p = set(pnames(sig))
    is64 = name.endswith('_64')

    def ret(expr):
        return 'return static_cast<cublasStatus_t>(%s);' % expr

    m = re.match(r'^I([sdcz])am(ax|in)$', n)
    if m:
        e = L(m.group(1).upper())
        rt = 'int64_t' if is64 else 'int'
        return ('if (!result) return CUBLAS_STATUS_INVALID_VALUE;\n'
                '*result = static_cast<%s>(vgre_blas::iamax<%s>(n, rc<%s>(x), incx, %s));\nreturn CUBLAS_STATUS_SUCCESS;'
                % (rt, e, e, 'true' if m.group(2) == 'in' else 'false'))
    m = re.match(r'^([SD])([cz]?)(asum|nrm2)$', n)
    if m:
        e = E[{'': m.group(1), 'c': 'C', 'z': 'Z'}[m.group(2)]]
        return ('if (!result) return CUBLAS_STATUS_INVALID_VALUE;\n'
                '*result = vgre_blas::%s<%s>(n, rc<%s>(x), incx);\nreturn CUBLAS_STATUS_SUCCESS;' % (m.group(3), e, e))
    m = re.match(r'^([SDCZ])dot([uc]?)$', n)
    if m:
        e = L(m.group(1))
        return ('if (!result) return CUBLAS_STATUS_INVALID_VALUE;\n'
                '*rw<%s>(result) = vgre_blas::dot<%s>(n, rc<%s>(x), incx, rc<%s>(y), incy, %s);\nreturn CUBLAS_STATUS_SUCCESS;'
                % (e, e, e, e, 'true' if m.group(2) == 'c' else 'false'))
    m = re.match(r'^([SDCZ])axpy$', n)
    if m:
        e = L(m.group(1))
        return ret('vgre_blas::axpy<%s>(n, sv<%s>(alpha), rc<%s>(x), incx, rw<%s>(y), incy)' % (e, e, e, e))
    m = re.match(r'^([SDCZ])(copy|swap)$', n)
    if m:
        e = L(m.group(1))
        if m.group(2) == 'copy':
            return ret('vgre_blas::copy<%s>(n, rc<%s>(x), incx, rw<%s>(y), incy)' % (e, e, e))
        return ret('vgre_blas::swap<%s>(n, rw<%s>(x), incx, rw<%s>(y), incy)' % (e, e, e))
    m = re.match(r'^(S|D|C|Z|Cs|Zd)scal$', n)
    if m:
        t = m.group(1)
        e = L(t[0])
        s = R[t[0]] if len(t) == 2 else e
        return ret('vgre_blas::scal<%s>(n, sv<%s>(alpha), rw<%s>(x), incx)' % (e, s, e))
    m = re.match(r'^(S|D|C|Z|Cs|Zd)rot$', n)
    if m:
        t = m.group(1)
        e = L(t[0])
        s = R[t[0]] if (len(t) == 2 or t in 'SD') else e
        return ret('vgre_blas::rot<%s>(n, rw<%s>(x), incx, rw<%s>(y), incy, sv<%s>(c), sv<%s>(s))'
                   % (e, e, e, R[t[0]], s))
    m = re.match(r'^([SDCZ])rotg$', n)
    if m:
        t = m.group(1)
        if t in 'SD':
            return 'vgre_blas::rotg<%s>(a, b, c, s);\nreturn CUBLAS_STATUS_SUCCESS;' % E[t]
        return ('vgre_blas::rotg<%s>(rw<%s>(a), rw<%s>(b), c, rw<%s>(s));\nreturn CUBLAS_STATUS_SUCCESS;'
                % (R[t], E[t], E[t], E[t]))
    m = re.match(r'^([SD])rotm$', n)
    if m:
        return 'vgre_blas::rotm<%s>(n, x, incx, y, incy, param);\nreturn CUBLAS_STATUS_SUCCESS;' % E[m.group(1)]
    m = re.match(r'^([SD])rotmg$', n)
    if m:
        return 'vgre_blas::rotmg<%s>(d1, d2, x1, y1, param);\nreturn CUBLAS_STATUS_SUCCESS;' % E[m.group(1)]

    # ── level 2 ──
    m = re.match(r'^([SDCZ])gemv$', n)
    if m:
        e = L(m.group(1))
        return ret('vgre_blas::gemv<%s>(trans, m, n, sv<%s>(alpha), rc<%s>(A), lda, rc<%s>(x), incx, sv<%s>(beta), rw<%s>(y), incy)'
                   % (e, e, e, e, e, e))
    m = re.match(r'^([SDCZ])gbmv$', n)
    if m:
        e = L(m.group(1))
        return ret('vgre_blas::gbmv<%s>(trans, m, n, kl, ku, sv<%s>(alpha), rc<%s>(A), lda, rc<%s>(x), incx, sv<%s>(beta), rw<%s>(y), incy)'
                   % (e, e, e, e, e, e))
    m = re.match(r'^([SDCZ])(sy|he)mv$', n)
    if m:
        e = L(m.group(1))
        return ret('vgre_blas::symv<%s>(uplo, n, sv<%s>(alpha), rc<%s>(A), lda, rc<%s>(x), incx, sv<%s>(beta), rw<%s>(y), incy, %s)'
                   % (e, e, e, e, e, e, 'true' if m.group(2) == 'he' else 'false'))
    m = re.match(r'^([SDCZ])(sb|hb)mv$', n)
    if m:
        e = L(m.group(1))
        return ret('vgre_blas::sbmv<%s>(uplo, n, k, sv<%s>(alpha), rc<%s>(A), lda, rc<%s>(x), incx, sv<%s>(beta), rw<%s>(y), incy, %s)'
                   % (e, e, e, e, e, e, 'true' if m.group(2) == 'hb' else 'false'))
    m = re.match(r'^([SDCZ])(sp|hp)mv$', n)
    if m:
        e = L(m.group(1))
        return ret('vgre_blas::spmv<%s>(uplo, n, sv<%s>(alpha), rc<%s>(AP), rc<%s>(x), incx, sv<%s>(beta), rw<%s>(y), incy, %s)'
                   % (e, e, e, e, e, e, 'true' if m.group(2) == 'hp' else 'false'))
    m = re.match(r'^([SDCZ])ger([uc]?)$', n)
    if m:
        e = L(m.group(1))
        return ret('vgre_blas::ger<%s>(m, n, sv<%s>(alpha), rc<%s>(x), incx, rc<%s>(y), incy, rw<%s>(A), lda, %s)'
                   % (e, e, e, e, e, 'true' if m.group(2) == 'c' else 'false'))
    m = re.match(r'^([SDCZ])(sy|he|sp|hp)r(2?)$', n)
    if m:
        t, kind, two = m.groups()
        e = L(t)
        herm = 'true' if kind in ('he', 'hp') else 'false'
        # Hermitian rank-1 alpha is real; rank-2 complex
        alpha = 'sv<%s>(alpha)' % (R[t] if (kind in ('he', 'hp') and not two) else e)
        if kind in ('sy', 'he'):
            if two:
                return ret('vgre_blas::syr2<%s>(uplo, n, %s, rc<%s>(x), incx, rc<%s>(y), incy, rw<%s>(A), lda, %s)'
                           % (e, alpha, e, e, e, herm))
            return ret('vgre_blas::syr<%s>(uplo, n, %s, rc<%s>(x), incx, rw<%s>(A), lda, %s)' % (e, alpha, e, e, herm))
        if two:
            return ret('vgre_blas::spr2<%s>(uplo, n, %s, rc<%s>(x), incx, rc<%s>(y), incy, rw<%s>(AP), %s)'
                       % (e, alpha, e, e, e, herm))
        return ret('vgre_blas::spr<%s>(uplo, n, %s, rc<%s>(x), incx, rw<%s>(AP), %s)' % (e, alpha, e, e, herm))
    m = re.match(r'^([SDCZ])t([rbp])(mv|sv)$', n)
    if m:
        t, st, op = m.groups()
        e = L(t)
        store = {'r': 'Full', 'b': 'Band', 'p': 'Packed'}[st]
        a = 'AP' if st == 'p' else 'A'
        lda = 'lda' if st != 'p' else '0'
        k = 'k' if st == 'b' else '0'
        return ret('vgre_blas::trmv<%s>(uplo, trans, diag, n, rc<%s>(%s), %s, rw<%s>(x), incx, vgre_blas::Store::%s, %s, %s)'
                   % (e, e, a, lda, e, store, k, 'true' if op == 'sv' else 'false'))

    # ── level 3 ──
    m = re.match(r'^([SDCZ])gemm(3m)?$', n)
    if m and m.group(1) in 'SD':
        return ret('gemmSD(handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc)')
    if m:
        e = L(m.group(1))
        return ret('vgre_blas::gemm<%s>(transa, transb, m, n, k, sv<%s>(alpha), rc<%s>(A), lda, rc<%s>(B), ldb, sv<%s>(beta), rw<%s>(C), ldc)'
                   % (e, e, e, e, e, e))
    m = re.match(r'^([SDCZ])gemm(3m)?(Batched|StridedBatched)$', n)
    if m:
        e = L(m.group(1))
        if m.group(3) == 'Batched':
            a, b, c = 'rc<%s>(Aarray[i])' % e, 'rc<%s>(Barray[i])' % e, 'rw<%s>(Carray[i])' % e
        else:
            a, b, c = 'rc<%s>(A) + i * strideA' % e, 'rc<%s>(B) + i * strideB' % e, 'rw<%s>(C) + i * strideC' % e
        if m.group(1) in 'SD':
            a, b, c = [re.sub(r'^r[cw]<[a-z]+>\((\w+(?:\[i\])?)\)', r'\1', v) for v in (a, b, c)]
            call = 'gemmSD(handle, transa, transb, m, n, k, alpha, %s, lda, %s, ldb, beta, %s, ldc)' % (a, b, c)
        else:
            call = 'vgre_blas::gemm<%s>(transa, transb, m, n, k, sv<%s>(alpha), %s, lda, %s, ldb, sv<%s>(beta), %s, ldc)' % (e, e, a, b, e, c)
        return ('if (batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;\n'
                'for (int64_t i = 0; i < batchCount; ++i) {\n'
                '    int s = %s;\n'
                '    if (s) return static_cast<cublasStatus_t>(s);\n}\nreturn CUBLAS_STATUS_SUCCESS;' % call)
    m = re.match(r'^([SDCZ])(sy|he)mm$', n)
    if m:
        e = L(m.group(1))
        return ret('vgre_blas::symm<%s>(side, uplo, m, n, sv<%s>(alpha), rc<%s>(A), lda, rc<%s>(B), ldb, sv<%s>(beta), rw<%s>(C), ldc, %s)'
                   % (e, e, e, e, e, e, 'true' if m.group(2) == 'he' else 'false'))
    m = re.match(r'^([SDCZ])(sy|he)r(k|2k|kx)$', n)
    if m:
        t, kind, op = m.groups()
        e = L(t)
        herm = kind == 'he'
        kindnum = {'k': 0, '2k': 1, 'kx': 2}[op]
        alpha = 'sv<%s>(alpha)' % (R[t] if (herm and op == 'k') else e)
        beta = 'sv<%s>(beta)' % (R[t] if herm else e)
        b = 'rc<%s>(B), ldb' % e if op != 'k' else 'nullptr, 0'
        return ret('vgre_blas::syrkAny<%s>(%d, uplo, trans, n, k, %s, rc<%s>(A), lda, %s, %s, rw<%s>(C), ldc, %s)'
                   % (e, kindnum, alpha, e, b, beta, e, 'true' if herm else 'false'))
    m = re.match(r'^([SDCZ])trmm$', n)
    if m:
        e = L(m.group(1))
        return ret('vgre_blas::trmm<%s>(side, uplo, trans, diag, m, n, sv<%s>(alpha), rc<%s>(A), lda, rc<%s>(B), ldb, rw<%s>(C), ldc)'
                   % (e, e, e, e, e))
    m = re.match(r'^([SDCZ])trsm$', n)
    if m:
        e = L(m.group(1))
        return ret('vgre_blas::trsm<%s>(side, uplo, trans, diag, m, n, sv<%s>(alpha), rc<%s>(A), lda, rw<%s>(B), ldb)'
                   % (e, e, e, e))
    m = re.match(r'^([SDCZ])trsmBatched$', n)
    if m:
        e = L(m.group(1))
        return ('if (batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;\n'
                'for (int64_t i = 0; i < batchCount; ++i) {\n'
                '    int s = vgre_blas::trsm<%s>(side, uplo, trans, diag, m, n, sv<%s>(alpha), rc<%s>(A[i]), lda, rw<%s>(B[i]), ldb);\n'
                '    if (s) return static_cast<cublasStatus_t>(s);\n}\nreturn CUBLAS_STATUS_SUCCESS;' % (e, e, e, e))
    m = re.match(r'^([SDCZ])geam$', n)
    if m:
        e = L(m.group(1))
        return ret('vgre_blas::geam<%s>(transa, transb, m, n, sv<%s>(alpha), rc<%s>(A), lda, sv<%s>(beta), rc<%s>(B), ldb, rw<%s>(C), ldc)'
                   % (e, e, e, e, e, e))
    m = re.match(r'^([SDCZ])dgmm$', n)
    if m:
        e = L(m.group(1))
        return ret('vgre_blas::dgmm<%s>(mode, m, n, rc<%s>(A), lda, rc<%s>(x), incx, rw<%s>(C), ldc)' % (e, e, e, e))
    m = re.match(r'^([SDCZ])(tpttr|trttp)$', n)
    if m:
        e = L(m.group(1))
        if m.group(2) == 'tpttr':
            return ret('vgre_blas::tpttr<%s>(uplo, n, rc<%s>(AP), rw<%s>(A), lda)' % (e, e, e))
        return ret('vgre_blas::trttp<%s>(uplo, n, rc<%s>(A), lda, rw<%s>(AP))' % (e, e, e))
    m = re.match(r'^([SDCZ])gemv(Batched|StridedBatched)$', n)
    if m:
        e = L(m.group(1))
        if m.group(2) == 'Batched':
            a, x, y = 'rc<%s>(Aarray[i])' % e, 'rc<%s>(xarray[i])' % e, 'rw<%s>(yarray[i])' % e
        else:
            a, x, y = 'rc<%s>(A) + i * strideA' % e, 'rc<%s>(x) + i * stridex' % e, 'rw<%s>(y) + i * stridey' % e
        return ('if (batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;\n'
                'for (int64_t i = 0; i < batchCount; ++i) {\n'
                '    int s = vgre_blas::gemv<%s>(trans, m, n, sv<%s>(alpha), %s, lda, %s, incx, sv<%s>(beta), %s, incy);\n'
                '    if (s) return static_cast<cublasStatus_t>(s);\n}\nreturn CUBLAS_STATUS_SUCCESS;' % (e, e, a, x, e, y))
    m = re.match(r'^(HSH|HSS|TST|TSS)gemv(Batched|StridedBatched)$', n)
    if m:
        kind = m.group(1)
        inT = 'vgre_blas::R_16F' if kind[0] == 'H' else 'vgre_blas::R_16BF'
        yT = 'vgre_blas::R_32F' if kind[2] == 'S' else inT
        ysz = '4' if kind[2] == 'S' else '2'
        if m.group(2) == 'Batched':
            a, x, y = 'Aarray[i]', 'xarray[i]', 'yarray[i]'
        else:
            a, x, y = 'A + i * strideA', 'x + i * stridex', 'y + i * stridey'
        return ('if (batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;\n(void)%s;\n'
                'for (int64_t i = 0; i < batchCount; ++i) {\n'
                '    int s = vgre_blas::gemvMixed(trans, m, n, *alpha, %s, %s, lda, %s, incx, *beta, %s, %s, incy);\n'
                '    if (s) return static_cast<cublasStatus_t>(s);\n}\nreturn CUBLAS_STATUS_SUCCESS;'
                % (ysz, a, inT, x, y, yT))

    # ── LAPACK-like batched ──
    m = re.match(r'^([SDCZ])getrfBatched$', n)
    if m:
        e = L(m.group(1))
        return ('if (n < 0 || lda < std::max(1, n) || batchSize < 0) return CUBLAS_STATUS_INVALID_VALUE;\n'
                'for (int i = 0; i < batchSize; ++i) {\n'
                '    int inf = 0;\n'
                '    vgre_blas::getrf<%s>(n, rw<%s>(A[i]), lda, P ? P + static_cast<int64_t>(i) * n : nullptr, &inf);\n'
                '    if (info) info[i] = inf;\n}\nreturn CUBLAS_STATUS_SUCCESS;' % (e, e))
    m = re.match(r'^([SDCZ])getrsBatched$', n)
    if m:
        e = L(m.group(1))
        return ('int bad = trans < 0 || trans > 2 ? 2 : n < 0 ? 3 : nrhs < 0 ? 4 : lda < std::max(1, n) ? 6 : ldb < std::max(1, n) ? 9 : batchSize < 0 ? 11 : 0;\n'
                'if (info) *info = -bad;\n'
                'if (bad) return CUBLAS_STATUS_INVALID_VALUE;\n'
                'for (int i = 0; i < batchSize; ++i)\n'
                '    vgre_blas::getrs<%s>(trans, n, nrhs, rc<%s>(Aarray[i]), lda, devIpiv ? devIpiv + static_cast<int64_t>(i) * n : nullptr, rw<%s>(Barray[i]), ldb);\n'
                'return CUBLAS_STATUS_SUCCESS;' % (e, e, e))
    m = re.match(r'^([SDCZ])getriBatched$', n)
    if m:
        e = L(m.group(1))
        return ('if (n < 0 || lda < std::max(1, n) || ldc < std::max(1, n) || batchSize < 0) return CUBLAS_STATUS_INVALID_VALUE;\n'
                'for (int i = 0; i < batchSize; ++i) {\n'
                '    const %s* lu = rc<%s>(A[i]);\n'
                '    %s* inv = rw<%s>(C[i]);\n'
                '    int sing = 0;\n'
                '    for (int k = 0; k < n && !sing; ++k) if (lu[k + static_cast<int64_t>(k) * lda] == %s(0)) sing = k + 1;\n'
                '    if (info) info[i] = sing;\n'
                '    if (sing) continue;\n'
                '    for (int j = 0; j < n; ++j) for (int r = 0; r < n; ++r) inv[r + static_cast<int64_t>(j) * ldc] = %s(r == j ? 1 : 0);\n'
                '    vgre_blas::getrs<%s>(0, n, n, lu, lda, P ? P + static_cast<int64_t>(i) * n : nullptr, inv, ldc);\n'
                '}\nreturn CUBLAS_STATUS_SUCCESS;' % (e, e, e, e, e, e, e))
    m = re.match(r'^([SDCZ])matinvBatched$', n)
    if m:
        e = L(m.group(1))
        return ('if (n < 0 || n > 32 || lda < std::max(1, n) || lda_inv < std::max(1, n) || batchSize < 0) return CUBLAS_STATUS_INVALID_VALUE;\n'
                'for (int i = 0; i < batchSize; ++i) {\n'
                '    std::vector<%s> lu(static_cast<size_t>(n) * n);\n'
                '    std::vector<int> piv(n);\n'
                '    for (int j = 0; j < n; ++j) for (int r = 0; r < n; ++r) lu[r + static_cast<size_t>(j) * n] = rc<%s>(A[i])[r + static_cast<int64_t>(j) * lda];\n'
                '    int inf = 0;\n'
                '    vgre_blas::getrf<%s>(n, lu.data(), n, piv.data(), &inf);\n'
                '    if (info) info[i] = inf;\n'
                '    if (inf) continue;\n'
                '    %s* inv = rw<%s>(Ainv[i]);\n'
                '    for (int j = 0; j < n; ++j) for (int r = 0; r < n; ++r) inv[r + static_cast<int64_t>(j) * lda_inv] = %s(r == j ? 1 : 0);\n'
                '    vgre_blas::getrs<%s>(0, n, n, lu.data(), n, piv.data(), inv, lda_inv);\n'
                '}\nreturn CUBLAS_STATUS_SUCCESS;' % (e, e, e, e, e, e, e))
    m = re.match(r'^([SDCZ])geqrfBatched$', n)
    if m:
        e = L(m.group(1))
        return ('int bad = m < 0 ? 2 : n < 0 ? 3 : lda < std::max(1, m) ? 5 : batchSize < 0 ? 8 : 0;\n'
                'if (info) *info = -bad;\n'
                'if (bad) return CUBLAS_STATUS_INVALID_VALUE;\n'
                'for (int i = 0; i < batchSize; ++i) vgre_blas::geqrf<%s>(m, n, rw<%s>(Aarray[i]), lda, rw<%s>(TauArray[i]));\n'
                'return CUBLAS_STATUS_SUCCESS;' % (e, e, e))
    m = re.match(r'^([SDCZ])gelsBatched$', n)
    if m:
        e = L(m.group(1))
        return ('int bad = trans != 0 ? 2 : m < 0 ? 3 : (n < 0 || n > m) ? 4 : nrhs < 0 ? 5 : lda < std::max(1, m) ? 7 : ldc < std::max(1, m) ? 9 : batchSize < 0 ? 12 : 0;\n'
                'if (info) *info = -bad;\n'
                'if (bad) return CUBLAS_STATUS_INVALID_VALUE;\n'
                'for (int i = 0; i < batchSize; ++i) {\n'
                '    %s* a = rw<%s>(Aarray[i]);\n'
                '    %s* c = rw<%s>(Carray[i]);\n'
                '    std::vector<%s> tau(std::max(1, std::min(m, n)));\n'
                '    vgre_blas::geqrf<%s>(m, n, a, lda, tau.data());\n'
                '    int rank = 0;\n'
                '    for (int k = 0; k < n && !rank; ++k) if (a[k + static_cast<int64_t>(k) * lda] == %s(0)) rank = k + 1;\n'
                '    if (devInfoArray) devInfoArray[i] = rank;\n'
                '    if (rank) continue;\n'
                '    vgre_blas::ormqrH<%s>(m, n, a, lda, tau.data(), c, ldc, nrhs);\n'
                '    for (int j = 0; j < nrhs; ++j)\n'
                '        vgre_blas::trsvAny<%s>(vgre_blas::Tri<%s>{a, n, lda, 0, vgre_blas::Store::Full, vgre_blas::Upper}, 0, false,\n'
                '                              vgre_blas::Vec<%s>{c + static_cast<int64_t>(j) * ldc, 1, n});\n'
                '}\nreturn CUBLAS_STATUS_SUCCESS;' % (e, e, e, e, e, e, e, e, e, e, e))
    m = re.match(r'^([SD])gemmGroupedBatched$', n)
    if m:
        e = L(m.group(1))
        return ('if (group_count < 0) return CUBLAS_STATUS_INVALID_VALUE;\n'
                'int64_t idx = 0;\n'
                'for (int g = 0; g < group_count; ++g) {\n'
                '    for (int64_t b = 0; b < group_size[g]; ++b, ++idx) {\n'
                '        int s = vgre_blas::gemm<%s>(transa_array[g], transb_array[g], m_array[g], n_array[g], k_array[g], alpha_array[g],\n'
                '                                   Aarray[idx], lda_array[g], Barray[idx], ldb_array[g], beta_array[g], Carray[idx], ldc_array[g]);\n'
                '        if (s) return static_cast<cublasStatus_t>(s);\n    }\n}\nreturn CUBLAS_STATUS_SUCCESS;' % e)

    # ── mixed types ──
    if 'algo' in p:
        pre = '(void)algo;\n'
        b = body_noalgo(name, sig, n, p)
        return pre + b if b else None
    return body_noalgo(name, sig, n, p)


def body_noalgo(name, sig, n, p):
    def ret(expr):
        return 'return static_cast<cublasStatus_t>(%s);' % expr
    is64 = name.endswith('_64')
    if n == 'GemmEx':
        return ret('gemmExFast(handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb, beta, C, Ctype, ldc, computeType)')
    if n == 'GemmBatchedEx':
        return ('if (batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;\n'
                'for (int64_t i = 0; i < batchCount; ++i) {\n'
                '    int s = gemmExFast(handle, transa, transb, m, n, k, alpha, Aarray[i], Atype, lda, Barray[i], Btype, ldb, beta, Carray[i], Ctype, ldc, computeType);\n'
                '    if (s) return static_cast<cublasStatus_t>(s);\n}\nreturn CUBLAS_STATUS_SUCCESS;')
    if n == 'GemmStridedBatchedEx':
        return ('if (batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;\n'
                'for (int64_t i = 0; i < batchCount; ++i) {\n'
                '    int s = gemmExFast(handle, transa, transb, m, n, k, alpha, elemAt(A, Atype, i * strideA), Atype, lda,\n'
                '                              elemAt(B, Btype, i * strideB), Btype, ldb, beta, elemAt(C, Ctype, i * strideC), Ctype, ldc, computeType);\n'
                '    if (s) return static_cast<cublasStatus_t>(s);\n}\nreturn CUBLAS_STATUS_SUCCESS;')
    if n == 'GemmGroupedBatchedEx':
        return ('if (group_count < 0) return CUBLAS_STATUS_INVALID_VALUE;\n'
                'const char kind = vgre_blas::computeKind(computeType);\n'
                'const size_t ssz = (kind == \'d\' ? 8 : kind == \'h\' ? 2 : 4) * (vgre_blas::dtComplex(Ctype) ? 2 : 1);\n'
                'int64_t idx = 0;\n'
                'for (int g = 0; g < group_count; ++g) {\n'
                '    const char* al = static_cast<const char*>(alpha_array) + g * ssz;\n'
                '    const char* be = static_cast<const char*>(beta_array) + g * ssz;\n'
                '    for (int64_t b = 0; b < group_size[g]; ++b, ++idx) {\n'
                '        int s = gemmExFast(handle, transa_array[g], transb_array[g], m_array[g], n_array[g], k_array[g], al, Aarray[idx], Atype,\n'
                '                                  lda_array[g], Barray[idx], Btype, ldb_array[g], be, Carray[idx], Ctype, ldc_array[g], computeType);\n'
                '        if (s) return static_cast<cublasStatus_t>(s);\n    }\n}\nreturn CUBLAS_STATUS_SUCCESS;')
    if n in ('SgemmEx', 'CgemmEx', 'Cgemm3mEx'):
        comp = 'vgre_blas::C32F'
        return ret('gemmExFast(handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb, beta, C, Ctype, ldc, %s)' % comp)
    m = re.match(r'^C(sy|he)rk(3m)?Ex$', n)
    if m:
        herm = m.group(1) == 'he'
        al = 'vgre_blas::cd(*alpha, 0)' if herm else 'vgre_blas::cd(alpha->x, alpha->y)'
        be = 'vgre_blas::cd(*beta, 0)' if herm else 'vgre_blas::cd(beta->x, beta->y)'
        return ret('vgre_blas::syrkEx(%s, uplo, trans, n, k, %s, A, Atype, lda, %s, C, Ctype, ldc)'
                   % ('true' if herm else 'false', al, be))
    m = re.match(r'^Hgemm(Batched|StridedBatched)?$', n)
    if m:
        if not m.group(1):
            return ret('vgre_blas::gemmEx(transa, transb, m, n, k, alpha, A, vgre_blas::R_16F, lda, B, vgre_blas::R_16F, ldb, beta, C, vgre_blas::R_16F, ldc, vgre_blas::C16F)')
        if m.group(1) == 'Batched':
            a, b, c = 'Aarray[i]', 'Barray[i]', 'Carray[i]'
        else:
            a, b, c = 'A + i * strideA', 'B + i * strideB', 'C + i * strideC'
        return ('if (batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;\n'
                'for (int64_t i = 0; i < batchCount; ++i) {\n'
                '    int s = vgre_blas::gemmEx(transa, transb, m, n, k, alpha, %s, vgre_blas::R_16F, lda, %s, vgre_blas::R_16F, ldb, beta, %s, vgre_blas::R_16F, ldc, vgre_blas::C16F);\n'
                '    if (s) return static_cast<cublasStatus_t>(s);\n}\nreturn CUBLAS_STATUS_SUCCESS;' % (a, b, c))
    ex = {
        'AxpyEx': 'vgre_blas::axpyEx(n, alpha, alphaType, x, xType, incx, y, yType, incy)',
        'DotEx': 'vgre_blas::dotEx(n, x, xType, incx, y, yType, incy, result, resultType, false)',
        'DotcEx': 'vgre_blas::dotEx(n, x, xType, incx, y, yType, incy, result, resultType, true)',
        'Nrm2Ex': 'vgre_blas::nrm2Ex(n, x, xType, incx, result, resultType)',
        'AsumEx': 'vgre_blas::asumEx(n, x, xType, incx, result, resultType)',
        'ScalEx': 'vgre_blas::scalEx(n, alpha, alphaType, x, xType, incx)',
        'IamaxEx': 'vgre_blas::iamaxEx(n, x, xType, incx, result, false)',
        'IaminEx': 'vgre_blas::iamaxEx(n, x, xType, incx, result, true)',
        'CopyEx': 'vgre_blas::copyEx(n, x, xType, incx, y, yType, incy)',
        'SwapEx': 'vgre_blas::swapEx(n, x, xType, incx, y, yType, incy)',
        'RotEx': 'vgre_blas::rotEx(n, x, xType, incx, y, yType, incy, c, s, csType)',
        'RotgEx': 'vgre_blas::rotgEx(a, b, abType, c, s, csType)',
        'RotmEx': 'vgre_blas::rotmEx(n, x, xType, incx, y, yType, incy, param, paramType)',
        'RotmgEx': 'vgre_blas::rotmgEx(d1, d1Type, d2, d2Type, x1, x1Type, y1, y1Type, param, paramType)',
    }
    if n in ex:
        for et in ('executiontype', 'executionType'):
            if et in p:
                return '(void)%s;\n' % et + ret(ex[n])
        return ret(ex[n])

    # ── helpers / state ──
    if n in ('SetVector', 'GetVector', 'SetVectorAsync', 'GetVectorAsync'):
        pre = '(void)stream;\n' if 'stream' in p else ''
        ptrs = [q for q, t in sig['params'] if is_ptr(t)]
        src, dst, si, di = ptrs[0], ptrs[1], 'incx', 'incy'
        return pre + ('if (n < 0 || elemSize <= 0 || %s <= 0 || %s <= 0) return CUBLAS_STATUS_INVALID_VALUE;\n'
                      'for (int64_t i = 0; i < n; ++i)\n'
                      '    std::memcpy(static_cast<char*>(%s) + i * %s * elemSize, static_cast<const char*>(%s) + i * %s * elemSize, elemSize);\n'
                      'return CUBLAS_STATUS_SUCCESS;' % (si, di, dst, di, src, si))
    if n in ('SetMatrix', 'GetMatrix', 'SetMatrixAsync', 'GetMatrixAsync'):
        pre = '(void)stream;\n' if 'stream' in p else ''
        return pre + ('if (rows < 0 || cols < 0 || elemSize <= 0 || lda <= 0 || ldb <= 0) return CUBLAS_STATUS_INVALID_VALUE;\n'
                      'if (rows > 0 && (lda < rows || ldb < rows)) return CUBLAS_STATUS_INVALID_VALUE;\n'
                      'for (int64_t j = 0; j < cols; ++j)\n'
                      '    std::memcpy(static_cast<char*>(B) + j * ldb * elemSize, static_cast<const char*>(A) + j * lda * elemSize,\n'
                      '                static_cast<size_t>(rows) * elemSize);\n'
                      'return CUBLAS_STATUS_SUCCESS;')
    if n == 'GetStatusName':
        return 'return statusName(status);'
    if n == 'GetStatusString':
        return 'return statusString(status);'
    if n == 'GetProperty':
        return ('if (!value) return CUBLAS_STATUS_INVALID_VALUE;\n'
                'switch (type) { case 0: *value = 13; break; case 1: *value = 1; break; case 2: *value = 0; break;\n'
                'default: return CUBLAS_STATUS_INVALID_VALUE; }\nreturn CUBLAS_STATUS_SUCCESS;')
    if n == 'GetCudartVersion':
        return 'return 13000;'
    if n == 'Xerbla':
        return 'std::fprintf(stderr, " ** On entry to %s parameter number %d had an illegal value\\n", srName ? srName : "?", info);'
    if n in ('SetPointerMode', 'GetPointerMode'):
        return 'return %s(handle, mode);' % ('cublasSetPointerMode' if n.startswith('Set') else 'cublasGetPointerMode')
    if n == 'SetSmCountTarget':
        return ('if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;\n'
                'if (smCountTarget < 0) return CUBLAS_STATUS_INVALID_VALUE;\n'
                'static_cast<cublasContext*>(handle)->smCountTarget = smCountTarget;\nreturn CUBLAS_STATUS_SUCCESS;')
    if n == 'GetSmCountTarget':
        return ('if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;\n'
                'if (!smCountTarget) return CUBLAS_STATUS_INVALID_VALUE;\n'
                '*smCountTarget = static_cast<cublasContext*>(handle)->smCountTarget;\nreturn CUBLAS_STATUS_SUCCESS;')
    m = re.match(r'^(Set|Get)(EmulationStrategy|EmulationSpecialValuesSupport|FixedPointEmulationMantissaControl|'
                 r'FixedPointEmulationMaxMantissaBitCount|FixedPointEmulationMantissaBitOffset|'
                 r'FixedPointEmulationMantissaBitCountPointer)$', n)
    if m:
        field = m.group(2)[0].lower() + m.group(2)[1:]
        arg = [x for x in pnames(sig) if x != 'handle'][0]
        if m.group(1) == 'Set':
            return ('if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;\n'
                    'static_cast<cublasContext*>(handle)->%s = %s;\nreturn CUBLAS_STATUS_SUCCESS;' % (field, arg))
        return ('if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;\n'
                'if (!%s) return CUBLAS_STATUS_INVALID_VALUE;\n'
                '*%s = static_cast<cublasContext*>(handle)->%s;\nreturn CUBLAS_STATUS_SUCCESS;' % (arg, arg, field))
    if n == 'Uint8gemmBias':
        # deprecated and undocumented in current cuBLAS; its formula is not specified
        return ''.join('(void)%s;\n' % q for q in pnames(sig) if q != 'handle') + 'return CUBLAS_STATUS_NOT_SUPPORTED;'
    if n in ('Sgemm', 'Dgemm') and is64:
        e = 'float' if n == 'Sgemm' else 'double'
        return ret('vgre_blas::gemm<%s>(transa, transb, m, n, k, *alpha, A, lda, B, ldb, *beta, C, ldc)' % e)
    return None



# VGRE extensions (not in NVIDIA's cuBLAS): batched forms of single-matrix calls, each
# running the NVIDIA call per matrix. Names and signatures predate this generator.
CT = {'S': 'float', 'D': 'double', 'C': 'cuComplex', 'Z': 'cuDoubleComplex'}
RT = {'S': 'float', 'D': 'double', 'C': 'float', 'Z': 'double'}


def extras():
    out = {}

    def add(name, params, base, args):
        out[name] = ({'ret': 'cublasStatus_t', 'params': [['handle', 'cublasHandle_t']] + params + [['batchCount', 'int']]},
                     base, args)
    for t in 'SDCZ':
        T = CT[t]
        tri = [['side', 'cublasSideMode_t'], ['uplo', 'cublasFillMode_t'], ['trans', 'cublasOperation_t'],
               ['diag', 'cublasDiagType_t'], ['m', 'int'], ['n', 'int'], ['alpha', 'const %s *' % T]]
        add('cublas%strsmStridedBatched' % t,
            tri + [['A', 'const %s *' % T], ['lda', 'int'], ['strideA', 'long long'], ['B', '%s *' % T], ['ldb', 'int'],
                   ['strideB', 'long long']],
            'cublas%strsm_v2' % t, 'side, uplo, trans, diag, m, n, alpha, A + i * strideA, lda, B + i * strideB, ldb')
        add('cublas%strmmBatched' % t,
            tri + [['A', 'const %s *const *' % T], ['lda', 'int'], ['B', 'const %s *const *' % T], ['ldb', 'int'],
                   ['C', '%s *const *' % T], ['ldc', 'int']],
            'cublas%strmm_v2' % t, 'side, uplo, trans, diag, m, n, alpha, A[i], lda, B[i], ldb, C[i], ldc')
        add('cublas%strmmStridedBatched' % t,
            tri + [['A', 'const %s *' % T], ['lda', 'int'], ['strideA', 'long long'], ['B', 'const %s *' % T], ['ldb', 'int'],
                   ['strideB', 'long long'], ['C', '%s *' % T], ['ldc', 'int'], ['strideC', 'long long']],
            'cublas%strmm_v2' % t,
            'side, uplo, trans, diag, m, n, alpha, A + i * strideA, lda, B + i * strideB, ldb, C + i * strideC, ldc')
        tv = [['uplo', 'cublasFillMode_t'], ['trans', 'cublasOperation_t'], ['diag', 'cublasDiagType_t'], ['n', 'int']]
        add('cublas%strsvBatched' % t,
            tv + [['Aarray', 'const %s *const *' % T], ['lda', 'int'], ['xarray', '%s *const *' % T], ['incx', 'int']],
            'cublas%strsv_v2' % t, 'uplo, trans, diag, n, Aarray[i], lda, xarray[i], incx')
        add('cublas%strsvStridedBatched' % t,
            tv + [['A', 'const %s *' % T], ['lda', 'int'], ['strideA', 'long long'], ['x', '%s *' % T], ['incx', 'int'],
                  ['strideX', 'long long']],
            'cublas%strsv_v2' % t, 'uplo, trans, diag, n, A + i * strideA, lda, x + i * strideX, incx')
        sk = [['uplo', 'cublasFillMode_t'], ['trans', 'cublasOperation_t'], ['n', 'int'], ['k', 'int']]
        add('cublas%ssyrkBatched' % t,
            sk + [['alpha', 'const %s *' % T], ['A', 'const %s *const *' % T], ['lda', 'int'], ['beta', 'const %s *' % T],
                  ['C', '%s *const *' % T], ['ldc', 'int']],
            'cublas%ssyrk_v2' % t, 'uplo, trans, n, k, alpha, A[i], lda, beta, C[i], ldc')
        add('cublas%ssyr2kBatched' % t,
            sk + [['alpha', 'const %s *' % T], ['A', 'const %s *const *' % T], ['lda', 'int'], ['B', 'const %s *const *' % T],
                  ['ldb', 'int'], ['beta', 'const %s *' % T], ['C', '%s *const *' % T], ['ldc', 'int']],
            'cublas%ssyr2k_v2' % t, 'uplo, trans, n, k, alpha, A[i], lda, B[i], ldb, beta, C[i], ldc')
        sm = [['side', 'cublasSideMode_t'], ['uplo', 'cublasFillMode_t'], ['m', 'int'], ['n', 'int'],
              ['alpha', 'const %s *' % T]]
        for kind in (['sy', 'he'] if t in 'CZ' else ['sy']):
            add('cublas%s%smmBatched' % (t, kind),
                sm + [['Aarray', 'const %s *const *' % T], ['lda', 'int'], ['Barray', 'const %s *const *' % T], ['ldb', 'int'],
                      ['beta', 'const %s *' % T], ['Carray', '%s *const *' % T], ['ldc', 'int']],
                'cublas%s%smm_v2' % (t, kind), 'side, uplo, m, n, alpha, Aarray[i], lda, Barray[i], ldb, beta, Carray[i], ldc')
        if t in 'CZ':
            R = RT[t]
            add('cublas%sHerkBatched' % t,
                sk + [['alpha', 'const %s *' % R], ['Aarray', 'const %s *const *' % T], ['lda', 'int'], ['beta', 'const %s *' % R],
                      ['Carray', '%s *const *' % T], ['ldc', 'int']],
                'cublas%sherk_v2' % t, 'uplo, trans, n, k, alpha, Aarray[i], lda, beta, Carray[i], ldc')
            add('cublas%sHer2kBatched' % t,
                sk + [['alpha', 'const %s *' % T], ['Aarray', 'const %s *const *' % T], ['lda', 'int'],
                      ['Barray', 'const %s *const *' % T], ['ldb', 'int'], ['beta', 'const %s *' % R],
                      ['Carray', '%s *const *' % T], ['ldc', 'int']],
                'cublas%sher2k_v2' % t, 'uplo, trans, n, k, alpha, Aarray[i], lda, Barray[i], ldb, beta, Carray[i], ldc')
    return out


OPTIONAL_PTRS = {'P', 'devIpiv', 'devInfoArray', 'srName', 'logFileName', 'stream'}
SIZE_PARAMS = ('n', 'm', 'rows', 'cols', 'batchCount', 'batchSize', 'group_count')


def null_check(name, sig):
    """Required pointer arguments that are NULL while the call has work: INVALID_VALUE
    (on a GPU the kernel would fault; here the host would crash)."""
    if name == 'cublasUint8gemmBias':
        return ''
    req = [q for q, t in sig['params'] if is_ptr(t) and q not in OPTIONAL_PTRS]
    if re.match(r'^cublas[SDCZ]geam(_64)?$', name):
        req = ['alpha', 'beta', 'C']   # A (B) may be NULL when alpha (beta) is 0: vgre_blas::geam checks
    if not req:
        return ''
    sizes = [q for q, _ in sig['params'] if q in SIZE_PARAMS]
    names = pnames(sig)
    # with k == 0 nothing of A or B is read (gemm, syrk, ...): they may be NULL
    inner = [q for q in req if q in ('A', 'B', 'Aarray', 'Barray')] if 'k' in names else []
    if inner and sizes:
        outer = [q for q in req if q not in inner]
        cs = ' && '.join('%s > 0' % q for q in sizes)
        parts = []
        if outer:
            parts.append('(%s && (%s))' % (cs, ' || '.join('!%s' % q for q in outer)))
        parts.append('(%s && k > 0 && (%s))' % (cs, ' || '.join('!%s' % q for q in inner)))
        return 'if (%s) return CUBLAS_STATUS_INVALID_VALUE;' % ' || '.join(parts)
    cond = ' || '.join('!%s' % q for q in req)
    if sizes:
        return 'if (%s && (%s)) return CUBLAS_STATUS_INVALID_VALUE;' % (' && '.join('%s > 0' % q for q in sizes), cond)
    return 'if (%s) return CUBLAS_STATUS_INVALID_VALUE;' % cond


def extra_body(base, args):
    return ('if (batchCount < 0) return CUBLAS_STATUS_INVALID_VALUE;\n'
            'for (int i = 0; i < batchCount; ++i) {\n'
            '    cublasStatus_t s = %s(handle, %s);\n'
            '    if (s != CUBLAS_STATUS_SUCCESS) return s;\n}\nreturn CUBLAS_STATUS_SUCCESS;' % (base, args))



HEADER = os.path.join(REPO, 'include', 'vgre', 'api', 'cublas_shim.h')
HEADER_PRELUDE = r"""// GENERATED by tools/gen_cublas_api.py: VGRE's cuBLAS, declared with the types and values of
// NVIDIA's cublas_api.h (13.1) so that code written for cublas_v2.h compiles against it. Every
// function here is exported by libvgre (src/api/cublas). The last block lists VGRE extensions.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef VGRE_CUBLAS_STATUS_DEFINED
#define VGRE_CUBLAS_STATUS_DEFINED
typedef enum {
    CUBLAS_STATUS_SUCCESS = 0, CUBLAS_STATUS_NOT_INITIALIZED = 1, CUBLAS_STATUS_ALLOC_FAILED = 3,
    CUBLAS_STATUS_INVALID_VALUE = 7, CUBLAS_STATUS_ARCH_MISMATCH = 8, CUBLAS_STATUS_MAPPING_ERROR = 11,
    CUBLAS_STATUS_EXECUTION_FAILED = 13, CUBLAS_STATUS_INTERNAL_ERROR = 14, CUBLAS_STATUS_NOT_SUPPORTED = 15,
    CUBLAS_STATUS_LICENSE_ERROR = 16
} cublasStatus_t;
#endif

#define CUBLAS_VER_MAJOR 13
#define CUBLAS_VER_MINOR 1
#define CUBLAS_VER_PATCH 0
#define CUBLAS_VERSION (CUBLAS_VER_MAJOR * 10000 + CUBLAS_VER_MINOR * 100 + CUBLAS_VER_PATCH)

struct cublasContext;
typedef struct cublasContext* cublasHandle_t;

typedef enum { CUBLAS_FILL_MODE_LOWER = 0, CUBLAS_FILL_MODE_UPPER = 1, CUBLAS_FILL_MODE_FULL = 2 } cublasFillMode_t;
typedef enum { CUBLAS_DIAG_NON_UNIT = 0, CUBLAS_DIAG_UNIT = 1 } cublasDiagType_t;
typedef enum { CUBLAS_SIDE_LEFT = 0, CUBLAS_SIDE_RIGHT = 1 } cublasSideMode_t;
typedef enum { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1, CUBLAS_OP_C = 2, CUBLAS_OP_HERMITAN = 2, CUBLAS_OP_CONJG = 3 } cublasOperation_t;
typedef enum { CUBLAS_POINTER_MODE_HOST = 0, CUBLAS_POINTER_MODE_DEVICE = 1 } cublasPointerMode_t;
typedef enum { CUBLAS_ATOMICS_NOT_ALLOWED = 0, CUBLAS_ATOMICS_ALLOWED = 1 } cublasAtomicsMode_t;
typedef enum {
    CUBLAS_GEMM_DFALT = -1, CUBLAS_GEMM_DEFAULT = -1, CUBLAS_GEMM_ALGO0 = 0, CUBLAS_GEMM_ALGO23 = 23,
    CUBLAS_GEMM_DEFAULT_TENSOR_OP = 99, CUBLAS_GEMM_DFALT_TENSOR_OP = 99, CUBLAS_GEMM_ALGO0_TENSOR_OP = 100,
    CUBLAS_GEMM_ALGO15_TENSOR_OP = 115, CUBLAS_GEMM_AUTOTUNE = 999
} cublasGemmAlgo_t;
typedef enum {
    CUBLAS_DEFAULT_MATH = 0, CUBLAS_TENSOR_OP_MATH = 1, CUBLAS_PEDANTIC_MATH = 2, CUBLAS_TF32_TENSOR_OP_MATH = 3,
    CUBLAS_FP32_EMULATED_BF16X9_MATH = 4, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH = 8,
    CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION = 16
} cublasMath_t;
typedef enum {
    CUBLAS_COMPUTE_16F = 64, CUBLAS_COMPUTE_16F_PEDANTIC = 65, CUBLAS_COMPUTE_32F = 68,
    CUBLAS_COMPUTE_32F_PEDANTIC = 69, CUBLAS_COMPUTE_32F_FAST_16F = 74, CUBLAS_COMPUTE_32F_FAST_16BF = 75,
    CUBLAS_COMPUTE_32F_FAST_TF32 = 77, CUBLAS_COMPUTE_32F_EMULATED_16BFX9 = 78, CUBLAS_COMPUTE_64F = 70,
    CUBLAS_COMPUTE_64F_PEDANTIC = 71, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT = 79, CUBLAS_COMPUTE_32I = 72,
    CUBLAS_COMPUTE_32I_PEDANTIC = 73
} cublasComputeType_t;
typedef enum {
    CUBLAS_EMULATION_STRATEGY_DEFAULT = 0, CUBLAS_EMULATION_STRATEGY_PERFORMANT = 1, CUBLAS_EMULATION_STRATEGY_EAGER = 2
} cublasEmulationStrategy_t;

// library_types.h
#ifndef VGRE_CUDA_LIBRARY_TYPES_DEFINED
#define VGRE_CUDA_LIBRARY_TYPES_DEFINED
typedef enum cudaDataType_t {
    CUDA_R_16F = 2, CUDA_C_16F = 6, CUDA_R_16BF = 14, CUDA_C_16BF = 15, CUDA_R_32F = 0, CUDA_C_32F = 4,
    CUDA_R_64F = 1, CUDA_C_64F = 5, CUDA_R_4I = 16, CUDA_C_4I = 17, CUDA_R_4U = 18, CUDA_C_4U = 19,
    CUDA_R_8I = 3, CUDA_C_8I = 7, CUDA_R_8U = 8, CUDA_C_8U = 9, CUDA_R_16I = 20, CUDA_C_16I = 21,
    CUDA_R_16U = 22, CUDA_C_16U = 23, CUDA_R_32I = 10, CUDA_C_32I = 11, CUDA_R_32U = 12, CUDA_C_32U = 13,
    CUDA_R_64I = 24, CUDA_C_64I = 25, CUDA_R_64U = 26, CUDA_C_64U = 27, CUDA_R_8F_E4M3 = 28,
    CUDA_R_8F_UE4M3 = 28, CUDA_R_8F_E5M2 = 29, CUDA_R_8F_UE8M0 = 30, CUDA_R_6F_E2M3 = 31, CUDA_R_6F_E3M2 = 32,
    CUDA_R_4F_E2M1 = 33
} cudaDataType;
typedef enum libraryPropertyType_t { MAJOR_VERSION, MINOR_VERSION, PATCH_LEVEL } libraryPropertyType;
typedef enum cudaEmulationStrategy_t {
    CUDA_EMULATION_STRATEGY_DEFAULT = 0, CUDA_EMULATION_STRATEGY_PERFORMANT = 1, CUDA_EMULATION_STRATEGY_EAGER = 2
} cudaEmulationStrategy;
typedef enum cudaEmulationMantissaControl_t {
    CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC = 0, CUDA_EMULATION_MANTISSA_CONTROL_FIXED = 1
} cudaEmulationMantissaControl;
typedef enum cudaEmulationSpecialValuesSupport_t {
    CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_DEFAULT = 0xFFFF, CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_NONE = 0,
    CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_INFINITY = 1, CUDA_EMULATION_SPECIAL_VALUES_SUPPORT_NAN = 2
} cudaEmulationSpecialValuesSupport;
#endif
typedef cudaDataType cudaDataType_t;

#ifndef VGRE_CU_COMPLEX_DEFINED
#define VGRE_CU_COMPLEX_DEFINED
#if defined(__cplusplus)
#define VGRE_CUBLAS_ALIGN(n) alignas(n)
#else
#define VGRE_CUBLAS_ALIGN(n) _Alignas(n)
#endif
// CUDA's float2 / double2 layout (8- / 16-byte aligned)
typedef struct { VGRE_CUBLAS_ALIGN(8) float x; float y; } cuFloatComplex;
typedef struct { VGRE_CUBLAS_ALIGN(16) double x; double y; } cuDoubleComplex;
typedef cuFloatComplex cuComplex;
#endif
#if !defined(__CUDA_FP16_H__) && !defined(VGRE_HALF_TYPES_DEFINED)
#define VGRE_HALF_TYPES_DEFINED
typedef struct { unsigned short __x; } __half;
typedef struct { unsigned short __x; } __nv_bfloat16;
#endif
#ifndef VGRE_CUDA_STREAM_DEFINED
#define VGRE_CUDA_STREAM_DEFINED
typedef struct CUstream_st* cudaStream_t;
#endif

typedef void (*cublasLogCallback)(const char* msg);

"""

# ── the legacy API (cublas.h): one implicit context, character options, errors read back
# with cublasGetError; each call forwards to its _v2 form ────────────────────────────────
LEGACY = json.load(open(os.path.join(REPO, 'tools', 'cublas_legacy_signatures.json')))
LEGACY_PRELUDE = r"""
// ── legacy cuBLAS (cublas.h) ─────────────────────────────────────────────────────────
namespace {
std::mutex g_legacyMutex;
std::atomic<cublasHandle_t> g_legacy{nullptr};
std::atomic<int> g_legacyError{CUBLAS_STATUS_SUCCESS};
inline void legacyStatus(int s) { if (s != CUBLAS_STATUS_SUCCESS) g_legacyError = s; }
// the context of cublasInit, or nullptr (recording CUBLAS_STATUS_NOT_INITIALIZED)
inline cublasHandle_t legacy() {
    cublasHandle_t h = g_legacy.load();
    if (!h) g_legacyError = CUBLAS_STATUS_NOT_INITIALIZED;
    return h;
}
// 'N' / 'T' / 'C', 'U' / 'L', 'N' / 'U', 'L' / 'R' (either case); -1 for anything else
inline int legacyOp(char c) { c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); return c == 'n' ? 0 : c == 't' ? 1 : c == 'c' ? 2 : -1; }
inline int legacyFill(char c) { c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); return c == 'l' ? 0 : c == 'u' ? 1 : -1; }
inline int legacyDiag(char c) { c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); return c == 'n' ? 0 : c == 'u' ? 1 : -1; }
inline int legacySide(char c) { c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); return c == 'l' ? 0 : c == 'r' ? 1 : -1; }
}  // namespace

cublasStatus_t cublasInit(void) {
  VGRE_HOST_ARGS();
    std::lock_guard<std::mutex> lk(g_legacyMutex);
    if (g_legacy.load()) return CUBLAS_STATUS_SUCCESS;
    cublasHandle_t h = nullptr;
    const cublasStatus_t s = cublasCreate_v2(&h);
    if (s == CUBLAS_STATUS_SUCCESS) g_legacy = h;
    return s;
}
cublasStatus_t cublasShutdown(void) {
  VGRE_HOST_ARGS();
    std::lock_guard<std::mutex> lk(g_legacyMutex);
    cublasHandle_t h = g_legacy.exchange(nullptr);
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    return cublasDestroy_v2(h);
}
cublasStatus_t cublasGetError(void) {
  VGRE_HOST_ARGS();
    return static_cast<cublasStatus_t>(g_legacyError.exchange(CUBLAS_STATUS_SUCCESS));
}
cublasStatus_t cublasGetVersion(int* version) {
  VGRE_HOST_ARGS(version);
    if (!version) return CUBLAS_STATUS_INVALID_VALUE;
    *version = 130100;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasSetKernelStream(cudaStream_t stream) {
  VGRE_HOST_ACCESS();
    cublasHandle_t h = g_legacy.load();
    if (!h) return CUBLAS_STATUS_NOT_INITIALIZED;
    return cublasSetStream_v2(h, stream);
}
// device memory, as cudaMalloc / cudaFree
cublasStatus_t cublasAlloc(int n, int elemSize, void** devicePtr) {
  VGRE_HOST_ACCESS();
    if (!g_legacy.load()) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (n <= 0 || elemSize <= 0 || !devicePtr) return CUBLAS_STATUS_INVALID_VALUE;
    *devicePtr = nullptr;
    if (vgre::api::CUDAInterceptor::instance().malloc(devicePtr, static_cast<size_t>(n) * static_cast<size_t>(elemSize)) !=
            vgre::api::cudaSuccess || !*devicePtr)
        return CUBLAS_STATUS_ALLOC_FAILED;
    return CUBLAS_STATUS_SUCCESS;
}
cublasStatus_t cublasFree(void* devicePtr) {
  VGRE_HOST_ACCESS();
    if (!g_legacy.load()) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (!devicePtr) return CUBLAS_STATUS_SUCCESS;
    return vgre::api::CUDAInterceptor::instance().free(devicePtr) == vgre::api::cudaSuccess ? CUBLAS_STATUS_SUCCESS
                                                                                            : CUBLAS_STATUS_INTERNAL_ERROR;
}
"""
LEGACY_HANDWRITTEN = {'cublasInit', 'cublasShutdown', 'cublasGetError', 'cublasGetVersion', 'cublasSetKernelStream',
                      'cublasAlloc', 'cublasFree'}
CHAR_KIND = {'trans': 'legacyOp', 'transa': 'legacyOp', 'transb': 'legacyOp', 'uplo': 'legacyFill',
             'diag': 'legacyDiag', 'side': 'legacySide'}


def legacy_function(name, sig):
    v2 = name + '_v2' if name + '_v2' in SIGS else name
    assert v2 in SIGS, name
    v2p = [p for p in SIGS[v2]['params'] if p[0] != 'handle']
    lp = sig['params']
    pre, args = [], []
    for idx, (vn, vt) in enumerate(v2p):
        if idx < len(lp):
            ln, lt = lp[idx]
            if lt == 'char':
                pre.append('const int %s_ = %s(%s);' % (ln, CHAR_KIND[vn], ln))
                args.append(ln + '_')
            elif is_ptr(vt) and not is_ptr(lt):
                args.append('&' + ln)
            else:
                args.append(ln)
        elif vn == 'result':
            args.append('&r')
        elif vn in ('C', 'ldc'):   # trmm: in place
            args.append({'C': 'B', 'ldc': 'ldb'}[vn])
        else:
            raise SystemExit('legacy %s: unmatched %s' % (name, vn))
    ret = sig['ret']
    lines = ['%s %s(%s) {' % (ret, name, ', '.join('%s%s%s' % (t, '' if t.endswith('*') else ' ', n) for n, t in lp) or 'void')]
    ptrs = [n for n, t in lp if is_ptr(t)]
    lines.append('  VGRE_HOST_ARGS(%s);' % ', '.join(ptrs))
    zero = {'void': '', 'float': '0.f', 'double': '0.0', 'int': '0', 'cuComplex': 'cuComplex{0.f, 0.f}',
            'cuDoubleComplex': 'cuDoubleComplex{0.0, 0.0}'}[ret]
    rv = ('return %s;' % zero) if ret != 'void' else 'return;'
    lines.append('    cublasHandle_t h = legacy();')
    lines.append('    if (!h) %s' % rv)
    for ln, lt in lp:
        if lt == 'char':
            pass
    lines += ['    ' + p for p in pre]
    if pre:
        lines.append('    if (%s) { legacyStatus(CUBLAS_STATUS_INVALID_VALUE); %s }' %
                     (' || '.join('%s_ < 0' % ln for ln, lt in lp if lt == 'char'), rv))
    if ret != 'void':
        rtype = SIGS[v2]['params'][-1][1].replace('*', '').replace('const', '').strip()
        rtype = {'cuComplex': 'cuComplex', 'cuDoubleComplex': 'cuDoubleComplex'}.get(rtype, rtype)
        lines.append('    %s r{};' % rtype)
        lines.append('    legacyStatus(%s(h, %s));' % (v2, ', '.join(args)))
        lines.append('    return static_cast<%s>(r);' % ret if ret == 'int' else '    return r;')
    else:
        lines.append('    legacyStatus(%s(h, %s));' % (v2, ', '.join(args)))
    lines.append('}')
    return '\n'.join(lines) + '\n'


PRELUDE = r'''// GENERATED by tools/gen_cublas_api.py from NVIDIA's cublas_api.h signatures
// (tools/cublas_api_signatures.json). Do not edit; change the generator or blas_engine.h /
// cublas_ext.h. Every function takes NVIDIA's arguments and computes cuBLAS's definition
// (column-major, op(A), BLAS increments, beta == 0 not reading C).

#include "vgre/core/device_residency.h"
#include "cublas_internal.h"
#include "cublas_ext.h"
#include "vgre/api/cuda_interceptor.h"

#include <atomic>
#include <cctype>
#include <mutex>

#include <climits>
#include <cstdio>
#include <cstring>
#include <type_traits>

typedef void* cudaStream_t;
typedef uint16_t __half;
typedef uint16_t __nv_bfloat16;

void vgreCublasLog(const char* function);   // cublas_level3.cpp

extern "C" {
cublasStatus_t cublasSgemm_v2(cublasHandle_t, int, int, int, int, int, const float*, const float*, int, const float*,
                              int, const float*, float*, int);
cublasStatus_t cublasDgemm_v2(cublasHandle_t, int, int, int, int, int, const double*, const double*, int,
                              const double*, int, const double*, double*, int);
}

namespace {
template <class E, class P> inline const E* rc(const P* p) { return reinterpret_cast<const E*>(p); }
template <class E, class P> inline E* rw(P* p) { return reinterpret_cast<E*>(p); }
template <class E, class P> inline E sv(const P* p) { return *reinterpret_cast<const E*>(p); }
// element `i` of typed data, as a pointer
inline const void* elemAt(const void* p, int t, long long i) {
    const long long sz = t == 1 || t == 5 || t == 4 ? 8 : (t == 2 || t == 14 || t == 6 || t == 15 ? 2 : (t == 3 || t == 8 ? 1 : 4));
    const long long mult = vgre_blas::dtComplex(t) ? (t == 5 ? 2 : (t == 4 ? 1 : 2)) : 1;
    return static_cast<const char*>(p) + i * sz * mult;
}
// float / double GEMM on the blocked kernels of cublasSgemm_v2 / cublasDgemm_v2 when the sizes
// fit their int arguments
inline bool fitsInt(long long v) { return v >= INT_MIN && v <= INT_MAX; }
template <class T>
int gemmSD(cublasHandle_t h, int ta, int tb, long long m, long long n, long long k, const T* alpha, const T* A,
           long long lda, const T* B, long long ldb, const T* beta, T* C, long long ldc) {
    if (fitsInt(m) && fitsInt(n) && fitsInt(k) && fitsInt(lda) && fitsInt(ldb) && fitsInt(ldc)) {
        if constexpr (std::is_same<T, float>::value)
            return cublasSgemm_v2(h, ta, tb, int(m), int(n), int(k), alpha, A, int(lda), B, int(ldb), beta, C, int(ldc));
        else
            return cublasDgemm_v2(h, ta, tb, int(m), int(n), int(k), alpha, A, int(lda), B, int(ldb), beta, C, int(ldc));
    }
    if (!alpha || !beta) return CUBLAS_STATUS_INVALID_VALUE;
    return vgre_blas::gemm<T>(ta, tb, m, n, k, *alpha, A, lda, B, ldb, *beta, C, ldc);
}
// cublasGemmEx and its batched forms: all-float (all-double) data with a float (double) compute
// type on the same kernels, anything else through vgre_blas::gemmEx
int gemmExFast(cublasHandle_t h, int ta, int tb, long long m, long long n, long long k, const void* alpha,
               const void* A, int At, long long lda, const void* B, int Bt, long long ldb, const void* beta,
               void* C, int Ct, long long ldc, int compute) {
    const char kind = vgre_blas::computeKind(compute);
    if (At == vgre_blas::R_32F && Bt == vgre_blas::R_32F && Ct == vgre_blas::R_32F && kind == 'f')
        return gemmSD<float>(h, ta, tb, m, n, k, static_cast<const float*>(alpha), static_cast<const float*>(A), lda,
                             static_cast<const float*>(B), ldb, static_cast<const float*>(beta), static_cast<float*>(C), ldc);
    if (At == vgre_blas::R_64F && Bt == vgre_blas::R_64F && Ct == vgre_blas::R_64F && kind == 'd')
        return gemmSD<double>(h, ta, tb, m, n, k, static_cast<const double*>(alpha), static_cast<const double*>(A), lda,
                              static_cast<const double*>(B), ldb, static_cast<const double*>(beta), static_cast<double*>(C), ldc);
    return vgre_blas::gemmEx(ta, tb, m, n, k, alpha, A, At, lda, B, Bt, ldb, beta, C, Ct, ldc, compute);
}
inline void* elemAt(void* p, int t, long long i) { return const_cast<void*>(elemAt(static_cast<const void*>(p), t, i)); }
const char* statusName(int s) {
    switch (s) {
    case 0: return "CUBLAS_STATUS_SUCCESS";
    case 1: return "CUBLAS_STATUS_NOT_INITIALIZED";
    case 3: return "CUBLAS_STATUS_ALLOC_FAILED";
    case 7: return "CUBLAS_STATUS_INVALID_VALUE";
    case 8: return "CUBLAS_STATUS_ARCH_MISMATCH";
    case 11: return "CUBLAS_STATUS_MAPPING_ERROR";
    case 13: return "CUBLAS_STATUS_EXECUTION_FAILED";
    case 14: return "CUBLAS_STATUS_INTERNAL_ERROR";
    case 15: return "CUBLAS_STATUS_NOT_SUPPORTED";
    case 16: return "CUBLAS_STATUS_LICENSE_ERROR";
    default: return "CUBLAS_STATUS_UNKNOWN";
    }
}
const char* statusString(int s) {
    switch (s) {
    case 0: return "the operation completed successfully";
    case 1: return "the library was not initialized";
    case 3: return "the resource allocation failed";
    case 7: return "an invalid numeric value was used as an argument";
    case 8: return "an absent device architectural feature is required";
    case 11: return "an access to GPU memory space failed";
    case 13: return "the GPU program failed to execute";
    case 14: return "an internal operation failed";
    case 15: return "the functionality requested is not supported";
    case 16: return "an error was detected when checking the current licensing";
    default: return "an unknown internal error has occurred";
    }
}
}  // namespace

extern "C" {
cublasStatus_t cublasSetPointerMode(cublasHandle_t handle, int mode);
cublasStatus_t cublasGetPointerMode(cublasHandle_t handle, int* mode);
cublasStatus_t cublasCreate_v2(cublasHandle_t* handle);
cublasStatus_t cublasDestroy_v2(cublasHandle_t handle);
cublasStatus_t cublasSetStream_v2(cublasHandle_t handle, cudaStream_t streamId);
'''


def main():
    out = [PRELUDE]
    missing = []
    for name in sorted(SIGS):
        if name in KEEP:
            continue
        sig = SIGS[name]
        b = body(name, sig)
        if b is None:
            missing.append(name)
            continue
        h = hook(sig)
        handle = 'handle' in pnames(sig) and sig['ret'] == 'cublasStatus_t'
        lines = ['%s {' % decl(name, sig), '  ' + h]
        if handle and name not in ('cublasSetSmCountTarget', 'cublasGetSmCountTarget') and not re.match(
                r'cublas(Set|Get)(Emulation|FixedPoint)', name):
            lines.append('    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;')
        lines.append('    vgreCublasLog("%s");' % name)
        nc = null_check(name, sig)
        if nc:
            lines.append('    ' + nc)
        for ln in b.split('\n'):
            lines.append('    ' + ln)
        lines.append('}')
        out.append('\n'.join(lines) + '\n')
    for name, (sig, base, args) in sorted(extras().items()):
        assert name not in SIGS, name
        lines = ['%s {' % decl(name, sig), '  ' + hook(sig), '    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;']
        for ln in extra_body(base, args).split('\n'):
            lines.append('    ' + ln)
        lines.append('}')
        out.append('\n'.join(lines) + '\n')
    out.append(LEGACY_PRELUDE)
    for name in sorted(LEGACY):
        if name in LEGACY_HANDWRITTEN:
            continue
        sig = dict(LEGACY[name])
        if name in ('cublasCrotg', 'cublasZrotg'):   # cb by value: a local the _v2 call can take
            sig = {'ret': sig['ret'], 'params': sig['params']}
        out.append(legacy_function(name, sig))
    out.append('}  // extern "C"\n')
    open(OUT, 'w').write('\n'.join(out))
    # the header: NVIDIA's types in the declarations
    h = [HEADER_PRELUDE]
    for name in sorted(SIGS):
        h.append(hdecl(name, SIGS[name]) + ';')
    h.append('\n// the legacy API (cublas.h)')
    for name in sorted(LEGACY):
        h.append(hdecl(name, LEGACY[name]) + ';')
    h.append('\n// VGRE extensions (not in NVIDIA cuBLAS)')
    h.append('cublasStatus_t cublasCreate(cublasHandle_t* handle);')
    h.append('cublasStatus_t cublasDestroy(cublasHandle_t handle);')
    h.append('cublasStatus_t cublasGetWorkspaceSize(cublasHandle_t handle, size_t* workspaceSizeInBytes);')
    h.append('cublasStatus_t cublasSetPointerMode(cublasHandle_t handle, cublasPointerMode_t mode);')
    h.append('cublasStatus_t cublasGetPointerMode(cublasHandle_t handle, cublasPointerMode_t* mode);')
    for name, (sig, _, _) in sorted(extras().items()):
        h.append(hdecl(name, sig) + ';')
    h.append('\n#ifdef __cplusplus\n}  // extern "C"\n#endif\n')
    open(HEADER, 'w').write('\n'.join(h))
    if missing:
        print('not generated:', ' '.join(missing))
    print('wrote', OUT)


if __name__ == '__main__':
    main()
