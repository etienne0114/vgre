#!/usr/bin/env python3
"""Compare the library shims' exported functions with NVIDIA's headers.

usage: tools/check_library_abi.py <lib> [-v]
  lib: cudnn cublas cublas-legacy cublasLt cufft curand cusolver cusparse nccl cudart driver

Intercept mode runs binaries built against NVIDIA's headers, so each shim function must take
the arguments those headers pass. For every function the shim defines (clang's AST of each
source, flags from build_portable/compile_commands.json) and the header declares, this prints
argument-count, argument-class and return-class differences (classes: i32, i64, f32, f64,
ptr:<pointee class>, struct:<name>; opaque handles — pointers or 64-bit integers — match), and
`X_vN` symbols the header's macros call that the shim exports only as `X`. -v also lists the
functions on one side only.

The headers come from NVIDIA's pip wheels (nothing here ships them): set
VGRE_NV_INCLUDE to a colon-separated list of include directories holding cudnn.h, cuda.h,
cuda_runtime_api.h, cublas_v2.h, ... and their dependencies (crt/host_defines.h, nv/target),
e.g. the include/ directories of nvidia-cudnn-cu12, nvidia-cuda-runtime-cu12,
nvidia-cuda-nvcc-cu12, nvidia-cublas-cu12, ... (default: the wheels in the repo's .venv).
"""
import glob
import re
import json
import os
import shlex
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = glob.glob(REPO + '/.venv/lib/python3*/site-packages')
SITE = SITE[0] if SITE else ''
if os.environ.get('VGRE_NV_INCLUDE'):
    INC = ['-I' + p for p in os.environ['VGRE_NV_INCLUDE'].split(':') if p]
else:
    INC = ['-I' + SITE + '/nvidia/cudnn/include', '-I' + SITE + '/nvidia/cu13/include',
           '-I' + SITE + '/nvidia/nccl/include', '-I' + SITE + '/nvidia/cusparselt/include',
           '-I' + SITE + '/triton/backends/nvidia/include',
           '-I' + SITE + '/tensorflow/include/external/cuda_cccl/libcudacxx/include']
OUT = os.path.join(REPO, 'build_portable', 'abi_check')

LIBS = {
    'cudnn': (['cudnn.h'], 'cudnn', ['src/api/cudnn/*.cpp']),
    'cublas': (['cublas_v2.h'], 'cublas', ['src/api/cublas/*.cpp']),
    'cublas-legacy': (['cublas.h'], 'cublas', ['src/api/cublas/*.cpp']),   # the cublas.h API
    'cublasLt': (['cublasLt.h'], 'cublasLt', ['src/api/cublaslt/*.cpp', 'src/api/cublas/*.cpp']),
    'cufft': (['cufft.h', 'cufftXt.h'], 'cufft', ['src/api/cufft/*.cpp']),
    'curand': (['curand.h'], 'curand', ['src/api/curand/*.cpp']),
    'cusolver': (['cusolverDn.h', 'cusolverSp.h', 'cusolverRf.h', 'cusolverMg.h', 'cusolverSp_LOWLEVEL_PREVIEW.h'], 'cusolver', ['src/api/cusolver/*.cpp']),
    'cusparse': (['cusparse.h'], 'cusparse', ['src/api/cusparse/*.cpp']),
    'nccl': (['nccl.h'], 'nccl', ['src/api/nccl/*.cpp']),
    'cudart': (['cuda_runtime_api.h'], 'cuda', ['src/api/cudart/*.cpp', 'src/api/*.cpp']),
    'driver': (['cuda.h'], 'cu', ['src/api/cuda_driver/*.cpp', 'src/api/cudart/*.cpp', 'src/api/*.cpp']),
}


def load(txt):
    dec = json.JSONDecoder()
    i, out = 0, []
    while i < len(txt):
        while i < len(txt) and txt[i] in ' \n\r\t':
            i += 1
        if i >= len(txt):
            break
        o, j = dec.raw_decode(txt, i)
        i = j
        out.append(o)
    return out


def walk(o):
    yield o
    for c in o.get('inner', []) or []:
        yield from walk(c)


class Types:
    def __init__(self):
        self.typedefs = {}

    def add(self, objs):
        for root in objs:
            for o in walk(root):
                if o.get('kind') in ('TypedefDecl', 'TypeAliasDecl'):
                    t = o['type']
                    self.typedefs[o['name']] = t.get('desugaredQualType', t.get('qualType'))

    def resolve(self, t, depth=0):
        t = re.sub(r'\b(const|volatile)\b', '', t)
        t = re.sub(r'\s+', ' ', t).replace(' *', '*').replace('* ', '*').strip()
        if depth > 20:
            return t
        if t in self.typedefs and self.typedefs[t] != t:
            return self.resolve(self.typedefs[t], depth + 1)
        return t

    def cls(self, ty, enums):
        t = self.resolve(ty.get('desugaredQualType', ty.get('qualType')))
        return self.cls_str(t, enums)

    def cls_str(self, t, enums):
        t = re.sub(r'\b(const|volatile)\b', '', t)
        t = re.sub(r'\s+', ' ', t).replace(' *', '*').replace('* ', '*').strip()
        if t.endswith('*') or t.endswith(']') or '(*)' in t:
            if '(*)' in t:
                return 'ptr:fn'
            base = t[:t.rfind('*')] if t.endswith('*') else t[:t.find('[')]
            base = self.resolve(base.strip())
            inner = self.cls_str(base, enums) if base not in ('void', 'struct', '') else '*'
            if inner.startswith('ptr'):
                inner = 'ptr'
            elif inner.startswith('struct') or inner == 'void':
                inner = '*'
            return 'ptr:' + inner
        t = self.resolve(t)
        if t.startswith('enum ') or t in enums:
            return 'i32'
        if t in ('double',):
            return 'f64'
        if t in ('float',):
            return 'f32'
        if t in ('unsigned long', 'long', 'long long', 'unsigned long long', 'size_t', 'int64_t', 'uint64_t',
                 'unsigned long int', 'long int', 'ssize_t'):
            return 'i64'
        if t in ('int', 'unsigned int', 'unsigned', 'int32_t', 'uint32_t', 'short', 'unsigned short', 'char',
                 'unsigned char', 'signed char', 'bool', '_Bool', 'int16_t', 'uint16_t', 'int8_t', 'uint8_t'):
            return 'i32'
        if t == 'void':
            return 'void'
        t = t.replace('struct ', '')
        # cuComplex.h's complex types are CUDA's float2 / double2 (VGRE's have the same size and alignment)
        return 'struct:' + {'cuComplex': 'float2', 'cuFloatComplex': 'float2', 'cuDoubleComplex': 'double2'}.get(t, t)


def enums_of(objs):
    out = set()
    for root in objs:
        for o in walk(root):
            if o.get('kind') == 'EnumDecl' and o.get('name'):
                out.add(o['name'])
            if o.get('kind') == 'TypedefDecl':
                q = o['type'].get('qualType', '')
                if q.startswith('enum '):
                    out.add(o['name'])
    return out


def funcs(objs, types, enums, defs_only, prefix):
    out = {}
    for root in objs:
        for o in walk(root):
            if o.get('kind') != 'FunctionDecl' or not o.get('name', '').startswith(prefix):
                continue
            if defs_only:
                if not any(c.get('kind') == 'CompoundStmt' for c in o.get('inner', []) or []):
                    continue
                if o.get('storageClass') == 'static':
                    continue
            params = [c for c in o.get('inner', []) or [] if c.get('kind') == 'ParmVarDecl']
            ret = o['type']['qualType'].split('(')[0].strip()
            sig = ([types.cls(p['type'], enums) for p in params], types.cls_str(types.resolve(ret), enums),
                   [p.get('name', '') for p in params], o.get('loc', {}).get('file', ''),
                   o.get('loc', {}).get('line', 0), o['type']['qualType'])
            if o['name'] in out and defs_only:
                continue
            out[o['name']] = sig
    return out


def dump(src_file, flags):
    cache = os.path.join(OUT, 'cache', src_file.replace('/', '_') + '.json')
    if os.path.exists(cache) and os.path.getmtime(cache) > max(os.path.getmtime(src_file), HDR_MTIME):
        return open(cache).read()
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    txt = _dump(src_file, flags)
    open(cache, 'w').write(txt)
    return txt


HDR_MTIME = max([0] + [os.path.getmtime(p) for p in glob.glob(REPO + '/src/api/*/*.h')])


def _dump(src_file, flags):
    r = subprocess.run(['clang++'] + flags + ['-fsyntax-only', '-Xclang', '-ast-dump=json',
                        '-Xclang', '-ast-dump-filter=', src_file],
                       capture_output=True, text=True)
    return r.stdout


def main():
    lib = sys.argv[1]
    headers, prefix, globs = LIBS[lib]
    os.makedirs(OUT, exist_ok=True)
    tu = os.path.join(OUT, 'nvidia_%s.cpp' % lib)
    with open(tu, 'w') as f:
        for h in headers:
            f.write('#include <%s>\n' % h)
    r = subprocess.run(['clang++', '-std=c++17', '-fsyntax-only'] + INC + ['-Xclang', '-ast-dump=json', tu],
                       capture_output=True, text=True)
    if r.returncode:
        print(r.stderr[:3000])
        sys.exit(1)
    real_objs = load(r.stdout)
    rt = Types()
    rt.add(real_objs)
    renums = enums_of(real_objs)
    real = funcs(real_objs, rt, renums, False, prefix)

    db = json.load(open(REPO + '/build_portable/compile_commands.json'))
    flags_of = {}
    for e in db:
        args = e.get('arguments') or shlex.split(e['command'])
        fl = [a for a in args[1:] if a.startswith(('-I', '-D', '-std', '-isystem', '-f', '-W'))
              and not a.startswith('-fcolor')]
        # keep -isystem pairs
        out, it = [], iter(args[1:])
        for a in it:
            if a in ('-isystem', '-include'):
                out += [a, next(it)]
            elif a.startswith(('-I', '-D', '-std')):
                out.append(a)
        flags_of[os.path.realpath(e['file'])] = out
    shim = {}
    files = sorted(set(f for g in globs for f in glob.glob(REPO + '/' + g)))
    for f in files:
        fl = flags_of.get(os.path.realpath(f))
        if fl is None:
            continue
        objs = load(dump(f, fl))
        st = Types()
        st.add(objs)
        senums = enums_of(objs)
        for k, v in funcs(objs, st, senums, True, prefix).items():
            shim.setdefault(k, v)

    if lib == 'driver':
        shim = {k: v for k, v in shim.items() if not k.startswith('cuda')}
    # a real X_vN (cuda.h #defines X as X_vN): the shim must export that symbol
    aliases = []
    for rn in sorted(real):
        base = re.sub(r'_v[0-9]+$', '', rn)
        if base != rn and rn not in shim and base in shim:
            aliases.append(rn)
            shim[rn] = shim[base]
    both = sorted(set(shim) & set(real))
    only_shim = sorted(set(shim) - set(real))
    bad = 0
    for n in both:
        sp, sr, snames, sfile, sline, stype = shim[n]
        rp, rr, rnames, _, _, rtype = real[n]
        issues = []
        if len(sp) != len(rp):
            issues.append('arity %d vs real %d' % (len(sp), len(rp)))
        else:
            for i, (a, b) in enumerate(zip(sp, rp)):
                handle = {'i64', 'ptr:*', 'ptr:fn'}
                handles = {'ptr:i64', 'ptr:ptr'}
                if a != b and not (a.startswith('ptr') and b.startswith('ptr') and ('*' in (a[4:], b[4:]))) \
                        and not (a in handle and b in handle) and not (a in handles and b in handles):
                    issues.append('arg %d (%s): %s vs real %s' % (i, rnames[i] or snames[i], a, b))
        if sr != rr and not (sr.startswith('struct') and rr.startswith('struct')):
            issues.append('return %s vs real %s' % (sr, rr))
        if issues:
            bad += 1
            print('%s  [%s:%s]\n    shim: %s\n    real: %s\n    %s' % (n, os.path.relpath(sfile, REPO) if sfile else '?',
                                                             sline, stype, rtype, '; '.join(issues)))
    if aliases:
        print('exported only without the _vN suffix the header calls:', ' '.join(aliases))
    print('\n%s: %d shim functions, %d in the real headers, %d mismatched; %d not in the real headers'
          % (lib, len(shim), len(both), bad, len(only_shim)))
    if '-v' in sys.argv:
        print('not in real headers:', ' '.join(only_shim))
        print('real, not in shim:', ' '.join(sorted(set(real) - set(shim))))


main()
