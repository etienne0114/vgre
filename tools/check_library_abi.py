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
import tempfile
from concurrent.futures import ThreadPoolExecutor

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


def walk(o):
    yield o
    for c in o.get('inner', []) or []:
        yield from walk(c)


def reduced(args, prefix):
    """The typedefs, enums and functions named like the CUDA libraries' that clang sees.

    clang prints each matching declaration as a JSON document of its own; they are read and
    dropped one after the other (a whole syntax tree is a gigabyte of text per source)."""
    out = {'typedefs': {}, 'enums': [], 'funcs': []}
    for name in ['cu'] + ([] if prefix.startswith('cu') else [prefix]):
        with tempfile.TemporaryFile('w+') as err:   # not a pipe: nobody reads it until clang is done
            p = subprocess.Popen(['clang++'] + args + ['-fsyntax-only', '-Xclang', '-ast-dump=json', '-Xclang', '-ast-dump-filter=' + name],
                                 stdout=subprocess.PIPE, stderr=err, text=True)
            doc = []
            for line in p.stdout:
                if not doc and not line.startswith('{'):
                    continue
                doc.append(line)
                if line.rstrip('\n') == '}':
                    reduce_decl(json.loads(''.join(doc)), prefix, out)
                    doc = []
            if p.wait():
                err.seek(0)
                sys.exit('clang++ failed on %s:\n%s' % (args[-1], err.read(3000)))
    return out


def reduce_decl(root, prefix, out):
    for o in walk(root):
        kind = o.get('kind')
        if kind in ('TypedefDecl', 'TypeAliasDecl'):
            t = o['type']
            out['typedefs'][o['name']] = t.get('desugaredQualType', t.get('qualType'))
            if t.get('qualType', '').startswith('enum '):
                out['enums'].append(o['name'])
        elif kind == 'EnumDecl' and o.get('name'):
            out['enums'].append(o['name'])
        elif kind == 'FunctionDecl' and o.get('name', '').startswith(prefix):
            inner = o.get('inner', []) or []
            loc = o.get('loc', {})
            out['funcs'].append({'name': o['name'], 'type': o['type']['qualType'], 'static': o.get('storageClass') == 'static',
                                 'body': any(c.get('kind') == 'CompoundStmt' for c in inner),
                                 'params': [[c.get('name', ''), c['type'].get('desugaredQualType', c['type'].get('qualType'))]
                                            for c in inner if c.get('kind') == 'ParmVarDecl'],
                                 'file': loc.get('file', ''), 'line': loc.get('line', 0)})


class Types:
    def __init__(self, typedefs):
        self.typedefs = typedefs

    def resolve(self, t, depth=0):
        t = re.sub(r'\b(const|volatile)\b', '', t)
        t = re.sub(r'\s+', ' ', t).replace(' *', '*').replace('* ', '*').strip()
        if depth > 20:
            return t
        if t in self.typedefs and self.typedefs[t] != t:
            return self.resolve(self.typedefs[t], depth + 1)
        return t

    def cls(self, ty, enums):
        return self.cls_str(self.resolve(ty), enums)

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


def funcs(info, defs_only):
    types, enums = Types(info['typedefs']), set(info['enums'])
    out = {}
    for f in info['funcs']:
        if defs_only and (not f['body'] or f['static'] or f['name'] in out):
            continue
        ret = f['type'].split('(')[0].strip()
        out[f['name']] = ([types.cls(t, enums) for _, t in f['params']], types.cls_str(types.resolve(ret), enums),
                          [n for n, _ in f['params']], f['file'], f['line'], f['type'])
    return out


HDR_MTIME = max([os.path.getmtime(__file__)] + [os.path.getmtime(p) for d in ('src/api', 'include/vgre/api', 'include/vgre/core')
                                                for p in glob.glob('%s/%s/**/*.h' % (REPO, d), recursive=True)])


def source(job):
    """What reduced() finds in a source, kept until the source or a header changes."""
    src_file, flags, prefix = job
    cache = os.path.join(OUT, 'signatures', os.path.relpath(src_file, REPO).replace('/', '_') + '.' + prefix + '.json')
    if os.path.exists(cache) and os.path.getmtime(cache) > max(os.path.getmtime(src_file), HDR_MTIME):
        with open(cache) as f:
            return json.load(f)
    info = reduced(flags + [src_file], prefix)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache, 'w') as f:
        json.dump(info, f)
    return info


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in LIBS:
        sys.exit(__doc__)
    lib = sys.argv[1]
    headers, prefix, globs = LIBS[lib]
    os.makedirs(OUT, exist_ok=True)
    tu = os.path.join(OUT, 'nvidia_%s.cpp' % lib)
    with open(tu, 'w') as f:
        for h in headers:
            f.write('#include <%s>\n' % h)
    real = funcs(reduced(['-std=c++17'] + INC + [tu], prefix), False)

    db = json.load(open(REPO + '/build_portable/compile_commands.json'))
    flags_of = {}
    for e in db:
        args = e.get('arguments') or shlex.split(e['command'])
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
    jobs = [(f, flags_of[os.path.realpath(f)], prefix) for f in files if os.path.realpath(f) in flags_of]
    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:   # a few: each clang takes some 300 MB
        for (f, _, _), info in zip(jobs, pool.map(source, jobs)):
            for k, v in funcs(info, True).items():
                shim.setdefault(k, v[:3] + (f,) + v[4:])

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
