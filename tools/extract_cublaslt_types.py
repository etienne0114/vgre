#!/usr/bin/env python3
"""Extract the interface of NVIDIA's cublasLt.h into JSON: every enum (its typedef name and
each enumerator's value), the #define'd numerical-implementation flags, and every exported
function's signature.

usage: tools/extract_cublaslt_types.py <out.json> <include dir>...
  e.g. tools/extract_cublaslt_types.py tools/cublaslt_interface.json \\
           .venv/lib/python3.12/site-packages/nvidia/cu13/include \\
           .venv/lib/python3.12/site-packages/triton/backends/nvidia/include \\
           .venv/lib/python3.12/site-packages/tensorflow/include/external/cuda_cccl/libcudacxx/include
  (the last two: crt/host_defines.h and nv/target, which the CUDA headers include)

Needs clang++ (its JSON AST dump). tools/gen_cublaslt_header.py writes
include/vgre/api/cublaslt_shim.h from the JSON; nothing of NVIDIA's header text is kept.
"""
import json
import os
import re
import subprocess
import sys
import tempfile


def ast(inc):
    with tempfile.NamedTemporaryFile('w', suffix='.cpp', delete=False) as f:
        f.write('#include <cublasLt.h>\n')
        src = f.name
    try:
        r = subprocess.run(['clang++', '-std=c++17', '-fsyntax-only'] + ['-I' + p for p in inc] +
                           ['-Xclang', '-ast-dump=json', src], capture_output=True, text=True)
    finally:
        os.unlink(src)
    if r.returncode != 0:
        sys.exit(r.stderr[-2000:])
    return json.loads(r.stdout)


def value(e):
    # the evaluated value of an EnumConstantDecl: clang puts it on the ConstantExpr
    for c in e.get('inner', []):
        if 'value' in c:
            return int(c['value'])
        v = value(c)
        if v is not None:
            return v
    return None


def main():
    dst, inc = sys.argv[1], sys.argv[2:]
    tu = ast(inc)
    hdr = None
    for p in inc:
        if os.path.exists(os.path.join(p, 'cublasLt.h')):
            hdr = os.path.join(p, 'cublasLt.h')
    enums, funcs, anon = [], {}, {}
    nodes = []

    def flat(ns):   # the declarations, with those of extern "C" blocks in place
        for n in ns:
            if n.get('kind') == 'LinkageSpecDecl':
                flat(n.get('inner', []))
            else:
                nodes.append(n)
    flat(tu['inner'])
    for i, n in enumerate(nodes):
        loc = n.get('loc', {})
        f = loc.get('file') or loc.get('includedFrom', {}).get('file')
        if n.get('kind') == 'EnumDecl':
            items, last = [], -1
            for e in n.get('inner', []):
                if e.get('kind') != 'EnumConstantDecl':
                    continue
                v = value(e)
                last = last + 1 if v is None else v
                items.append([e['name'], last])
            if items and items[0][0].startswith(('CUBLASLT_', )):
                anon[n['id']] = items
        if n.get('kind') == 'TypedefDecl' and n['name'].startswith('cublasLt'):
            ty = n.get('inner', [{}])[0]
            decl = ty.get('ownedTagDecl') or ty.get('decl') or {}
            if not decl:
                for c in ty.get('inner', []):
                    decl = c.get('ownedTagDecl') or c.get('decl') or decl
            if decl.get('id') in anon:
                enums.append({'name': n['name'], 'items': anon.pop(decl['id'])})
        if n.get('kind') == 'FunctionDecl' and n['name'].startswith('cublasLt'):
            if n.get('storageClass') == 'static' or n.get('inline'):
                continue
            ps = [(p.get('name', ''), p['type']['qualType']) for p in n.get('inner', []) if p.get('kind') == 'ParmVarDecl']
            funcs[n['name']] = {'ret': n['type']['qualType'].split('(')[0].strip(), 'params': ps}
    defines = []
    for m in re.finditer(r'#define\s+(CUBLASLT_NUMERICAL_IMPL_FLAGS_\w+)\s+\((0x[0-9a-f]+)ull\s*<<\s*(\d+)\)', open(hdr).read()):
        defines.append([m.group(1), int(m.group(2), 16) << int(m.group(3))])
    json.dump({'enums': enums, 'defines': defines, 'functions': funcs}, open(dst, 'w'), indent=0)
    print(len(enums), 'enums,', len(defines), 'defines,', len(funcs), 'functions ->', dst)


if __name__ == '__main__':
    main()
