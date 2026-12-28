#!/usr/bin/env python3
"""Extract the exported functions of an NVIDIA cuBLAS header into a JSON signature list.

usage: tools/extract_cublas_signatures.py <header> <out.json> <include dir>...
  e.g. tools/extract_cublas_signatures.py cublas_v2.h tools/cublas_api_signatures.json \\
           .venv/lib/python3.12/site-packages/nvidia/cu13/include
       tools/extract_cublas_signatures.py cublas.h tools/cublas_legacy_signatures.json <same dirs>

Needs clang++ (its JSON AST dump). Static inline helpers are skipped; for cublas.h only the
legacy API (functions without a cublasHandle_t parameter that cublas_api.h does not declare)
is kept. The JSON maps each name to {"ret": type, "params": [[name, type], ...]}.
"""
import json
import os
import subprocess
import sys
import tempfile


def functions(header, inc):
    with tempfile.NamedTemporaryFile('w', suffix='.cpp', delete=False) as f:
        f.write('#include <%s>\n' % header)
        src = f.name
    try:
        r = subprocess.run(['clang++', '-std=c++17', '-fsyntax-only'] + ['-I' + p for p in inc] +
                           ['-Xclang', '-ast-dump=json', '-Xclang', '-ast-dump-filter=cublas', src],
                           capture_output=True, text=True)
    finally:
        os.unlink(src)
    dec = json.JSONDecoder()
    t, i, out = r.stdout, 0, {}
    while i < len(t):
        while i < len(t) and t[i] in ' \n\r\t':
            i += 1
        if i >= len(t):
            break
        o, i = dec.raw_decode(t, i)
        if o.get('kind') != 'FunctionDecl' or not o['name'].startswith('cublas') or o['name'].startswith('cublasLt'):
            continue
        if o.get('storageClass') == 'static' or o.get('inline'):
            continue
        ps = [(p.get('name', ''), p['type']['qualType']) for p in o.get('inner', []) if p.get('kind') == 'ParmVarDecl']
        out[o['name']] = {'ret': o['type']['qualType'].split('(')[0].strip(), 'params': ps}
    return out


def main():
    header, dst, inc = sys.argv[1], sys.argv[2], sys.argv[3:]
    out = functions(header, inc)
    if header.endswith('cublas.h'):
        api = functions('cublas_api.h', inc)
        out = {k: v for k, v in out.items() if k not in api}
    json.dump(out, open(dst, 'w'), indent=0, sort_keys=True)
    print(len(out), 'functions ->', dst)


if __name__ == '__main__':
    main()
