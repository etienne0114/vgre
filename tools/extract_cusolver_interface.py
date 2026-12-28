#!/usr/bin/env python3
"""Extract the interface of NVIDIA's cuSOLVER headers into JSON: every enum (its typedef name and
each enumerator's value), the opaque handle typedefs, the version defines, and every exported
function's signature with the header it comes from.

usage: tools/extract_cusolver_interface.py <out.json> <include dir>...
  e.g. tools/extract_cusolver_interface.py tools/cusolver_interface.json \\
           .venv/lib/python3.12/site-packages/nvidia/cu13/include \\
           .venv/lib/python3.12/site-packages/triton/backends/nvidia/include \\
           .venv/lib/python3.12/site-packages/tensorflow/include/external/cuda_cccl/libcudacxx/include
  (the last two: crt/host_defines.h and nv/target, which the CUDA headers include)

Headers: cusolver_common.h, cusolverDn.h, cusolverSp.h, cusolverSp_LOWLEVEL_PREVIEW.h,
cusolverRf.h, cusolverMg.h. Needs clang++ (its JSON AST dump). tools/gen_cusolver_header.py
writes include/vgre/api/cusolver_shim.h from the JSON; nothing of NVIDIA's header text is kept.
"""
import json
import os
import re
import subprocess
import sys
import tempfile

HEADERS = ['cusolver_common.h', 'cusolverDn.h', 'cusolverSp.h', 'cusolverSp_LOWLEVEL_PREVIEW.h',
           'cusolverRf.h', 'cusolverMg.h']


def ast(inc):
    with tempfile.NamedTemporaryFile('w', suffix='.cpp', delete=False) as f:
        for h in HEADERS:
            f.write('#include <%s>\n' % h)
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
    for c in e.get('inner', []):
        if 'value' in c:
            return int(c['value'])
        v = value(c)
        if v is not None:
            return v
    return None


def ours(name):
    return name.startswith(('cusolver', 'gesvdjInfo', 'syevjInfo', 'csrqrInfo', 'csrluInfo', 'csrcholInfo'))


def main():
    dst, inc = sys.argv[1], sys.argv[2:]
    tu = ast(inc)
    nodes, cur = [], [None]

    def flat(ns):
        for n in ns:
            f = n.get('loc', {}).get('file') or n.get('loc', {}).get('spellingLoc', {}).get('file')
            if f:
                cur[0] = os.path.basename(f)
            n['_file'] = cur[0]
            if n.get('kind') == 'LinkageSpecDecl':
                flat(n.get('inner', []))
            else:
                nodes.append(n)
    flat(tu['inner'])
    enums, funcs, handles, anon, named = [], {}, [], {}, {}
    for n in nodes:
        if n['_file'] not in HEADERS:
            continue
        if n.get('kind') == 'EnumDecl':
            items, last = [], -1
            for e in n.get('inner', []):
                if e.get('kind') != 'EnumConstantDecl':
                    continue
                v = value(e)
                last = last + 1 if v is None else v
                items.append([e['name'], last])
            if items:
                anon[n['id']] = items
                if n.get('name'):
                    named[n['name']] = items
        if n.get('kind') == 'TypedefDecl' and ours(n['name']):
            ty = n.get('inner', [{}])[0]
            decl = ty.get('ownedTagDecl') or ty.get('decl') or {}
            if not decl:
                for c in ty.get('inner', []):
                    decl = c.get('ownedTagDecl') or c.get('decl') or decl
            qt = n['type']['qualType']
            if decl.get('id') in anon:
                enums.append({'name': n['name'], 'items': anon[decl['id']], 'header': n['_file']})
            elif qt.startswith('enum ') and qt[5:] in named:
                enums.append({'name': n['name'], 'items': named[qt[5:]], 'header': n['_file']})
            elif qt.endswith('*'):
                handles.append({'name': n['name'], 'struct': qt.rstrip('* ').replace('struct ', ''), 'header': n['_file']})
            else:
                handles.append({'name': n['name'], 'alias': qt, 'header': n['_file']})
        if n.get('kind') == 'FunctionDecl' and n['name'].startswith('cusolver'):
            if n.get('storageClass') == 'static' or n.get('inline'):
                continue
            ps = [(p.get('name', ''), p['type']['qualType']) for p in n.get('inner', []) if p.get('kind') == 'ParmVarDecl']
            funcs[n['name']] = {'ret': n['type']['qualType'].split('(')[0].strip(), 'params': ps, 'header': n['_file']}
    defines = []
    for p in inc:
        h = os.path.join(p, 'cusolver_common.h')
        if os.path.exists(h):
            for m in re.finditer(r'#define\s+(CUSOLVER_VER_\w+)\s+(\d+)', open(h).read()):
                defines.append([m.group(1), int(m.group(2))])
    json.dump({'enums': enums, 'handles': handles, 'defines': defines, 'functions': funcs}, open(dst, 'w'), indent=0)
    by = {}
    for f in funcs.values():
        by[f['header']] = by.get(f['header'], 0) + 1
    print(len(enums), 'enums,', len(handles), 'handles,', len(defines), 'defines,', len(funcs), 'functions', by, '->', dst)


if __name__ == '__main__':
    main()
