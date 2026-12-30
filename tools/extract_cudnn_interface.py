#!/usr/bin/env python3
"""Extract the interface of NVIDIA's cuDNN headers into JSON: every enum with its values, the
plain structs with their fields, the opaque handles, the integer and floating defines, and every
exported function's signature with the header it comes from.

usage: tools/extract_cudnn_interface.py <out.json> <include dir>...
  e.g. tools/extract_cudnn_interface.py tools/cudnn_interface.json \\
           .venv/lib/python3.12/site-packages/nvidia/cudnn/include \\
           .venv/lib/python3.12/site-packages/nvidia/cu13/include \\
           .venv/lib/python3.12/site-packages/triton/backends/nvidia/include \\
           .venv/lib/python3.12/site-packages/tensorflow/include/external/cuda_cccl/libcudacxx/include

Header: cudnn.h (with cudnn_backend.h). Needs clang++. tools/gen_cudnn_header.py writes
include/vgre/api/cudnn_shim.h from the JSON; nothing of NVIDIA's header text is kept.
"""
import json
import os
import re
import sys

import extract_cusparse_interface as base

base.HEADERS = ['cudnn.h', 'cudnn_backend.h']


def main():
    dst, inc = sys.argv[1], sys.argv[2:]
    tu = base.ast(inc)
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
    enums, structs, types, funcs = {}, {}, [], {}

    def decl_of(ty):
        d = ty.get('ownedTagDecl') or ty.get('decl')
        if d:
            return d
        for c in ty.get('inner', []):
            d = decl_of(c)
            if d:
                return d
        return {}
    for n in nodes:
        if not (n['_file'] or '').startswith('cudnn'):
            continue
        kind = n.get('kind')
        if kind == 'EnumDecl':
            items, last = [], -1
            for e in n.get('inner', []):
                if e.get('kind') == 'EnumConstantDecl':
                    v = base.value(e)
                    last = last + 1 if v is None else v
                    items.append([e['name'], last])
            enums[n['id']] = items
        elif kind == 'CXXRecordDecl' and n.get('completeDefinition'):
            structs[n['id']] = [[f['name'], f['type']['qualType']] for f in n.get('inner', []) if f.get('kind') == 'FieldDecl']
        elif kind == 'TypedefDecl':
            ty, qt = n['inner'][0], n['type']['qualType']
            d = decl_of(ty)
            if d.get('id') in enums:
                types.append({'name': n['name'], 'enum': enums[d['id']]})
            elif d.get('id') in structs and '*' not in qt:
                types.append({'name': n['name'], 'struct': structs[d['id']], 'tag': d.get('name') or n['name']})
            else:
                types.append({'name': n['name'], 'alias': qt})
        elif kind == 'FunctionDecl' and n['name'].startswith('cudnn'):
            if n.get('storageClass') == 'static' or n.get('inline'):
                continue
            ps = [[p.get('name', ''), p['type']['qualType']] for p in n.get('inner', []) if p.get('kind') == 'ParmVarDecl']
            funcs[n['name']] = {'ret': n['type']['qualType'].split('(')[0].strip(), 'params': ps, 'header': n['_file']}
    defines, seen = [], set()
    for p in inc:
        for h in sorted(os.listdir(p)):
            if not re.fullmatch(r'cudnn\w*_v\d+\.h', h):
                continue
            for m in re.finditer(r'^[ \t]*#[ \t]*define[ \t]+(CUDNN_\w+(?:\([\w, ]+\))?)[ \t]+(\S.*?)[ \t]*(?:/\*.*)?$', open(os.path.join(p, h)).read(), re.M):
                name, val = m.group(1), m.group(2)
                if name in seen or 'DEPRECATED' in name or val.endswith('\\'):
                    continue
                seen.add(name)
                defines.append([name, val])
    json.dump({'types': types, 'defines': defines, 'functions': funcs}, open(dst, 'w'), indent=0)
    print(sum('enum' in t for t in types), 'enums,', sum('struct' in t for t in types), 'structs,',
          sum('alias' in t for t in types), 'handles,', len(defines), 'defines,', len(funcs), 'functions ->', dst)


if __name__ == '__main__':
    main()
