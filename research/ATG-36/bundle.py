"""Verify a standard checkout or a deterministic, audit ZIP.
Supply --upstream DIR with copies named by the keys in inputs.json (e.g.
chsd.json). These are optional and may come from independent checkouts.
"""
from pathlib import Path
import argparse
import hashlib
import json
from zipfile import ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent


def require(test, message):
    if not test:
        raise ValueError(message)


def content(p):
    return p.read_bytes().replace(b'\r\n', b'\n')


def upstream(directory):
    data = json.loads(content(HERE/'inputs.json'))
    sources = {}
    for key,s in data['sources'].items():
        raw = content(directory/(key+Path(s['path']).suffix))
        require(hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==s['blob'], key)
        if s['path'].endswith('.json'):
            sources[key]=json.loads(raw)
    derived = {}
    derived['models']=[{k:c['model'][k] for k in ['weights','proposed','L','seed']}
                       for c in sources['crd']['cases']]
    derived['heads']={k:{a:[x['memory']['setup_ns'],x['p50_ns'],x['logical_bytes']['total'],
                              x['oracle_errors']] for a,x in v['arms'].items()}
                      for k,v in sources['heads'].items()}
    derived['timings']=[[x[k] for k in ('book','window','arm','tokens','ns','differences')]
                        for x in sources['stream']['records']]
    require(derived=={k:v for k,v in data.items() if k!='sources'}, 'projection mismatch')


def verify(output):
    entries = json.loads(content(HERE/'manifest.json'))
    expected = {path:content(HERE/path) for path in entries}
    for path,raw in expected.items():
        require(hashlib.sha256(raw).hexdigest()==entries[path],path)
    expected['manifest.json']=content(HERE/'manifest.json')
    src = json.loads(expected['inputs.json'])['sources']['hyb']
    expected = {'research/ATG-36/'+k:v for k,v in expected.items()}
    for name,digest in [(src['path'],src['blob']),('LICENSE','598b64ec6251215b75374a11bde954838db6d3b6')]:
        raw = content(HERE.parents[1]/name)
        require(hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==digest,name)
        expected[name]=raw
    if output is not None:
        with ZipFile(output,'x') as z:
            for name,raw in sorted(expected.items()):
                info = ZipInfo(name)
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                z.writestr(info,raw)
        with ZipFile(output) as z:
            require(z.testzip() is None and sorted(z.namelist())==sorted(expected),'archive')
            require(all(z.read(n)==raw for n,raw in expected.items()),'zip content')
        print(hashlib.sha256(output.read_bytes()).hexdigest(),output.name)
    print(len(entries),'manifest hashes passed')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--upstream',type=Path)
    p.add_argument('--zip',type=Path)
    args = p.parse_args()
    if args.upstream:
        upstream(args.upstream)
        print('Pinned input projections passed')
    verify(args.zip)
