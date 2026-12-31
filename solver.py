#!/usr/bin/env python3
import hashlib, json, struct, sys
from pathlib import Path
inp, out, profile = map(Path, sys.argv[1:4])
b=inp.read_bytes()
if len(b)>64*1024*1024: raise SystemExit('input too large')
digest=hashlib.sha256(b).digest()
meta={'profile':profile,'input_sha256':digest.hex(),'input_bytes':len(b),'solver':'fixture-v1'}
out.write_bytes(b'MXAC'+struct.pack('>I',1)+digest+json.dumps(meta,separators=(',',':')).encode())
