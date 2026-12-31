import argparse, base64, io, os
from pathlib import Path
import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

def uncrypt(data, aad, key):
    if len(data) < 29: raise ValueError('short encrypted piece')
    return AESGCM(key).decrypt(data[:12], data[12:], aad)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('pieces', type=Path)
    ap.add_argument('output', type=Path)
    args=ap.parse_args()
    key=base64.b64decode(os.environ['ACOUSTIC_KEY'], validate=True)
    if len(key) != 32: raise ValueError('bad key')
    files=sorted(args.pieces.glob('piece-*.enc'))
    if len(files) != 6: raise ValueError('expected six encrypted frequency pieces')
    parts=[]
    for path in files:
        data=uncrypt(path.read_bytes(),b'MeloX-BEM-output-v1',key)
        with np.load(io.BytesIO(data),allow_pickle=False) as z:
            parts.append({k:z[k] for k in z.files})
    f=np.concatenate([p['frequencies_hz'] for p in parts])
    if not np.array_equal(f,np.arange(100,3001,100,dtype=f.dtype)): raise ValueError('incomplete frequency grid')
    az=parts[0]['azimuth_deg']; h=np.concatenate([p['hrtf'] for p in parts],axis=0)
    if any(not np.array_equal(p['azimuth_deg'],az) for p in parts): raise ValueError('grid mismatch')
    if any(p['hrtf'].shape[1:] != (2,len(az)) for p in parts): raise ValueError('shape mismatch')
    buf=io.BytesIO()
    np.savez_compressed(buf, frequencies_hz=f, azimuth_deg=az, radius_m=parts[0]['radius_m'],
                        hrtf=h, ear_order=parts[0]['ear_order'], convention=parts[0]['convention'])
    nonce=os.urandom(12)
    args.output.write_bytes(nonce+AESGCM(key).encrypt(nonce,buf.getvalue(),b'MeloX-BEM-output-v1'))
    print('encrypted BEM solve completed')

if __name__=='__main__': main()
