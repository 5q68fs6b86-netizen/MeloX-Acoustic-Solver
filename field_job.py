"""Authenticated grid in, authenticated horizontal response out."""
import base64
import io
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import zlib

import numpy as np
from solver import crypt, uncrypt

CFL = .565
az = np.arange(-180, 180)
MIB = 1024*1024


def seal(data, label, key, size):
    if len(data) > size-4:
        raise ValueError
    block = struct.pack('<I', len(data)) + data + bytes(size-4-len(data))
    return crypt(block, label.encode('ascii'), key)


def unpack(packet, label, key, size):
    if len(packet) != size+28:
        raise ValueError
    block = uncrypt(packet, label.encode('ascii'), key)
    n, = struct.unpack_from('<I', block)
    if not 0 < n <= size-4:
        raise ValueError
    return block[4:4+n]


def grid(packet, key, pitch, dest):
    payload = unpack(packet, f'field5-in-{pitch}', key, 4*MIB)
    n, = struct.unpack_from('<I', payload)
    with np.load(io.BytesIO(payload[4:4+n]), allow_pickle=False) as axes:
        x, y, h = axes['x'], axes['y'], float(axes['h'])
    raw = zlib.decompress(payload[4+n:])
    nx, ny, nz, _, _ = struct.unpack_from('<5i', raw)
    if x.shape != (nx,) or y.shape != (ny,) or len(raw) != 20+nx*ny*nz:
        raise ValueError
    if h != pitch/1000 or not all(np.allclose(np.diff(a), h) for a in [x,y]):
        raise ValueError
    dest.write_bytes(raw)
    return h, x, y


def project(path, h, x, y, steps):
    dt = h*1e-3*CFL/343
    ns = (steps+2)//3
    raw = np.memmap(path, mode='r', dtype='<f4', shape=(ns,len(y),len(x)))
    sample = np.arange(ns)*3
    window = .5+.5*np.cos(np.pi*np.clip((sample/steps-.68)/.32, 0, 1))
    pulse = np.exp(-.5*((sample-22)/3.5)**2)
    # Zero padding, choose nearby smooth FFT lengths for both pitches.
    nf = {0.5: 16200, 0.625: 12960}[h]
    f = np.fft.rfftfreq(nf, 3*dt)
    count = np.searchsorted(f, 21100)
    f = f[:count]
    src = np.fft.rfft(pulse, n=nf)[:count]
    if ns > nf or np.min(abs(src)) < .4:
        raise ValueError
    hxy = np.empty((count,len(y),len(x)), np.complex128)
    for i in range(0,len(y),4):
        a = np.ascontiguousarray(np.moveaxis(raw[:,i:i+4],0,-1), dtype=np.float64)
        a *= window
        hxy[:,i:i+4] = np.moveaxis(np.fft.rfft(a,n=nf,axis=-1)[...,:count],-1,0)
    del raw
    # Plane waves with discrete dispersion. Positive azimuth points to -Y.
    tx = np.cos(np.deg2rad(az))
    ty = -np.sin(np.deg2rad(az))
    k = np.broadcast_to(2*np.pi*f[:,None]*dt/CFL, (count,len(az))).copy()
    for _ in range(4):
        error = np.sin(.5*k*tx)**2+np.sin(.5*k*ty)**2-(np.sin(np.pi*f[:,None]*dt)/CFL)**2
        k[1:] -= (error*2/(tx*np.sin(k*tx)+ty*np.sin(k*ty)+1e-30))[1:]
    out = np.empty((count,len(az)), np.complex128)
    for i in range(count):
        bp = np.exp(1j*k[i,:,None]*tx[:,None]*(x/h))
        cp = np.exp(1j*k[i,:,None]*ty[:,None]*(y/h))
        out[i] = np.sum((cp @ hxy[i])*bp, axis=1)/src[i]
    if not np.isfinite(out).all() or np.max(abs(out[0]-1)) >= .005 or np.max(abs(out)) > 200:
        raise ValueError
    return f[1:], out[1:]


def solve(packet, key, pitch, channel, binary, duration=.008):
    with tempfile.TemporaryDirectory(dir=os.getenv('RUNNER_TEMP')) as d:
        d = Path(d)
        mask, trace = d/'grid', d/'trace'
        h,x,y = grid(packet,key,pitch,mask)
        steps = math.ceil(duration*343/(h*1e-3*CFL))
        subprocess.run([str(binary), str(mask), str(trace), str(channel), str(steps)],
                       cwd=d, env={'OMP_NUM_THREADS':os.getenv('OMP_NUM_THREADS','4')},
                       stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        print('projecting', flush=True)
        f,response = project(trace,h,x,y,steps)
        data = io.BytesIO()
        np.savez(data,f=f,az=az,h=response,steps=steps,pitch=pitch,channel=channel)
        return seal(data.getvalue(),f'field5-out-{pitch}-{channel}',key,8*MIB)


def main():
    os.umask(0o077)
    key = base64.b64decode(os.environ.pop('FIELD_V5_KEY'), validate=True)
    pitch,channel = map(int,sys.argv[1:])
    if len(key)!=32 or pitch not in (500,625) or channel not in (0,1):
        raise ValueError
    packet = Path(f'inputs/grid-{pitch}.enc').read_bytes()
    result = solve(packet,key,pitch,channel,Path('field').resolve())
    Path('result.enc').write_bytes(result)
    print('encrypted response ready', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        sys.exit('private job failed')
