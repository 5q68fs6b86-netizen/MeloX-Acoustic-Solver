import argparse, io, json, os, secrets, subprocess, sys, tarfile, tempfile
from pathlib import Path
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

def crypt(data, aad, key):
    nonce=secrets.token_bytes(12)
    return nonce+AESGCM(key).encrypt(nonce,data,aad)
def uncrypt(data, aad, key):
    if len(data)<29: raise ValueError('short encrypted input')
    return AESGCM(key).decrypt(data[:12],data[12:],aad)
def main():
    os.umask(0o077)
    ap=argparse.ArgumentParser()
    ap.add_argument('--fmin', type=int)
    ap.add_argument('--fmax', type=int)
    ap.add_argument('--step', type=int, default=100)
    ap.add_argument('--output', default='result.enc')
    args=ap.parse_args()
    if Path(args.output).name != args.output or not args.output.endswith('.enc'):
        raise ValueError('output must be a local .enc filename')
    key=__import__('base64').b64decode(os.environ['ACOUSTIC_KEY'],validate=True)
    if len(key)!=32: raise ValueError('bad key')
    root=Path(__file__).resolve().parent
    blob=(root/'input.enc').read_bytes()
    if blob[:4] != b'MXB1': raise ValueError('bad input envelope')
    plain=uncrypt(blob[4:],b'MeloX-BEM-input-v1',key)
    # solve.py deliberately accepts work directories only below its own
    # directory. Keep the decrypted archive and solver files in a private
    # temporary child of the checked-out repository so that restriction still
    # protects against accidental writes elsewhere on the runner.
    with tempfile.TemporaryDirectory(prefix='melox-',dir=root) as td:
        td=Path(td)
        with tarfile.open(fileobj=io.BytesIO(plain),mode='r:gz') as tf:
            names=tf.getnames()
            if any(n.startswith('/') or '..' in Path(n).parts for n in names): raise ValueError('unsafe archive')
            tf.extractall(td,filter='data')
        cfg=json.loads((td/'config.json').read_text())
        if cfg.get('step') != 100 or cfg.get('radius') != 2.0: raise ValueError('unexpected config')
        fmin = cfg['fmin'] if args.fmin is None else args.fmin
        fmax = cfg['fmax'] if args.fmax is None else args.fmax
        if (fmin < cfg['fmin'] or fmax > cfg['fmax'] or fmin > fmax or
                args.step != cfg['step'] or (fmin-cfg['fmin']) % cfg['step'] or
                (fmax-cfg['fmin']) % cfg['step']):
            raise ValueError('frequency range outside encrypted config')
        out=td/'run'
        cmd=[sys.executable,str(root/'solve.py'),str(td/'head.npz'),str(out),
             '--fmin',str(fmin),'--fmax',str(fmax),'--step',str(args.step)]
        with (td/'solver.log').open('w') as log:
            subprocess.run(cmd,cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True)
        result=(out/'hrtf.npz').read_bytes()
    (root/args.output).write_bytes(crypt(result,b'MeloX-BEM-output-v1',key))
    print('encrypted BEM solve completed')
if __name__=='__main__': main()
