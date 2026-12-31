import io, json, os, secrets, subprocess, sys, tarfile, tempfile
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
    key=__import__('base64').b64decode(os.environ['ACOUSTIC_KEY'],validate=True)
    if len(key)!=32: raise ValueError('bad key')
    root=Path(__file__).resolve().parent
    plain=uncrypt((root/'input.enc').read_bytes(),b'MeloX-BEM-input-v1',key)
    with tempfile.TemporaryDirectory(prefix='melox-',dir=os.environ.get('RUNNER_TEMP')) as td:
        td=Path(td)
        with tarfile.open(fileobj=io.BytesIO(plain),mode='r:gz') as tf:
            names=tf.getnames()
            if any(n.startswith('/') or '..' in Path(n).parts for n in names): raise ValueError('unsafe archive')
            tf.extractall(td,filter='data')
        cfg=json.loads((td/'config.json').read_text())
        if cfg != {'fmin':100,'fmax':3000,'step':100,'radius':2.0}: raise ValueError('unexpected config')
        out=td/'run'
        cmd=[sys.executable,str(root/'solve.py'),str(td/'head.npz'),str(out),'--fmin','100','--fmax','3000','--step','100']
        with (td/'solver.log').open('w') as log:
            subprocess.run(cmd,cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True)
        result=(out/'hrtf.npz').read_bytes()
    (root/'result.enc').write_bytes(crypt(result,b'MeloX-BEM-output-v1',key))
    print('encrypted BEM solve completed')
if __name__=='__main__': main()
