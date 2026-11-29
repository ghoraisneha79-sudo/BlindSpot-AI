import argparse, hashlib, tarfile, urllib.request
from pathlib import Path
from .data import test_dataset, ood_dataset
URL='https://zenodo.org/records/2535967/files/CIFAR-10-C.tar'
SHA='c72763e101c723b7c507b96205f7e938912a5d587376173b825850cf3cb876a7'
def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data'); p.add_argument('--corruptions',action='store_true'); p.add_argument('--ood',action='store_true'); a=p.parse_args(); root=Path(a.data); root.mkdir(parents=True,exist_ok=True)
    test_dataset(root)
    if a.ood:
        for name in ('svhn','cifar100'): ood_dataset(root,name)
    if a.corruptions:
        f=root/'CIFAR-10-C.tar'
        if not f.exists(): urllib.request.urlretrieve(URL,f)
        with f.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
        if digest!=SHA: raise ValueError('Archive checksum mismatch; remove archive and retry')
        with tarfile.open(f) as t: t.extractall(root,filter='data')
if __name__=='__main__': main()
