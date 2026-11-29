from pathlib import Path
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, Subset
from torchvision.datasets import CIFAR10, CIFAR100, SVHN
from .models import transform

CORRUPTIONS=('gaussian_noise','shot_noise','impulse_noise','defocus_blur','glass_blur','motion_blur','zoom_blur','snow','frost','fog','brightness','contrast','elastic_transform','pixelate','jpeg_compression')

def splits(root,seed=42):
    a=CIFAR10(root,train=True,download=True,transform=transform(True)); b=CIFAR10(root,train=True,download=False,transform=transform())
    idx=np.random.default_rng(seed).permutation(len(a)); return Subset(a,idx[:40000]),Subset(b,idx[40000:45000]),Subset(b,idx[45000:])

def test_dataset(root): return CIFAR10(root,train=False,download=True,transform=transform())

def ood_dataset(root,name):
    if name=='svhn': return SVHN(root,split='test',download=True,transform=transform())
    if name=='cifar100': return CIFAR100(root,train=False,download=True,transform=transform())
    raise ValueError(name)

class CorruptionDataset(Dataset):
    def __init__(self,root,kind,severity):
        if kind not in CORRUPTIONS or severity not in range(1,6): raise ValueError('Invalid CIFAR-C selection')
        path=Path(root)/'CIFAR-10-C'; self.x=np.load(path/f'{kind}.npy',mmap_mode='r'); self.y=np.load(path/'labels.npy',mmap_mode='r'); self.start=(severity-1)*10000; self.t=transform()
    def __len__(self): return 10000
    def __getitem__(self,i):
        j=self.start+i; return self.t(Image.fromarray(self.x[j])),int(self.y[j] if len(self.y)==50000 else self.y[i])
