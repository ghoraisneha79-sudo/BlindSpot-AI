import torch
from torch import nn
from torchvision import models, transforms

NAMES = ('resnet18', 'efficientnet_b0', 'vit_tiny')
CLASSES = ('airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck')
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

def transform(train=False):
    ops = [transforms.Resize((32,32))]
    if train: ops += [transforms.RandomCrop(32,padding=4), transforms.RandomHorizontalFlip()]
    return transforms.Compose(ops+[transforms.ToTensor(),transforms.Normalize(MEAN,STD)])

def build_model(name):
    if name == 'resnet18':
        m = models.resnet18(weights=None)
        m.conv1 = nn.Conv2d(3,64,3,1,1,bias=False)
        m.maxpool = nn.Identity()
        m.fc = nn.Sequential(nn.Dropout(.2),nn.Linear(512,10))
    elif name == 'efficientnet_b0':
        m = models.efficientnet_b0(weights=None)
        m.features[0][0].stride = (1,1)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features,10)
    elif name == 'vit_tiny':
        m = models.VisionTransformer(image_size=32,patch_size=4,num_layers=6,num_heads=3,hidden_dim=192,mlp_dim=768,dropout=.1,attention_dropout=.1,num_classes=10)
    else: raise ValueError(f'Unknown architecture: {name}')
    return m

def load_model(path, device='cpu'):
    ck = torch.load(path,map_location='cpu',weights_only=True)
    if ck.get('format_version') != 1 or ck.get('trained_steps',0) < 1:
        raise ValueError('Not a supported trained checkpoint')
    m = build_model(ck['architecture']); m.load_state_dict(ck['state_dict']); m.to(device).eval()
    return m, ck
