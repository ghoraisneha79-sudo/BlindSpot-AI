import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import cv2

def attribution(model, architecture, x, image, target):
    """Grad-CAM for CNNs; input-gradient patch saliency for ViT (not attention rollout)."""
    model.eval(); handle=None
    try:
        with torch.enable_grad():
            x=x.detach().clone().requires_grad_(True)
            if architecture=='vit_tiny':
                logits=model(x); g=torch.autograd.grad(logits[0,target],x)[0]
                heat=F.avg_pool2d((g*x).abs().sum(1,keepdim=True),4,4)[0,0]
                method='ViT gradient × input patch saliency'
            else:
                activ=[]
                layer=model.layer4[-1] if architecture=='resnet18' else model.features[-1]
                handle=layer.register_forward_hook(lambda m,i,o: activ.append(o))
                logits=model(x); a=activ[0]; g=torch.autograd.grad(logits[0,target],a)[0]
                heat=(g.mean((2,3),keepdim=True)*a).sum(1)[0].relu(); method='Grad-CAM'
            heat=heat.detach().cpu().numpy(); heat=heat-heat.min(); span=float(heat.max())
            if span<1e-12: return image.copy(),method+' (no spatial variation)'
            heat=heat/span; base=np.asarray(image.convert('RGB'))
            heat=cv2.resize(heat,(image.width,image.height)); colored=cv2.applyColorMap((heat*255).astype('uint8'),cv2.COLORMAP_TURBO)[:,:,::-1]
            return Image.fromarray((.55*base+.45*colored).astype('uint8')),method
    finally:
        if handle: handle.remove()
