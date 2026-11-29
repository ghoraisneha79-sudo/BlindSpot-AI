import base64, io
import cv2
import numpy as np
from PIL import Image, ImageOps

KINDS=('none','blur','noise','darkness','fog','rotation','jpeg','pixelate')

def read_image(data):
    if len(data)>8*1024*1024: raise ValueError('Image exceeds 8 MiB')
    with Image.open(io.BytesIO(data)) as im:
        if im.width*im.height>20_000_000: raise ValueError('Image exceeds 20 megapixels')
        if im.format not in ('PNG','JPEG','WEBP'): raise ValueError('Use PNG, JPEG or WebP')
        return ImageOps.exif_transpose(im).convert('RGB')

def corrupt(im,kind='none',severity=0,seed=42):
    if kind not in KINDS or not 0<=severity<=5: raise ValueError('Invalid corruption or severity')
    im=im.copy(); im.thumbnail((768,768)); a=np.array(im); s=severity/5
    if s==0 or kind=='none': return im
    if kind=='blur': a=cv2.GaussianBlur(a,(0,0),sigmaX=.5+7*s)
    elif kind=='noise': a=np.clip(a.astype(float)+np.random.default_rng(seed).normal(0,60*s,a.shape),0,255).astype('uint8')
    elif kind=='darkness': a=(a*(1-.85*s)).astype('uint8')
    elif kind=='fog': a=np.clip(a*(1-.7*s)+240*.7*s,0,255).astype('uint8')
    elif kind=='rotation': return im.rotate(40*s,resample=Image.Resampling.BILINEAR,fillcolor=(30,30,30))
    elif kind=='jpeg':
        b=io.BytesIO(); im.save(b,'JPEG',quality=max(5,int(95-90*s))); b.seek(0); return Image.open(b).convert('RGB')
    elif kind=='pixelate': return im.resize((max(1,int(im.width*(1-.92*s))),max(1,int(im.height*(1-.92*s))))).resize(im.size,Image.Resampling.NEAREST)
    return Image.fromarray(a)

def data_url(im):
    b=io.BytesIO(); im.save(b,'PNG'); return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()

def diagnostics(im):
    a=np.asarray(im); gray=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    return {'brightness':round(float(gray.mean()/255),4),'contrast':round(float(gray.std()/255),4),'sharpness':round(float(cv2.Laplacian(gray,cv2.CV_64F).var()),3)}
