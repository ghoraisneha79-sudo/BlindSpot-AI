import argparse, json, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from .models import NAMES,build_model
from .data import splits
from .uncertainty import fit_temperature,energy

def collect(model,loader,device):
    model.eval(); xs=[]; ys=[]
    with torch.inference_mode():
        for x,y in loader: xs.append(model(x.to(device)).cpu()); ys.append(y.cpu())
    # Return ordinary tensors for temperature optimization.
    return torch.cat(xs),torch.cat(ys)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',choices=NAMES,default='resnet18'); p.add_argument('--epochs',type=int,default=30); p.add_argument('--batch',type=int,default=128); p.add_argument('--seed',type=int,default=42); p.add_argument('--data',default='data'); p.add_argument('--output',default='checkpoints'); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--workers',type=int,default=2); p.add_argument('--mlflow',default=''); a=p.parse_args()
    if a.epochs<1 or a.batch<2: p.error('positive epochs and batch >=2 required')
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed); torch.backends.cudnn.benchmark=False; torch.use_deterministic_algorithms(True,warn_only=True)
    # Fixed data split shared by independent ensemble members; seeds vary initialization/shuffle.
    tr,cal,threshold=splits(a.data,42); loader=DataLoader(tr,batch_size=a.batch,shuffle=True,num_workers=a.workers,generator=torch.Generator().manual_seed(a.seed),drop_last=True); cl=DataLoader(cal,batch_size=a.batch,num_workers=a.workers); tl=DataLoader(threshold,batch_size=a.batch,num_workers=a.workers)
    model=build_model(a.model).to(a.device); opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01); scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs); steps=0
    tracker=None
    if a.mlflow:
        import mlflow as tracker
        tracker.set_tracking_uri(a.mlflow); tracker.set_experiment('blindspot-training'); tracker.start_run(); tracker.log_params(vars(a))
    try:
        for epoch in range(a.epochs):
            model.train(); total=0.; n=0
            for x,y in loader:
                x,y=x.to(a.device),y.to(a.device); opt.zero_grad(set_to_none=True); loss=nn.functional.cross_entropy(model(x),y); loss.backward(); opt.step(); total+=float(loss.detach())*len(y); n+=len(y); steps+=1
            if not n: raise ValueError('Batch larger than training split')
            scheduler.step(); print(f'Epoch {epoch+1}: train_loss={total/n:.4f}',flush=True)
            if tracker: tracker.log_metric('train_loss',total/n,step=epoch+1)
        z,y=collect(model,cl,a.device); t=fit_temperature(z,y); z2,_=collect(model,tl,a.device); e=float(torch.quantile(energy(z2,t),.95))
        root=Path(a.output); root.mkdir(parents=True,exist_ok=True); path=root/f'{a.model}-{a.seed}.pt'
        ck={'format_version':1,'architecture':a.model,'seed':a.seed,'trained_steps':steps,'epochs':a.epochs,'temperature':t,'energy_threshold':e,'split_seed':42,'state_dict':{k:v.cpu() for k,v in model.state_dict().items()}}
        tmp=path.with_suffix('.tmp'); torch.save(ck,tmp); tmp.replace(path); print(path)
        if tracker: tracker.log_metrics({'temperature':t,'energy_threshold':e}); tracker.log_artifact(str(path))
    finally:
        if tracker: tracker.end_run()
if __name__=='__main__': main()
