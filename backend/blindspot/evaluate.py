import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from .models import load_model
from .data import test_dataset,ood_dataset,CorruptionDataset,CORRUPTIONS
from .uncertainty import energy,mc_probabilities,ensemble_probabilities
from .metrics import classification,ood_metrics

@torch.inference_mode()
def collect(members,ds,device,batch,method,passes,limit=None):
    if limit: ds=Subset(ds,range(min(limit,len(ds))))
    ps=[]; raw=[]; scores=[]; labels=[]; duration=0; m,t=members[0]
    for x,y in DataLoader(ds,batch_size=batch):
        x=x.to(device)
        if device.startswith('cuda'): torch.cuda.synchronize()
        start=time.perf_counter(); z=m(x)
        if method=='mc': p=mc_probabilities(m,x,t,passes).mean(0)
        elif method=='ensemble': p=ensemble_probabilities(members,x).mean(0)
        else: p=(z/t).softmax(-1)
        if device.startswith('cuda'): torch.cuda.synchronize()
        duration+=time.perf_counter()-start
        ps.append(p.cpu().numpy()); raw.append(z.softmax(-1).cpu().numpy()); scores.append(energy(z,t).cpu().numpy()); labels.append(y.numpy())
    return np.concatenate(ps),np.concatenate(raw),np.concatenate(scores),np.concatenate(labels),duration/len(ds)*1000

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True,nargs='+'); p.add_argument('--method',choices=['single','mc','ensemble'],default='single'); p.add_argument('--passes',type=int,default=10); p.add_argument('--data',default='data'); p.add_argument('--output',default='reports'); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--batch',type=int,default=128); p.add_argument('--ood',nargs='*',choices=['svhn','cifar100'],default=[]); p.add_argument('--corruptions',nargs='*',choices=CORRUPTIONS,default=[]); p.add_argument('--all-corruptions',action='store_true'); p.add_argument('--limit',type=int); p.add_argument('--mlflow',default=''); a=p.parse_args()
    if a.method=='ensemble' and len(a.checkpoint)<2: p.error('ensemble requires independent checkpoints')
    if a.passes<2 or a.batch<1 or (a.limit is not None and a.limit<1): p.error('invalid passes, batch or limit')
    loaded=[load_model(c,a.device) for c in a.checkpoint]; members=[(m,float(k['temperature'])) for m,k in loaded]; ck=loaded[0][1]
    if a.method=='ensemble' and len({(k['architecture'],k['seed']) for _,k in loaded})!=len(loaded): p.error('ensemble members must be distinct')
    run=lambda d: collect(members,d,a.device,a.batch,a.method,a.passes,a.limit)
    prob,raw,e,y,ms=run(test_dataset(a.data)); results=classification(prob,y); results.update({'architecture':ck['architecture'],'method':a.method,'checkpoints':[Path(c).name for c in a.checkpoint],'device':a.device,'torch_version':str(torch.__version__),'passes':a.passes,'batch_size':a.batch,'seed':ck['seed'],'training_epochs':ck.get('epochs'),'temperature':ck['temperature'],'energy_threshold':ck['energy_threshold'],'sample_limit':a.limit,'latency_ms_per_image':ms,'raw_accuracy':classification(raw,y)['accuracy'],'raw_ece':classification(raw,y)['ece'],'ood':{},'corruptions':[],'limited':a.limit is not None,'energy_source':'primary checkpoint, calibrated logits'})
    for n in a.ood:
        _,_,scores,_,_=run(ood_dataset(a.data,n)); results['ood'][n]=ood_metrics(e,scores)
    for kind in (CORRUPTIONS if a.all_corruptions else a.corruptions):
        for sev in range(1,6):
            cp,_,_,cy,_=run(CorruptionDataset(a.data,kind,sev)); c=classification(cp,cy); results['corruptions'].append({'kind':kind,'severity':sev,'accuracy':c['accuracy'],'ece':c['ece'],'samples':c['samples']})
    root=Path(a.output); root.mkdir(parents=True,exist_ok=True); path=root/f'{ck["architecture"]}-{ck["seed"]}-{a.method}-{int(time.time())}.json'; path.write_text(json.dumps(results,indent=2,allow_nan=False)); print(path)
    if a.mlflow:
        import mlflow
        mlflow.set_tracking_uri(a.mlflow); mlflow.set_experiment('blindspot-evaluation')
        with mlflow.start_run():
            mlflow.log_params({'method':a.method,'architecture':ck['architecture'],'limited':a.limit is not None}); mlflow.log_metrics({k:results[k] for k in ('accuracy','f1_macro','ece','brier','aurc','latency_ms_per_image')}); mlflow.log_artifact(str(path))
if __name__=='__main__': main()
