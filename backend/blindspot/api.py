import json, os, sqlite3, threading, time, uuid
from pathlib import Path
from typing import Literal
import torch
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import UnidentifiedImageError, Image
from .models import CLASSES,transform,load_model,NAMES
from .uncertainty import mc_probabilities,ensemble_probabilities,summary,energy,decision
from .stress import read_image,corrupt,data_url,diagnostics,KINDS
from .explain import attribution

CHECKPOINTS=Path(os.getenv('CHECKPOINT_DIR','checkpoints')); REPORTS=Path(os.getenv('REPORT_DIR','reports')); DB=Path(os.getenv('DB_PATH','runtime/history.sqlite3')); DEVICE=os.getenv('INFERENCE_DEVICE','cpu'); LOCK=threading.RLock(); CACHE={}
app=FastAPI(title='BlindSpot AI',version='1.0.0',description='Local research API. Rejects inference without trained checkpoints.')
app.add_middleware(CORSMiddleware,allow_origins=os.getenv('CORS_ORIGINS','http://localhost:3000').split(','),allow_methods=['GET','POST'],allow_headers=['*'])

def connect():
    DB.parent.mkdir(parents=True,exist_ok=True); c=sqlite3.connect(DB,timeout=10); c.execute('CREATE TABLE IF NOT EXISTS history(id TEXT PRIMARY KEY, created REAL NOT NULL, payload TEXT NOT NULL)'); return c

def registry():
    return {p.stem:p for p in sorted(CHECKPOINTS.glob('*.pt')) if p.is_file() and any(p.stem.startswith(n+'-') for n in NAMES)}

def get_model(name):
    p=registry().get(name)
    if not p: raise HTTPException(409,f'Checkpoint {name} unavailable. Train it first.')
    stamp=p.stat().st_mtime_ns
    if name not in CACHE or CACHE[name][0]!=stamp:
        try: m,ck=load_model(p,DEVICE)
        except Exception as e: raise HTTPException(409,'Invalid or incompatible trained checkpoint') from e
        CACHE[name]=(stamp,m,ck)
        if len(CACHE)>4: CACHE.pop(next(iter(CACHE)))
    return CACHE[name][1:]

@app.get('/health')
def health(): return {'status':'ok','device':DEVICE,'mode':'checkpoints_available' if registry() else 'demo','models':list(registry()),'corruptions':KINDS}

@app.get('/history')
def history():
    if os.getenv('HISTORY_ENABLED','0') != '1': return []
    with connect() as c: rows=c.execute('SELECT payload FROM history ORDER BY created DESC LIMIT 50').fetchall()
    return [json.loads(r[0]) for r in rows]

@app.get('/reports')
def reports():
    result=[]
    for f in sorted(REPORTS.glob('*.json'),key=lambda p:p.stat().st_mtime,reverse=True)[:30]:
        try:
            data=json.loads(f.read_text()); result.append({'id':f.stem,**data})
        except (ValueError,OSError,TypeError): continue
    return result

def predict(im,members,method,passes,confidence_min,entropy_max,energy_max,explain):
    m,k=members[0]; t=float(k['temperature']); x=transform()(im).unsqueeze(0).to(DEVICE)
    if DEVICE.startswith('cuda'): torch.cuda.synchronize()
    start=time.perf_counter()
    with torch.inference_mode():
        z=m(x); raw=z.softmax(-1)[0]; calibrated=(z/t).softmax(-1)[0]
        if method=='mc': samples=mc_probabilities(m,x,t,passes)
        elif method=='ensemble': samples=ensemble_probabilities([(model,float(ck['temperature'])) for model,ck in members],x)
        else: samples=calibrated[None,None,:]
        p,h,mi=summary(samples); p=p[0]; idx=int(p.argmax()); conf=float(p[idx]); ent=float(h[0]); e=float(energy(z,t)[0]); mutual=float(mi[0]); raw_idx=int(raw.argmax())
    if DEVICE.startswith('cuda'): torch.cuda.synchronize()
    latency=(time.perf_counter()-start)*1000; limit=float(k['energy_threshold']) if energy_max is None else energy_max
    output={'prediction':CLASSES[idx],'confidence':conf,'raw_prediction':CLASSES[raw_idx],'raw_confidence':float(raw[raw_idx]),'calibrated_primary_confidence':float(calibrated.max()),'entropy':ent,'mutual_information':mutual,'energy':e,'energy_threshold':limit,'latency_ms':latency,'temperature':t,'probabilities':dict(zip(CLASSES,p.tolist())),**decision(conf,ent,e,confidence_min,entropy_max,limit)}
    if explain:
        heat, attribution_method=attribution(m,k['architecture'],x,im,idx); output.update({'attribution':data_url(heat),'attribution_method':attribution_method+' (primary model)'})
    return output

@app.post('/analyze')
def analyze(file:UploadFile=File(...),model:str=Form('demo'),method:Literal['single','mc','ensemble']=Form('single'),corruption:str=Form('blur'),severity:int=Form(3,ge=0,le=5),passes:int=Form(10,ge=2,le=30),confidence_min:float=Form(.65,ge=0,le=1),entropy_max:float=Form(.65,ge=0,le=1),energy_max:float|None=Form(None),explain:bool=Form(True),seed:int=Form(42,ge=0,le=2147483647)):
    try:
        import math
        if energy_max is not None and not math.isfinite(energy_max): raise ValueError('Energy threshold must be finite')
        im=read_image(file.file.read(8*1024*1024+1)); im.thumbnail((768,768)); altered=corrupt(im,corruption,severity,seed)
    except (ValueError,UnidentifiedImageError,OSError,Image.DecompressionBombError) as e: raise HTTPException(400,str(e)) from e
    out={'id':str(uuid.uuid4()),'created':time.time(),'mode':'demo' if model=='demo' else 'trained','model':model,'method':method,'corruption':corruption,'severity':severity,'configuration':{'seed':seed,'passes':passes,'confidence_min':confidence_min,'entropy_max':entropy_max,'energy_override':energy_max,'explain':explain},'original_image':data_url(im),'stressed_image':data_url(altered),'original_diagnostics':diagnostics(im),'stressed_diagnostics':diagnostics(altered),'original':None,'stressed':None}
    if model!='demo':
        with LOCK:
            primary=get_model(model); members=[primary]
            if method=='ensemble':
                others=[n for n in registry() if n!=model and n.startswith(primary[1]['architecture']+'-')]
                if not others: raise HTTPException(409,'Train at least two independent seeds of this architecture for an ensemble')
                members += [get_model(n) for n in others[:2]]
                if len({k['seed'] for _,k in members})!=len(members): raise HTTPException(409,'Ensemble checkpoints must use distinct seeds')
            out['members']=[{'architecture':k['architecture'],'seed':k['seed']} for _,k in members]
            out['original']=predict(im,members,method,passes,confidence_min,entropy_max,energy_max,explain)
            out['stressed']=predict(altered,members,method,passes,confidence_min,entropy_max,energy_max,explain)
    compact={k:v for k,v in out.items() if k not in ('original_image','stressed_image')}
    for key in ('original','stressed'):
        if compact[key]: compact[key]={k:v for k,v in compact[key].items() if k!='attribution'}
    if os.getenv('HISTORY_ENABLED','0') != '1': return out
    with connect() as c:
        c.execute('INSERT INTO history VALUES (?,?,?)',(out['id'],out['created'],json.dumps(compact,allow_nan=False))); c.execute('DELETE FROM history WHERE id IN (SELECT id FROM history ORDER BY created DESC LIMIT -1 OFFSET 500)')
    return out
