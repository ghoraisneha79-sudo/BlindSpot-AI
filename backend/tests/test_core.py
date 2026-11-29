import io
import numpy as np
import torch
from PIL import Image
from fastapi.testclient import TestClient
from blindspot import api
from blindspot.models import build_model,NAMES,load_model
from blindspot.uncertainty import entropy,energy,decision,mc_probabilities,summary,fit_temperature
from blindspot.stress import corrupt,diagnostics,KINDS
from blindspot.metrics import classification,ood_metrics
from blindspot.explain import attribution

torch.set_num_threads(1)

def test_metrics():
    p=np.array([[.9,.1],[.2,.8],[.6,.4]]); r=classification(p,[0,1,1]); assert abs(r['accuracy']-2/3)<1e-8; assert r['ece']>0; assert r['confusion_matrix']==[[1,0],[1,1]]; assert ood_metrics([-5,-4],[1,2])['auroc']==1

def test_uncertainty():
    assert entropy(torch.tensor([[1.,0.]])).item()==0
    assert energy(torch.tensor([[10.,0.]])).item()<energy(torch.tensor([[0.,0.]])).item()
    assert not decision(.2,.8,1,.5,.5,0)['accepted']
    assert decision(.9,.2,-5,.5,.5,0)['accepted']
    z=torch.tensor([[9.,0.],[9.,0.],[0.,9.],[0.,9.]]); y=torch.tensor([0,1,0,1]); assert fit_temperature(z,y)>1

def test_models_and_attribution():
    x=torch.randn(1,3,32,32); im=Image.new('RGB',(80,60),'red')
    for name in NAMES:
        m=build_model(name).eval(); assert m(x).shape==(1,10)
        samples=mc_probabilities(m,x,passes=3); p,h,mi=summary(samples); assert p.shape==(1,10) and 0<=h.item()<=1.00001 and mi.item()>=0; assert not m.training
        heat,method=attribution(m,name,x,im,0); assert heat.size==im.size and method

def test_corruption():
    im=Image.new('RGB',(30,30),'white'); assert diagnostics(corrupt(im,'darkness',5))['brightness']<.2
    for k in KINDS: assert corrupt(im,k,3).size==im.size
    assert np.array_equal(np.asarray(corrupt(im,'noise',4,10)),np.asarray(corrupt(im,'noise',4,10)))

def test_api(tmp_path,monkeypatch):
    monkeypatch.setattr(api,'DB',tmp_path/'db.sqlite'); monkeypatch.setattr(api,'CHECKPOINTS',tmp_path/'checkpoints'); monkeypatch.setattr(api,'REPORTS',tmp_path/'reports')
    client=TestClient(api.app); b=io.BytesIO(); Image.new('RGB',(64,64),'white').save(b,'PNG'); data=b.getvalue(); files={'file':('image.png',data,'image/png')}
    assert client.get('/health').json()['mode']=='demo'
    r=client.post('/analyze',files=files,data={'corruption':'darkness'}); assert r.status_code==200; j=r.json(); assert j['original'] is None and j['mode']=='demo'; assert len(client.get('/history').json())==1; assert client.get('/reports').json()==[]
    assert client.post('/analyze',files=files,data={'model':'resnet18-42'}).status_code==409
    assert client.post('/analyze',files={'file':('x.png',b'bad','image/png')}).status_code==400
    assert client.post('/analyze',files=files,data={'severity':9}).status_code==422

def test_checkpoint_rejects_untrained(tmp_path):
    import pytest
    path=tmp_path/'bad.pt'; torch.save({'format_version':1,'trained_steps':0},path)
    with pytest.raises(ValueError): load_model(path)

def test_trained_inference_contract(tmp_path,monkeypatch):
    # Synthetic one-step fixture solely to exercise checkpoint loading and API wiring.
    # Not a trained CIFAR model and never included in release artifacts.
    root=tmp_path/'checkpoints'; root.mkdir(); monkeypatch.setattr(api,'CHECKPOINTS',root); monkeypatch.setattr(api,'DB',tmp_path/'history.db'); monkeypatch.setattr(api,'CACHE',{}); monkeypatch.setattr(api,'DEVICE','cpu')
    for seed in (42,43):
        torch.manual_seed(seed); m=build_model('resnet18'); m.train(); opt=torch.optim.SGD(m.parameters(),lr=.001); loss=torch.nn.functional.cross_entropy(m(torch.randn(2,3,32,32)),torch.tensor([0,1])); loss.backward(); opt.step()
        torch.save({'format_version':1,'trained_steps':1,'architecture':'resnet18','seed':seed,'temperature':1.,'energy_threshold':-1.,'state_dict':m.state_dict()},root/f'resnet18-{seed}.pt')
    b=io.BytesIO(); Image.new('RGB',(48,48),'blue').save(b,'PNG'); files={'file':('x.png',b.getvalue(),'image/png')}; c=TestClient(api.app)
    for method in ('single','mc','ensemble'):
        r=c.post('/analyze',files=files,data={'model':'resnet18-42','method':method,'passes':2}); assert r.status_code==200,r.text[:300]; j=r.json(); assert j['mode']=='trained'; assert abs(sum(j['stressed']['probabilities'].values())-1)<1e-5; assert j['original']['attribution'].startswith('data:image/png;base64,')
    assert len(c.get('/history').json())==3; assert 'attribution' not in c.get('/history').json()[0]['original']
