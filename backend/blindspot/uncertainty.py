import math
import torch
from torch import nn
import torch.nn.functional as F

def entropy(p):
    return -(p * p.clamp_min(1e-12).log()).sum(-1)

def energy(logits, temperature=1.):
    return -temperature * torch.logsumexp(logits / temperature, dim=-1)

def fit_temperature(logits, labels):
    logits=logits.detach().float(); labels=labels.detach()
    log_t = torch.zeros((),device=logits.device,requires_grad=True)
    opt = torch.optim.LBFGS([log_t],lr=.2,max_iter=50,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(); loss=F.cross_entropy(logits/log_t.clamp(-3,3).exp(),labels); loss.backward(); return loss
    opt.step(closure)
    return float(log_t.detach().clamp(-3,3).exp())

@torch.inference_mode()
def mc_probabilities(model,x,temperature=1.,passes=10):
    states=[(m,m.training) for m in model.modules()]
    model.eval()
    for m in model.modules():
        if isinstance(m,(nn.Dropout,nn.Dropout2d,nn.Dropout3d)):
            m.train()
        if isinstance(m,nn.MultiheadAttention): m.train()
    try: return torch.stack([(model(x)/temperature).softmax(-1) for _ in range(passes)])
    finally:
        for m, state in states: m.training=state

@torch.inference_mode()
def ensemble_probabilities(members,x):
    return torch.stack([(m(x)/t).softmax(-1) for m,t in members])

def summary(samples):
    p=samples.mean(0); h=entropy(p); expected=entropy(samples).mean(0)
    return p, h/math.log(p.shape[-1]), (h-expected).clamp_min(0)/math.log(p.shape[-1])

def decision(confidence, normalized_entropy, energy_score, confidence_min, entropy_max, energy_max):
    reasons=[]
    if confidence < confidence_min: reasons.append('Calibrated confidence below threshold')
    if normalized_entropy > entropy_max: reasons.append('Predictive entropy above threshold')
    if energy_max is not None and energy_score > energy_max: reasons.append('Energy exceeds ID validation threshold (possible OOD)')
    return {'accepted':not reasons,'risk':'high' if reasons else 'low','reasons':reasons or ['No configured rejection threshold was exceeded; correctness is not guaranteed.']}
