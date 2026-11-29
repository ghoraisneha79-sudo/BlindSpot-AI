import numpy as np
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,roc_auc_score,roc_curve

def classification(p,y,bins=15):
    p=np.asarray(p); y=np.asarray(y); conf=p.max(1); pred=p.argmax(1); correct=(pred==y)
    rows=[]; ece=0.
    for i in range(bins):
        lo=i/bins; hi=(i+1)/bins; mask=(conf>=lo)&((conf<hi) if i<bins-1 else (conf<=hi))
        if mask.any():
            a=float(correct[mask].mean()); c=float(conf[mask].mean()); n=int(mask.sum()); ece+=n/len(y)*abs(a-c)
            rows.append({'confidence':c,'accuracy':a,'count':n})
    order=np.argsort(-conf,kind='stable'); risks=np.cumsum(~correct[order])/np.arange(1,len(y)+1)
    indices=np.unique(np.linspace(0,len(y)-1,min(100,len(y)),dtype=int))
    return {'samples':len(y),'accuracy':float(accuracy_score(y,pred)), 'f1_macro':float(f1_score(y,pred,labels=list(range(p.shape[1])),average='macro',zero_division=0)), 'ece':ece,'brier':float(np.mean(np.sum((p-np.eye(p.shape[1])[y])**2,axis=1))), 'confusion_matrix':confusion_matrix(y,pred,labels=list(range(p.shape[1]))).tolist(),'reliability':rows,'risk_coverage':[{'coverage':float((i+1)/len(y)),'risk':float(risks[i])} for i in indices], 'aurc':float(risks.mean())}

def ood_metrics(id_scores,ood_scores):
    scores=np.r_[id_scores,ood_scores]; labels=np.r_[np.zeros(len(id_scores)),np.ones(len(ood_scores))]; fpr,tpr,_=roc_curve(labels,scores)
    return {'auroc':float(roc_auc_score(labels,scores)),'fpr95':float(fpr[np.flatnonzero(tpr>=.95)[0]]),'positive_class':'OOD'}
