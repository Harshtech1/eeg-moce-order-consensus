"""CPU frozen-routing diagnostic on constructed latent triples with unseen subject offsets."""
import sys
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

scripts=Path(__file__).resolve().parents[2]/"eeg-moce-interaction/scripts"
sys.path.insert(0,str(scripts))
from order_consensus_attention import path_attention

def fixture(rng, case):
    n=1200
    groups=np.repeat(np.arange(30),40)
    signs=rng.choice([-1.,1.],(n,3))
    y=signs[:,0]>0
    x=rng.normal(0,.6,(n,3,8))
    x[:,:,0]+=signs
    if case=="redundant":
        x[:,:,0]+=2*signs[:,:1]
    if case=="complement":
        y=signs.prod(1)>0
    if case=="conflict":
        x[:,1,0]+=2*signs[:,0]
        x[:,2,0]-=3*signs[:,0]
    if case.startswith(("noise","absent")):
        m=int(case[-1])
        x[:,:,0]+=signs[:,:1]
        x[:,m]=rng.normal(0,4,(n,8)) if case.startswith("noise") else 0.
    if case=="shift":
        x+=rng.normal(0,1.4,(30,3,8))[groups]
    if case in ("tree","mixed"):
        # Prefix embedding of a binary tree. Ancestors shared by leaf descendants.
        parent=(signs[:,0]>0).astype(int)
        child=(signs[:,1]>0).astype(int)
        x[np.arange(n),1,1+parent]+=2
        x[np.arange(n),2,3+2*parent+child]+=2
        y=(child==1) if case=="tree" else ((child==1)^(signs[:,2]>0))
    return torch.from_numpy(x),y,groups

def main():
    torch.set_num_threads(2)
    rng=np.random.default_rng(42)
    w=torch.from_numpy(rng.normal(0,.35,(8,64)))
    ref=torch.eye(8,dtype=w.dtype)*np.log(7)
    print("fixture,euclidean,hyperbolic,one_step,matched_mass,order_consensus")
    for case in ["redundant","complement","conflict","noise0","noise1","noise2","absent0","absent1","absent2","shift","tree","mixed"]:
        x,y,s=fixture(rng,case)
        p=x.softmax(-1)
        kernels=((x@w).reshape(-1,3,8,8)+ref).softmax(-1)
        a,b=x.roll(1,1),x.roll(-1,1)
        peers=torch.stack([a,b],dim=2)
        flat=((x[:,:,None]*peers).sum(-1)/np.sqrt(8)).softmax(-1)
        def lift(z):
            return torch.cat(((1+z.square().sum(-1,keepdim=True)).sqrt(),z),-1)
        q=lift(x)[:,:,None]
        v=lift(peers)
        ip=q[...,0]*v[...,0]-(q[...,1:]*v[...,1:]).sum(-1)
        hyp=(-ip.clamp_min(1).acosh().square()).softmax(-1)
        center=(hyp.unsqueeze(-1)*v).sum(2)
        center=center/(center[...,:1].square()-center[...,1:].square().sum(-1,keepdim=True)).sqrt()
        reads=[(flat.unsqueeze(-1)*peers).sum(2),center[...,1:]]
        reads.extend(path_attention(p,kernels.roll(1,1),kernels.roll(-1,1),mode,ref.softmax(-1))
                     for mode in ("one_step","matched_mass","order_consensus"))
        metrics=[]
        for r in reads:
            z=r.flatten(1).numpy()
            mu,sd=z[s<20].mean(0),z[s<20].std(0).clip(1e-8)
            z=(z-mu)/sd
            head=LogisticRegression(max_iter=500).fit(z[s<20],y[s<20])
            metrics.append(f1_score(y[s>=20],head.predict(z[s>=20]),average="macro"))
        print(case,*[f"{m:.4f}" for m in metrics],sep=",")
if __name__=="__main__":
    main()
