"""Frozen CPU probes on the pilot's fitting-side subjects only."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"round_03"))
from inner_pilot import ROOT,load_fit,HMultimodalNet,install_interaction_attention,fn
from nets.batchnorm import SPDBatchNormImpl

inputs=ROOT/"EEG_MoCE_Order_Consensus/author_inputs_v1"
pilot=inputs/"pilot_20261203"
protocol=json.loads((pilot/"protocol.json").read_text())
train,val=protocol["train"],protocol["validation"]
assert not set(train+val).intersection(protocol["outer_excluded"])
eeg,audio,video,y,sid,_=load_fit(inputs/"build_20261203",sorted(train+val))
mask=np.isin(sid,val)
mean,std=fn.compute_channel_stats(eeg[~mask])
features=[torch.from_numpy(x).double() for x in ((eeg[mask]-mean[:,None])/std[:,None],audio[mask],video[mask])]
del eeg,audio,video
roster=sorted(f"{s}_1" for s in range(1,43))
dom=torch.tensor([roster.index(f"{s}_1") for s in sid[mask]])
labels=torch.from_numpy(y[mask]).long()
results={}
for mode in protocol["mode_order"]:
    net=HMultimodalNet(eeg_chunk_size=2000,domains=torch.arange(42),device=torch.device("cpu"),dtype=torch.float64,
                       curvature_init=.5,curvature_prior_init=.3,curvature_lr_scale=1.).double()
    install_interaction_attention(net,mode)
    for layer in net.modules():
        if isinstance(layer,SPDBatchNormImpl):
            layer.running_mean_test=layer.running_mean_test.clone()
            layer.running_var_test=layer.running_var_test.clone()
    net.load_state_dict(torch.load(pilot/mode/"best_state.pt",map_location="cpu",weights_only=True))
    net.eval()
    layers=net.fusion_module.cross_attention_layers
    rows=[[],[]]
    before=[[],[]]
    hooks=[]
    def hook(i):
        def record(module,args,out):
            rows[i].append(out[...,1:].detach())
            before[i].append(args[0][...,1:].detach())
        return record
    for i,layer in enumerate(layers):
        hooks.append(layer.register_forward_hook(hook(i)))
    def score():
        logits=[]
        with torch.no_grad():
            for k in range(0,len(labels),20):
                sl=slice(k,k+20)
                logits.append(net(*(x[sl] for x in features),dom[sl])[0])
        return torch.cat(logits)
    ref=score()
    for h in hooks:
        h.remove()
    details=[]
    for data,orig in zip(rows,before):
        data=torch.cat(data)
        orig=torch.cat(orig)
        flat=data.flatten(0,1)
        ctr=flat-flat.mean(0)
        sv=torch.linalg.svdvals(ctr)
        prob=sv.square()/sv.square().sum()
        classmeans=torch.stack([data[labels==c].mean((0,1)) for c in range(5)])
        between=(classmeans[labels,None]-flat.mean(0)).square().sum()*3
        within=(data-classmeans[labels,None]).square().sum()
        def offdiag_cos(x):
            unit=F.normalize(x,dim=-1)
            return ((unit@unit.transpose(-2,-1)).sum((-2,-1))-3).mean().item()/6
        details.append(dict(rank=int((sv>sv[0]*1e-8).sum()),effective_rank=float((-torch.special.xlogy(prob,prob).sum()).exp()),
                           peer_cosine=offdiag_cos(data),input_peer_cosine=offdiag_cos(orig),
                           class_between_within=float(between/within),median_feature_variance=float(flat.var(0).median())))
    res=dict(layers=details)
    if mode=="upstream":
        from residual import ResidualAttention,spatial_chart,transported_log
        with torch.no_grad():
            r=layers[-1].manifold.k.sqrt()
            spatial=torch.cat(before[1])
            pts=torch.cat([(r.square()+spatial.square().sum(-1,keepdim=True)).sqrt(),spatial],-1)
            peers=torch.stack((pts.roll(1,1),pts.roll(-1,1)),dim=-2)
            anchor=pts.unsqueeze(-2)
            e=spatial_chart(peers,r)-spatial_chart(anchor,r)
            h=transported_log(anchor,peers,r)
            r1=ResidualAttention(layers[-1],"R1").weights(e,h,r)
            r3=ResidualAttention(layers[-1],"R3").weights(e,h,r)
            diff=(r1-r3).abs()[...,0,:].flatten()
            q=torch.tensor([.5,.9,.99,1.],dtype=diff.dtype)
            res["flat_unified_absolute_peer_weight_difference_quantiles"]=torch.quantile(diff,q).tolist()
            read1=(r1*e).sum(-2)
            read3=(r3*e).sum(-2)
            res["relative_read_difference_quantiles"]=torch.quantile(((read3-read1).norm(dim=-1)/read1.norm(dim=-1).clamp_min(1e-12)).flatten(),q).tolist()
            # Corrupt one encoded token by an RMS-matched tangent perturbation at the origin.
            g=torch.Generator().manual_seed(42)
            from geometry_attention import _exp_origin
            coords=spatial_chart(pts,r)
            stress=[]
            for m in range(3):
                changed=coords.clone()
                noise=torch.randn(changed[:,m].shape,dtype=changed.dtype,generator=g)
                changed[:,m]+=noise/noise.norm(dim=-1,keepdim=True)*coords[:,m].norm(dim=-1,keepdim=True)
                bad=_exp_origin(changed,r)
                others=torch.stack((bad.roll(1,1),bad.roll(-1,1)),dim=-2)
                fe=spatial_chart(others,r)-spatial_chart(bad.unsqueeze(-2),r)
                fh=transported_log(bad.unsqueeze(-2),others,r)
                rec={}
                for arm,clean in (("R1",r1),("R3",r3)):
                    new=ResidualAttention(layers[-1],arm).weights(fe,fh,r)
                    changes=[(new-clean)[:,(m+1)%3,0,:],(new-clean)[:,(m-1)%3,1,:]]
                    rec[arm]=torch.stack(changes).mean().item()
                stress.append(rec)
            res["mean_weight_change_for_corrupted_peer_EEG_audio_video"]=stress
    if mode!="upstream":
        other="matched_mass" if mode=="order_consensus" else "order_consensus"
        for layer in layers:
            layer.mode=other
        alt=score()
        for layer in layers:
            layer.mode=mode
        res.update(changed_argmax=int((alt.argmax(1)!=ref.argmax(1)).sum()),max_abs_logit_change=float((alt-ref).abs().max()),
                   mean_abs_logit_change=float((alt-ref).abs().mean()),median_top2_margin=float(ref.topk(2).values.diff(dim=1).abs().median()))
        # Isolate the derivative of the signed redistribution beyond the one-step read.
        gradients=[]
        for i,layer in enumerate(layers):
            x=torch.cat(before[i])[:100]
            pts=torch.cat([(layer.manifold.k+x.square().sum(-1,keepdim=True)).sqrt(),x],-1)
            p,a,b=layer._prepare(pts)
            from order_consensus_attention import path_attention
            base=path_attention(p,a,b,"one_step")
            state=layer._weights(p,a,b,layer.diagonal_prior.softmax(-1))
            loss=(state-base).square().sum(-1).mean()
            grad,=torch.autograd.grad(loss,layer.transition.weight)
            gradients.append(float(grad.norm()))
        res["transition_gradient_of_mean_squared_correction"]=gradients
        # Decompose the CE derivative at the same forward point into one-step and correction paths.
        from unittest.mock import patch
        from contextlib import ExitStack
        selected=[int(torch.nonzero((dom==d)&(labels==k))[0]) for d in dom.unique() for k in range(5)]
        cache=[]
        def observing(original):
            def wrapped(p,a,b,ref):
                state=original(p,a,b,ref)
                base=path_attention(p,a,b,"one_step")
                cache.append((state,base))
                return state
            return wrapped
        with ExitStack() as stack:
            for layer in layers:
                stack.enter_context(patch.object(layer,"_weights",observing(layer._weights)))
            logits=net(*(a[selected] for a in features),dom[selected])[0]
        loss=F.cross_entropy(logits,labels[selected])
        res["transition_ce_local_gradients"]=[]
        for layer,(state,base) in zip(layers,cache):
            upstream=torch.autograd.grad(loss,state,retain_graph=True)[0].detach()
            parts={}
            for name,z in (("total",state),("one_step",base),("correction",state-base)):
                jac=torch.autograd.grad(z,layer.transition.weight,grad_outputs=upstream,retain_graph=True)[0]
                parts[name]=jac.norm().item()
            res["transition_ce_local_gradients"].append(parts)
    results[mode]=res
(HERE/"probe.json").write_text(json.dumps(results,indent=2)+"\n")
