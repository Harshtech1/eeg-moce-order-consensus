"""Baseline-preserving residual at the second, equal-width Lorentz fusion layer."""
import torch
from torch import nn


def spatial_chart(x,r):
    s=x[...,1:]
    z=s.norm(dim=-1,keepdim=True)/r
    return s*torch.where(z<1e-5,1-z.square()/6,z.asinh()/z.clamp_min(1e-12))


def transported_log(x,y,r):
    """Spatial components at the origin after PT from x of Log_x(y)."""
    dif=y-x
    a=((dif[...,1:].square().sum(-1,keepdim=True)-dif[...,:1].square())/(2*r.square())).clamp_min(0)
    safe=a.clamp_min(1e-8)
    factor=torch.where(a<1e-6,1-a/3+2*a.square()/15,(1+safe).acosh()/(safe*(2+safe)).sqrt())
    v=factor*(dif-a*x)
    return v[...,1:]-v[...,:1]*x[...,1:]/(r+x[...,:1])


def update(y,u,r):
    """Transport a bounded origin vector to y and exponentiate with analytic zero limit."""
    u=u/(1+16*u.square().sum(-1,keepdim=True)/r.square()).sqrt()
    t=(u*y[...,1:]).sum(-1,keepdim=True)/r
    w=torch.cat((t,u+t*y[...,1:]/(r+y[...,:1])),-1)
    z=u.norm(dim=-1,keepdim=True)/r
    sinhc=torch.where(z<1e-5,1+z.square()/6,z.sinh()/z.clamp_min(1e-12))
    return y+2*(z/2).sinh().square()*y+sinhc*w


class ResidualAttention(nn.Module):
    def __init__(self,base,mode):
        super().__init__()
        self.base=base
        self.mode=mode
        self.scale=nn.Parameter(base.base_temperature.new_zeros(base.out_channels))

    def weights(self,flat,curved,r):
        if self.mode=="R0":
            return torch.full_like(flat,.5)
        if self.mode=="R2":
            cost=(curved/r).square()
        else:
            cost=(flat/r).square()
            if self.mode=="R3":
                delta=((curved-flat)/r).square()
                cost=cost+(1+cost/(1+cost))*delta
        return (-torch.log1p(cost)).softmax(dim=-2)

    def forward(self,modalities,curvatures,return_attn=False,verify_manifold=False):
        result=self.base(modalities,curvatures,return_attn=return_attn,verify_manifold=verify_manifold)
        y=result[0] if return_attn else result
        r=self.base.manifold.k.sqrt()
        q=modalities.unsqueeze(-2)
        peers=torch.stack([modalities.roll(1,1),modalities.roll(-1,1)],dim=-2)
        x=spatial_chart(q,r)
        flat=spatial_chart(peers,r)-x
        curved=transported_log(q,peers,r) if self.mode in ("R2","R3") else None
        weights=self.weights(flat,curved,r)
        tether=x.squeeze(-2)-spatial_chart(y,r)
        u=self.scale.tanh()*(tether+(weights*flat).sum(-2))
        out=update(y,u,r)
        if verify_manifold:
            ok,msg=self.base.manifold.check_on_manifold(out.flatten(0,1),atol=1e-5,rtol=1e-5)
            if not ok or not (out[...,0]>0).all():
                raise ValueError(msg or "Nonpositive Lorentz time")
        return (out,result[1]) if return_attn else out


def install(model,mode):
    if mode not in ("B0","R0","R1","R2","R3"):
        raise ValueError(mode)
    layers=model.fusion_module.cross_attention_layers
    if isinstance(layers[-1],ResidualAttention):
        raise ValueError("Install on a fresh B0")
    if mode!="B0":
        assert layers[-1].in_channels==layers[-1].out_channels
        layers[-1]=ResidualAttention(layers[-1],mode)
    return model
