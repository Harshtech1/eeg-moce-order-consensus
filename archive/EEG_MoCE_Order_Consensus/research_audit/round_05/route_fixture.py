"""Quantify fixed-input geometry and reliability in the residual scorer, CPU only."""
import json
from pathlib import Path
import torch
from residual import ResidualAttention,spatial_chart,transported_log

torch.manual_seed(42)
dtype=torch.float64
t=torch.randn(24,3,8,dtype=dtype)
class Base(torch.nn.Module):
    out_channels=8
    def __init__(self):
        super().__init__()
        self.base_temperature=torch.ones((),dtype=dtype)

def differences(t,r):
    z=t.norm(dim=-1,keepdim=True)/r
    x=torch.cat((r*z.cosh(),t*z.sinh()/z.clamp_min(1e-12)),dim=-1)
    q=x.unsqueeze(-2)
    peers=torch.stack((x.roll(1,1),x.roll(-1,1)),dim=-2)
    flat=spatial_chart(peers,r)-spatial_chart(q,r)
    curved=transported_log(q,peers,r)
    w=[ResidualAttention(Base(),mode).weights(flat,curved,r) for mode in ("R1","R3")]
    for value in w:
        torch.testing.assert_close(value.sum(-2),torch.ones_like(value[...,0,:]))
    return (curved-flat).abs().max().item(),(w[0]-w[1]).abs().max().item()
axis=torch.nn.functional.normalize(torch.randn(24,1,8,dtype=dtype),dim=-1)
cases={}
for name,data,r in [("collinear",axis*torch.tensor([.2,.4,-.6]).view(1,3,1),1.),("curved",t*.4,1.),("flat_limit",t*.4,1000.)]:
    cases[name]=differences(data,torch.tensor(r,dtype=dtype))
assert cases["collinear"][1]<1e-12 and cases["curved"][1]>1e-5 and cases["flat_limit"][1]<1e-10
print(json.dumps(cases,indent=2))
