"""Dimensionless read-change on aligned and non-collinear frozen-key fixtures."""
from pathlib import Path
import sys
import torch
from replay import summarize_geometry
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"eeg-moce-interaction/scripts"))
import geometry_attention as geometry

torch.manual_seed(42)
dtype=torch.float64
axis=torch.nn.functional.normalize(torch.randn(64,128,dtype=dtype))
orth=torch.randn_like(axis)
orth=torch.nn.functional.normalize(orth-(orth*axis).sum(-1,keepdim=True)*axis)
print("radius,norm,angle_deg,median_relative_read_change")
for radius in (.5,1.,4.):
    r=torch.tensor(radius,dtype=dtype)
    for norm in (.1,1.,2.):
        for angle in (0,45,90):
            a=torch.deg2rad(torch.tensor(angle,dtype=dtype))
            points=norm*torch.stack((axis,.6*axis,axis*a.cos()+orth*a.sin()),dim=1)
            stats=summarize_geometry(geometry._exp_origin(points,r),r,geometry)
            print(radius,norm,angle,float(stats[...,2].median()),sep=",")
