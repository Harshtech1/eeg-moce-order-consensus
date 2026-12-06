"""Run the frozen pilot trainer with a fixed split and separate initialization seed."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

here=Path(__file__).resolve().parent
audit=here.parents[1]/"research_audit"
sys.path.insert(0,str(audit/"round_05"))
from residual import install
import seeded_pilot

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("inputs",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("arm",choices=("B0","R0","R1","R2","R3"))
    p.add_argument("seed",type=int)
    args=p.parse_args()
    argv=[sys.argv[0],str(args.inputs),str(args.dest),"--mode","upstream"]
    with patch.object(sys,"argv",argv),patch.object(seeded_pilot,"install_interaction_attention",lambda m,_:install(m,args.arm)):
        seeded_pilot.main(args.seed)
    path=args.dest/"summary.json"
    report=json.loads(path.read_text())
    report.update(mode=args.arm,fusion_layer=2 if args.arm!="B0" else None)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2))
    tmp.replace(path)
