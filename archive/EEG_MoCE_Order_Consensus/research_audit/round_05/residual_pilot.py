"""Opt-in R0–R3 pilot using the Round 3 split and trainer. Future GPU approval required."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

from residual import install
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"round_03"))
import inner_pilot

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--mode",required=True,choices=("R0","R1","R2","R3"))
    args=p.parse_args()
    # The common runner's upstream arm bypasses path-specific counterfactuals.
    # Write an explicit mode receipt after the shared pilot completes.
    import json
    argv=[sys.argv[0],str(args.inputs),str(args.output),"--mode","upstream"]
    with patch.object(sys,"argv",argv),patch.object(inner_pilot,"install_interaction_attention",lambda m,_:install(m,args.mode)):
        inner_pilot.main()
    path=args.output/"summary.json"
    report=json.loads(path.read_text())
    report.update(mode=args.mode,fusion_layer=2)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2))
    tmp.replace(path)
