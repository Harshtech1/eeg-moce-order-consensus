"""Portable nine-trial extraction; preserves unmodified OpenFace CSVs."""
import argparse, hashlib, json, os, subprocess
from pathlib import Path

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--binary',type=Path,required=True)
    p.add_argument('--raw-root',type=Path,default=Path('data/raw/EAV/EAV'))
    p.add_argument('--manifest',type=Path,default=Path('data/interim/EAV/exploratory_pilot_v1/manifest.jsonl'))
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    binary=a.binary.resolve(); records=[]
    rows=[json.loads(l) for l in a.manifest.read_text().splitlines()]
    assert len(rows)==9
    for r in rows:
        dest=(a.out/r['subject_id']/str(r['trial_id'])).resolve();dest.mkdir(parents=True)
        source=(a.raw_root/r['video_mp4']).resolve()
        cmd=[str(binary),'-f',str(source),'-out_dir',str(dest),'-aus']
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        with (dest/'extraction.log').open('w') as log:
            subprocess.run(cmd,cwd=binary.parent,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        csv=list(dest.glob('*.csv'));assert len(csv)==1
        records.append(dict(subject_id=r['subject_id'],trial_id=r['trial_id'],source=r['video_mp4'],
                            source_sha256=sha(source),csv=str(csv[0]),csv_sha256=sha(csv[0]),command=cmd))
        print(r['subject_id'],r['trial_id'],flush=True)
    (a.out/'extraction_manifest.json').write_text(json.dumps(dict(binary=str(binary),binary_sha256=sha(binary),records=records),indent=2))

if __name__=='__main__':main()
