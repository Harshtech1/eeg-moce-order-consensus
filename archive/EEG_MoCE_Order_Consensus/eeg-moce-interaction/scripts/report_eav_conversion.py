"""Summarize a completed conversion without suppressing quality review flags."""
import json, statistics, subprocess, sys
from pathlib import Path

def main():
    report=Path('reports/audit/released_code_full_v1')
    subprocess.run([sys.executable, 'scripts/verify_eav_conversion.py'], check=True)
    done=json.loads((report/'completion.json').read_text())
    rows=[json.loads(l) for l in (report/'manifest.jsonl').read_text().splitlines()]
    assert len(rows)==done['count']==4200
    assert len(done['per_subject'])==42 and set(done['per_subject'].values())=={100}
    assert set(done['class_counts'].values())=={840}
    folds=json.loads((report/'outer_folds.json').read_text())['folds'];seen=[]
    for f in folds:
        assert {x[0] for x in f['train']}.isdisjoint({x[0] for x in f['test']})
        seen.extend(tuple(x) for x in f['test'])
    assert len(seen)==len(set(seen))==4200
    times=[r['wall_seconds'] for r in rows]
    q=[r['quality'] for r in rows]
    disk={kind:sum(p.stat().st_size for p in (Path('data')/kind/'EAV/released_code_full_v1').rglob('*') if p.is_file()) for kind in ['interim','processed']}
    summary=dict(wall_seconds=done['elapsed_seconds'],video_seconds_mean=statistics.mean(times),video_seconds_max=max(times),
                 disk_bytes=disk,raw_rows_min=min(x['raw_rows'] for x in q),raw_rows_max=max(x['raw_rows'] for x in q),
                 success_min=min(x['success'] for x in q),success_mean=statistics.mean(x['success'] for x in q),
                 confidence_min=min(x['confidence'] for x in q),confidence_mean=statistics.mean(x['confidence'] for x in q),
                 failed_detection_frames=sum(x['failed_frames'] for x in q),quality_review_trials=len(done['quality_review']),
                 exclusions=0,per_subject=done['per_subject'],class_counts=done['class_counts'],folds_validated=10,
                 readiness=done['readiness'])
    (report/'report.json').write_text(json.dumps(summary,indent=2))
    (report/'REPORT.md').write_text('# Full EAV conversion\n\n'+
        f"Converted and loader-validated 4,200 trials across 42 subjects, 100 per subject and 840 per emotion. Exclusions: 0. Ten outer GroupKFold splits passed subject-disjointness and exactly-once test coverage.\n\nReadiness: **{done['readiness']}**. Quality flags require review before training.\n\n"+
        f"Measured wall time: {done['elapsed_seconds']/3600:.2f} hours. Mean video time: {statistics.mean(times):.2f} seconds. Full metrics are in report.json; individual failures/detection flags are in completion.json and manifest.jsonl.\n\n"+
        'Inner validation remains released sample-level StratifiedShuffleSplit; it is not subject-disjoint. Acquisition timing, physical EEG units and unspecified author transforms remain unresolved. Source amplitude scale and the approved first-20-second policy were preserved. No training was started.\n')

if __name__=='__main__':main()
