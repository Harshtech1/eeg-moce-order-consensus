import csv
import hashlib
import json
import statistics as stats
import sys
import textwrap
from collections import Counter, defaultdict
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

root = Path.cwd()
project = Path("EEG_MoCE_Order_Consensus")
audit = project / "research_audit/round_05"
sys.path.insert(0, str(audit.resolve()))
from make_professor_workbook import xml_cell, STYLES

corrected, control, novelty = "Corrected B0", "5 fps baseline", "Order Consensus"
paths = {
    corrected: project / "author_inputs_v1/baseline_corrected_seed42",
    control: Path("EEG-MoCE/experiments/eav_reproduction/controlled_5fps_full_v1"),
    novelty: project / "eeg-moce-interaction/experiments/eav_interaction/5fps/order_consensus/seed42",
}
manifest = Path("EEG-MoCE/reports/audit/released_code_full_v1/manifest.jsonl")
classes = ["Neutral", "Sadness", "Anger", "Happiness", "Calmness"]
archived_classes = ["Neutral", "Anger", "Calmness", "Sadness", "Happiness"]
read = lambda p: json.loads(p.read_text())
load_csv = lambda p: list(csv.DictReader(p.read_text().splitlines()))
expected = {(int(r["subject_id"][7:]), r["trial_id"]):r["emotion"]
            for r in map(json.loads,manifest.read_text().splitlines())}
assert len(expected) == 4200
phases = ["Pre", "Post"]
subjects = list(range(1,43))
metrics = {}
class_scores = {}
summaries = {}
pair_keys = {}
fold_of = {}

for name, folder in paths.items():
    labels = classes if name == corrected else archived_classes
    matrices = defaultdict(lambda: np.zeros((5,5),dtype=int))
    seen = {}
    for f in range(10):
        fold = folder / f"fold_{f:02d}"
        receipt = read(fold / "complete.json")
        if name != novelty:
            fold = fold / receipt["attempt"]
            receipt = receipt["sha256"]
        for fn in ["summary.json", "predictions.csv", "best_state.pt"]:
            assert hashlib.sha256((fold/fn).read_bytes()).hexdigest() == receipt[fn]
        sm = read(fold/"summary.json")
        assert sm["status"] == "passed" and sm["seed"] == 42 and sm["fold"] == f
        assert not sm["data"]["test_overlap_train"] and not sm["data"]["test_overlap_validation"]
        summaries[name,f] = sm
        for r in load_csv(fold/"predictions.csv"):
            s,trial = int(r["subject"]),int(r["trial_id"])
            key = (s,trial)
            assert int(r["fold"]) == f and key not in seen
            assert fold_of.setdefault(s,f) == f
            true = labels[int(r["y_true"])]
            assert expected[key] == true
            seen[key] = (f,true)
            for phase, field in zip(phases,["y_pred_pre_adaptation","y_pred"]):
                matrices[s,phase][classes.index(true),classes.index(labels[int(r[field])])] += 1
    assert seen.keys() == expected.keys()
    pair_keys[name] = seen
    for s in subjects:
        for phase in phases:
            cm = matrices[s,phase]
            assert (cm.sum(1) == 20).all()
            recall = 100*cm.diagonal()/cm.sum(1)
            f1 = 200*cm.diagonal()/(cm.sum(0)+cm.sum(1))
            metrics[name,s,phase] = [float(recall.mean()),float(f1.mean())]
            class_scores[name,s,phase] = (recall,f1)
        saved = next(d for d in summaries[name,fold_of[s]]["subject_metrics"] if d["subject"] == s)
        assert np.allclose(metrics[name,s,"Post"],[100*saved["balanced_accuracy"],100*saved["macro_f1"]],atol=1e-9,rtol=0)
assert pair_keys[control] == pair_keys[novelty] == pair_keys[corrected]
for k, v in read(paths[novelty]/"provenance.json")["files"].items():
    if k in read(paths[control]/"provenance.json")["files"]:
        assert v == read(paths[control]/"provenance.json")["files"][k]
for row in load_csv(paths[corrected]/"subject_metrics.csv"):
    for phase in phases:
        assert np.allclose(metrics[corrected,int(row["subject"]),phase],
            [100*float(row[phase.lower()+"_"+col]) for col in ["ba","f1"]])

def scores(n,p,i,ids=subjects):
    return [metrics[n,s,p][i] for s in ids]

def means(n,p,ids=subjects):
    return [stats.mean(scores(n,p,i,ids)) for i in range(2)]

paper = [75.88,75.47]
b = means(corrected,"Post")
c = means(control,"Post")
o = means(novelty,"Post")
diff = lambda a,b: [x-y for x,y in zip(a,b)]
wins = lambda p,i: sum(metrics[novelty,s,p][i] > metrics[control,s,p][i]+1e-9 for s in subjects)
ties = lambda p,i: sum(abs(metrics[novelty,s,p][i]-metrics[control,s,p][i]) < 1e-9 for s in subjects)
params = {summaries[novelty,f]["model_config"]["trainable_parameters"] for f in range(10)}
ref_params = {int(r["parameters"]) for r in load_csv(audit/"BASELINE_FOLD_RESULTS.csv")}
assert params == {95627} and ref_params == {186702}
sheets = []
def add(name,title,subtitle,headers,widths,rows):
    rows = list(rows)
    assert all(len(r)==len(headers)==len(widths) for r in rows)
    sheets.append((name,title,subtitle,headers,widths,rows))

add("Briefing","Does Order Consensus improve emotion recognition?",
    "EAV speaking trials  •  42 participants  /  4,200 trials  /  10 held-out folds  /  seed 42",
    ["Question","Finding","Evidence"],[32,56,72],[
    ["Did training work?","Yes. All ten novelty folds completed.","Each participant contributed 100 held-out predictions before and after adaptation. All 10 sets of novelty predictions, summaries and checkpoints match their completion receipts."],
    ["Did the new fusion improve prediction?","No gain in this experiment. The same-input baseline scored higher.",
     f"After adaptation, macro-F1 was {o[1]:.2f}% versus {c[1]:.2f}% ({o[1]-c[1]:+.2f} points). Order Consensus scored higher for {wins('Post',1)} of 42 participants."],
    ["What about new participants before adaptation?","The proposed fusion also scored lower on the primary development metric.",
     f"Pre-adaptation macro-F1 was {means(novelty,'Pre')[1]:.2f}% versus {means(control,'Pre')[1]:.2f}% with the same 5 fps inputs."],
    ["Did we reproduce the paper’s main EAV result?","The corrected baseline closely reproduced both published means.",
     f"Post-adaptation balanced accuracy was {b[0]:.2f}% versus 75.88%. Macro-F1 was {b[1]:.2f}% versus 75.47%. Our EEG normalization and inner validation split differ from the author's clarification."],
    ["What changed in the model?","All models use brain signals, audio and facial movement. Order Consensus changes how they are combined.",
     "The proposed fusion shifts attention when the two other inputs agree in both processing orders. Both 5 fps models used the same input preparation. Corrected B0 used author-preprocessed EEG/audio and the last 603 native video frames."],
    ["Where was there a gain?","The model used fewer trainable parameters.",
     f"95,627 versus 186,702 in the original architecture, a {(1-95627/186702)*100:.1f}% reduction. The accuracy–size trade-off was observed at one training seed."],
    ["What can we report?","A close baseline reproduction and a smaller fusion model with lower mean recognition scores.",
     "The controlled pilot also favored Matched Mass. An isolated full-cohort test of the order rule would require Matched Mass on the same inputs. A full Order Consensus evaluation with the corrected author inputs is still open."],
])

summary_rows=[]
for p in phases:
    if p == "Post":
        summary_rows.append(["Zhou et al. • Table 4",p,*[paper[0],8.31,paper[1],8.66],"Published EAV reference"])
    for n in paths:
        summary_rows.append([n,p,*[z for i in range(2) for z in (stats.mean(scores(n,p,i)),stats.stdev(scores(n,p,i)))],
                             {corrected:"Paper reproduction",control:"Same-input reference for novelty",novelty:"5 fps fusion experiment"}[n]])
add("Scores","EAV recognition scores","Equal weight per participant. SD measures variation across participants. Scores and SD are in percentage units.",
    ["Model","Adaptation","BA mean (%)","BA SD","Macro-F1 mean (%)","Macro-F1 SD","Interpretation"],[29,16,18,14,22,17,40],summary_rows)

pairs=[]
for p in phases:
    for i,metric in enumerate(["Balanced accuracy","Macro-F1"]):
        w,t=wins(p,i),ties(p,i)
        pairs.append([novelty,control,p,metric,means(novelty,p)[i]-means(control,p)[i],w,t,42-w-t,"Same trials, input pipeline and seed"])
for test,ref_label,ref in [(corrected,"Paper",paper),(novelty,"Paper",paper),(novelty,corrected,b)]:
    for i,metric in enumerate(["Balanced accuracy","Macro-F1"]):
        pairs.append([test,ref_label,"Post",metric,means(test,"Post")[i]-ref[i],None,None,None,
                      "Mean comparison only; preprocessing or protocol differs"])
add("Differences","How much did performance change?","Differences are test model minus reference, in percentage points. Participant counts refer to the same-input model comparison.",
    ["Test model","Reference","Phase","Metric","Difference (pp)","Higher (n)","Tied (n)","Lower (n)","Comparison"],[21,20,11,22,18,15,15,15,42],pairs)
add("Inputs and fusion","What each model receives and computes","AU = facial action unit, an OpenFace feature measuring visible facial movement. The two 5 fps runs share the same historical inputs and outer folds.",
    ["Component","Corrected B0 • reproduction","5 fps baseline • control","Order Consensus • novelty"],[28,51,50,50],[
    ["EEG • brain signals","Author EEG script. 30 channels × 2,000 samples at 100 Hz.","Historical EEG conversion from source units. 30 channels × 2,000 samples.","Same EEG files as the 5 fps baseline."],
    ["Audio • speech","Author log-mel spectrogram. 128 bands × 1,024 frames. Padding at −80 dB.","Historical first-20-second crop and log-mel conversion with different window, hop and padding.","Same audio files as the 5 fps baseline."],
    ["Video • facial movements","Last 603 native-rate AU frames, as clarified by Runhe Zhou.","First 20 seconds at 5 fps. 100 AU rows and 503 leading zero rows.","Same video inputs as the 5 fps baseline."],
    ["Fusion • combining inputs","Authors’ original curvature-based multimodal attention.","Authors’ original attention on the 5 fps inputs.","Two cross-modal attention layers replaced. Each input consults the other two and shifts extra weight where both orderings agree."],
    ["EEG normalization","Inner-training trials only.","Training and validation trials combined.","Training and validation trials combined."],
    ["Evaluation","Subject-disjoint outer folds. Each held-out subject is evaluated before and after unlabeled normalization refit.","Same outer participants. Inner validation is stratified by class. Training and validation participants may overlap.","Same 5 fps driver, split settings and unlabeled adaptation procedure."],
    ["Class index 0 through 4",", ".join(classes),", ".join(archived_classes),"Same order as the 5 fps baseline. Class comparisons use emotion names verified against the trial manifest."],
    ["Author clarifications","Use the last 603 frames. The paper’s 5 fps statement was a typo. Use subject means after adaptation.","The author specified combined training/validation EEG statistics and inner stratification by subject-domain and label.","This run evaluates a separate 5 fps protocol. A full author-input run would answer a different question."],
])
add("By modality","Paper Table 10 and the local multimodal results",
    "The paper reports single-input ablations. The three completed local runs shown here use all inputs. Empty local cells mean a single-input result is unavailable in these runs.",
    ["Inputs","Paper BA (%)","Paper F1 (%)","Corrected B0 BA (%)","Corrected B0 F1 (%)","5 fps baseline BA (%)","5 fps baseline F1 (%)","Novelty BA (%)","Novelty F1 (%)"],
    [26,17,17,21,21,22,22,18,18],
    [["Video only",53.75,53.46,*[None]*6],["Audio only",60.52,60.23,*[None]*6],["EEG only",62.74,62.13,*[None]*6],["EEG + audio + video",*paper,*b,*c,*o]])

headers=["Corrected BA (%)","Corrected F1 (%)","5 fps BA (%)","5 fps F1 (%)","Novelty BA (%)","Novelty F1 (%)","BA Δ (pp)","F1 Δ (pp)"]
def compare(ids,p):
    a,g,v=[means(n,p,ids) for n in paths]
    return [*a,*g,*v,*diff(v,g)]
add("By fold","Results in each held-out fold","Each cell averages individual participant scores within the fold. Δ is Order Consensus minus the same-input 5 fps baseline. BA = balanced accuracy. F1 = macro-F1.",
    ["Fold","Participants","Phase"]+headers,[9,15,12,19,19,16,16,19,19,15,15],
    [[f,len(ids),p,*compare(ids,p)] for f in range(10) for ids in [[s for s in subjects if fold_of[s]==f]] for p in phases])
add("By participant","Paired results for all 42 participants","Each row covers 100 held-out trials from one participant. Every trial has both a pre- and a post-adaptation prediction. Positive Δ favors Order Consensus over the 5 fps baseline.",
    ["Participant","Fold","Phase"]+headers,[15,9,12,19,19,16,16,19,19,15,15],
    [[s,fold_of[s],p,*compare([s],p)] for s in subjects for p in phases])
rows=[]
for p in phases:
    for j,emotion in enumerate(classes):
        vals=[[stats.mean(class_scores[n,s,p][i][j] for s in subjects) for i in range(2)] for n in paths]
        rows.append([emotion,p,*sum(vals,[]),*diff(vals[2],vals[1])])
add("By emotion","Which emotion classes changed?","Recall is the percentage of trials of that emotion identified correctly. F1 combines precision and recall. Each participant contributes equally; Δ uses the same-input baseline.",
    ["Emotion","Phase","Corrected recall (%)","Corrected F1 (%)","5 fps recall (%)","5 fps F1 (%)","Novelty recall (%)","Novelty F1 (%)","Recall Δ (pp)","F1 Δ (pp)"],[18,11,22,19,19,17,21,19,17,16],rows)
resource_rows=[]
for n in paths:
    runs=[summaries[n,f] for f in range(10)]
    epochs=sum(sm["epochs_completed"] for sm in runs)
    sec=sum(sm["training_seconds"] for sm in runs)
    resource_rows.append([n,95627 if n==novelty else 186702,epochs,sec/3600,sum(sm["total_seconds"] for sm in runs)/3600,sec/epochs,max(sm["peak_gpu_memory_bytes"]["training_allocated"] for sm in runs)/2**20])
add("Training cost","Model size and observed training cost","NVIDIA GB10 • seed 42. Times sum the successful folds. Peak memory is allocated training memory. Runtime also depends on the number of epochs and machine load.",
    ["Model","Trainable parameters","Epochs across 10 folds","Training (hours)","Fold wall time (hours)","Training seconds / epoch","Peak training MiB"],[26,25,26,22,26,26,25],resource_rows)
add("Development pilot","Did the order rule help on author-preprocessed inputs?","Seven development participants, 30 training participants, seed 42. These pilot scores come from a different evaluation set from the ten-fold scores.",
    ["Model","Role","Parameters","Pre BA (%)","Pre F1 (%)","Post BA (%)","Post F1 (%)"],[25,73,16,16,16,16,16],[
    ["Original EEG-MoCE","Baseline architecture on author-preprocessed inputs",186702,56.86,52.34,67.86,67.11],
    ["Matched Mass","Same parameter count and transfer budget as Order Consensus; uses the mean update to choose where to move attention",95627,47.43,41.62,63.86,62.20],
    [novelty,"Uses agreement between both update orders to choose where to move attention",95627,34.14,29.46,42.43,38.10]])
add("Reading the results","Definitions and evidence","All paths are relative to the shared project workspace. Only aggregated experimental results are included in this workbook.",
    ["Item","Meaning or evidence","Source or location"],[29,74,84],[
    ["Publication","Runhe Zhou et al., EEG-Based Multimodal Learning via Hyperbolic Mixture-of-Curvature Experts, ICML 2026. Tables 4 and 10.","EEG-MoCE/zhou26w.pdf"],
    ["Pre and post","Pre uses the fitted model on unseen people. Post uses each person's 100 unlabeled samples to update normalization statistics before scoring. The authors report post-adaptation scores.","Runhe Zhou, author clarification supplied by the researcher, 4 Dec 2026."],
    ["Balanced accuracy (BA)","Compute recall within each of the five emotions, then take their mean. Each emotion counts equally.","Recomputed for each participant from predictions.csv."],
    ["Macro-F1","For each emotion, calculate 2 × true positives / (true count + predicted count), then average across the five emotions.","The score sheets average these participant scores. SD is the sample standard deviation across the 42 participants."],
    ["Earlier novelty figures","72.29% BA and 71.88% F1 were means of pooled fold scores. Pooling mixes participants before calculating F1 and averaging folds gives unequal weight to participants.","Scores sheet uses the author-confirmed participant mean for every local model."],
    ["Corrected B0","Original model trained on author-preprocessed EEG/audio with native AU input. The two known protocol differences are described on Inputs and fusion.",str(paths[corrected])],
    ["Same-input control","Original model under the archived 5 fps protocol. Shares the data manifest, folds, conversion receipt and training driver hashes with novelty.",str(paths[control])],
    ["Novelty","Completed Order Consensus folds. Each score was recomputed from the saved pre/post predictions.",str(paths[novelty])],
    ["Trial matching","Each of the three models covers the same 4,200 subject/trial keys. Ground-truth emotions were reconciled against source names because the two label encodings differ.",str(manifest)],
    ["Pilot source","Author-input comparison of B0, Matched Mass and Order Consensus.","EEG_MoCE_Order_Consensus/author_inputs_v1/pilot_20261203/RESULTS.md"],
    ["Scope","The ten-fold comparison describes seed 42. Development participants also appear within the full cohort. The experiment measures the whole fusion replacement, including the parameter reduction.","Independent-seed stability and a ten-fold Matched Mass control remain open."],
])

# Write native Excel Tables with fixed headers, numeric cells and print layouts.
ns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
rel="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
package="http://schemas.openxmlformats.org/package/2006/relationships"
xml='<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
def relationships(items):
    return xml+f'<Relationships xmlns="{package}">'+''.join(f'<Relationship Id="rId{i}" Type="{rel}/{kind}" Target="{target}"/>' for i,kind,target in items)+'</Relationships>'

output=audit/"EEG_MoCE_Novelty_Results.xlsx"
with ZipFile(output,"w",ZIP_DEFLATED) as z:
    types=[("workbook.xml","sheet.main"),("styles.xml","styles")]
    links=[]
    names=[]
    z.writestr("_rels/.rels",relationships([(1,"officeDocument","xl/workbook.xml")]))
    z.writestr("xl/styles.xml",STYLES)
    for idx,(name,title,subtitle,header,widths,rows) in enumerate(sheets,1):
        types.extend([(f"worksheets/sheet{idx}.xml","worksheet"),(f"tables/table{idx}.xml","table")])
        links.append((idx,"worksheet",f"worksheets/sheet{idx}.xml"))
        names.append(f'<sheet name={quoteattr(name)} sheetId="{idx}" r:id="rId{idx}"/>')
        end=chr(64+len(widths))
        ref=f"A3:{end}{3+len(rows)}"
        data=""
        for row,values in enumerate([[title],[subtitle],header]+rows,1):
            style={1:1,2:2,3:3}.get(row,4 if row%2==0 else 5)
            cells=''.join(xml_cell(value,row,col,7 if isinstance(value,int) else 6 if isinstance(value,float) else style) for col,value in enumerate(values,1))
            lines=max(len(textwrap.wrap(str(v),max(5,int(w*.9)-2))) for v,w in zip(values,widths)) if row>2 else 1
            height= {1:38,2:36,3:36}.get(row, max(25,lines*17+8))
            data+=f'<row r="{row}" ht="{height}" customHeight="1">{cells}</row>'
        cols=''.join(f'<col min="{i}" max="{i}" width="{w}" customWidth="1"/>' for i,w in enumerate(widths,1))
        z.writestr(f"xl/worksheets/sheet{idx}.xml",xml+f'<worksheet xmlns="{ns}" xmlns:r="{rel}"><sheetPr><tabColor rgb="FF147D91"/><pageSetUpPr fitToPage="1"/></sheetPr><sheetViews><sheetView showGridLines="0" workbookViewId="0"><pane ySplit="3" topLeftCell="A4" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews><cols>{cols}</cols><sheetData>{data}</sheetData><mergeCells count="2"><mergeCell ref="A1:{end}1"/><mergeCell ref="A2:{end}2"/></mergeCells><pageMargins left="0.25" right="0.25" top="0.4" bottom="0.4" header="0.15" footer="0.15"/><pageSetup paperSize="9" orientation="landscape" fitToWidth="1" fitToHeight="0"/><tableParts count="1"><tablePart r:id="rId1"/></tableParts></worksheet>')
        z.writestr(f"xl/worksheets/_rels/sheet{idx}.xml.rels",relationships([(1,"table",f"../tables/table{idx}.xml")]))
        columns=''.join(f'<tableColumn id="{i}" name={quoteattr(h)}/>' for i,h in enumerate(header,1))
        z.writestr(f"xl/tables/table{idx}.xml",xml+f'<table xmlns="{ns}" id="{idx}" name="EAVResults{idx}" displayName="EAVResults{idx}" ref="{ref}" totalsRowShown="0"><autoFilter ref="{ref}"/><tableColumns count="{len(header)}">{columns}</tableColumns><tableStyleInfo name="TableStyleMedium2" showFirstColumn="0" showLastColumn="0" showRowStripes="0" showColumnStripes="0"/></table>')
    z.writestr("xl/workbook.xml",xml+f'<workbook xmlns="{ns}" xmlns:r="{rel}"><bookViews><workbookView/></bookViews><sheets>'+''.join(names)+'</sheets></workbook>')
    z.writestr("xl/_rels/workbook.xml.rels",relationships(links+[(len(links)+1,"styles","styles.xml")]))
    overrides=''.join(f'<Override PartName="/xl/{path}" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.{kind}+xml"/>' for path,kind in types)
    z.writestr("[Content_Types].xml",xml+'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'+overrides+'</Types>')
print(output, "sheets",len(sheets))
print(summary_rows,pairs[:4],resource_rows)
