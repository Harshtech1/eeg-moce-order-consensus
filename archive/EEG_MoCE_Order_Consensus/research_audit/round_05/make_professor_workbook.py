"""Create a self-contained Excel briefing from verified EEG-MoCE artifacts."""
import csv
from datetime import datetime
from pathlib import Path
import re
import statistics
from xml.sax.saxutils import escape
from zoneinfo import ZoneInfo
from zipfile import ZIP_DEFLATED, ZipFile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INPUTS = ROOT / "EEG_MoCE_Order_Consensus/author_inputs_v1"
BASELINE = INPUTS / "baseline_corrected_seed42"
PILOT = INPUTS / "pilot_20261203/RESULTS.md"
RESIDUAL = INPUTS / "residual_development_v1/seed42/RESULTS.md"
ORDER = ROOT / "EEG_MoCE_Order_Consensus/eeg-moce-interaction/experiments/eav_interaction/5fps/order_consensus/seed42"
OUTPUT = HERE / "EEG_MoCE_Professor_Briefing.xlsx"
PAPER = ROOT / "EEG-MoCE/zhou26w.pdf"


def subject_metrics():
    with (BASELINE / "subject_metrics.csv").open(newline="") as source:
        rows = list(csv.DictReader(source))
    assert len(rows) == 42 and len({int(row["subject"]) for row in rows}) == 42
    results = {}
    for name in ("pre_ba", "pre_f1", "post_ba", "post_f1"):
        values = [100 * float(row[name]) for row in rows]
        results[name] = (statistics.mean(values), statistics.stdev(values))
    return results


def pilot_rows(path):
    rows = {}
    for line in path.read_text().splitlines():
        parts = [part.strip() for part in line.strip().strip("|").split("|")]
        if len(parts) >= 4 and parts[0] in {"upstream", "matched_mass", "order_consensus", "B0", "R0", "R1", "R2", "R3"}:
            if path == RESIDUAL:
                rows[parts[0]] = (float(parts[1].rstrip("%")), float(parts[2].rstrip("%")), int(parts[3]))
            else:
                rows[parts[0]] = (float(parts[4].rstrip("%")), float(parts[6].rstrip("%")), int(parts[2].split("/")[-1].strip()))
    return rows


def xml_cell(value, row, column, style):
    letter = ""
    number = column
    while number:
        number, digit = divmod(number - 1, 26)
        letter = chr(65 + digit) + letter
    address = f"{letter}{row}"
    if value is None:
        return f'<c r="{address}" s="{style}"/>'
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        return f'<c r="{address}" s="{style}"><v>{value}</v></c>'
    text = escape(str(value))
    return f'<c r="{address}" s="{style}" t="inlineStr"><is><t xml:space="preserve">{text}</t></is></c>'


def sheet_xml(rows, widths, tab_color="147D91"):
    columns = "".join(f'<col min="{i}" max="{i}" width="{width}" customWidth="1"/>'
                      for i, width in enumerate(widths, 1))
    content = []
    for number, row in enumerate(rows, 1):
        style = 1 if number == 1 else 2 if number == 2 else 3 if number == 3 else 4 if number % 2 == 0 else 5
        cells = "".join(xml_cell(value, number, index, 7 if isinstance(value, int) else 6 if isinstance(value, float) else style)
                        for index, value in enumerate(row, 1))
        height = 34 if number == 1 else 30 if number == 2 else 44 if number == 3 else 38
        content.append(f'<row r="{number}" ht="{height}" customHeight="1">{cells}</row>')
    last = len(rows)
    last_col = chr(64 + min(len(widths), 26))
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetPr><tabColor rgb="FF{tab_color}"/><pageSetUpPr fitToPage="1"/></sheetPr>'
        '<sheetViews><sheetView showGridLines="0" workbookViewId="0">'
        '<pane ySplit="3" topLeftCell="A4" activePane="bottomLeft" state="frozen"/>'
        '</sheetView></sheetViews>'
        f'<cols>{columns}</cols><sheetData>{"".join(content)}</sheetData>'
        f'<mergeCells count="2"><mergeCell ref="A1:{last_col}1"/><mergeCell ref="A2:{last_col}2"/></mergeCells>'
        f'<autoFilter ref="A3:{last_col}{last}"/>'
        '<pageMargins left="0.3" right="0.3" top="0.5" bottom="0.5" header="0.2" footer="0.2"/>'
        '<pageSetup orientation="landscape" fitToWidth="1" fitToHeight="0"/>'
        '</worksheet>'
    )


STYLES = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
<fonts count="3"><font><sz val="11"/><name val="Aptos"/></font><font><b/><sz val="16"/><color rgb="FFFFFFFF"/><name val="Aptos Display"/></font><font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Aptos"/></font></fonts>
<fills count="5"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill><fill><patternFill patternType="solid"><fgColor rgb="FF15324B"/></patternFill></fill><fill><patternFill patternType="solid"><fgColor rgb="FF147D91"/></patternFill></fill><fill><patternFill patternType="solid"><fgColor rgb="FFF0F5F8"/></patternFill></fill></fills>
<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>
<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
<cellXfs count="8"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/><xf numFmtId="0" fontId="1" fillId="2" borderId="0" applyFont="1" applyFill="1" applyAlignment="1"><alignment wrapText="1" vertical="center"/></xf><xf numFmtId="0" fontId="0" fillId="4" borderId="0" applyFill="1" applyAlignment="1"><alignment wrapText="1" vertical="center"/></xf><xf numFmtId="0" fontId="2" fillId="3" borderId="0" applyFont="1" applyFill="1" applyAlignment="1"><alignment wrapText="1" vertical="center"/></xf><xf numFmtId="0" fontId="0" fillId="4" borderId="0" applyFill="1" applyAlignment="1"><alignment wrapText="1" vertical="center"/></xf><xf numFmtId="0" fontId="0" fillId="0" borderId="0" applyAlignment="1"><alignment wrapText="1" vertical="center"/></xf><xf numFmtId="2" fontId="0" fillId="4" borderId="0" applyNumberFormat="1" applyAlignment="1"><alignment vertical="center"/></xf><xf numFmtId="0" fontId="0" fillId="4" borderId="0" applyAlignment="1"><alignment vertical="center"/></xf></cellXfs>
</styleSheet>'''


def add_sheet(sheets, name, subtitle, headers, widths):
    sheets.append((name, [[name], [subtitle], headers], widths))


def main():
    assert PAPER.is_file()
    metrics = subject_metrics()
    pilot = pilot_rows(PILOT)
    residual = pilot_rows(RESIDUAL)
    assert set(pilot) == {"upstream", "matched_mass", "order_consensus"}
    assert set(residual) == {"B0", "R0", "R1", "R2", "R3"}
    fold_receipts = list(BASELINE.glob("fold_*/complete.json"))
    assert len(fold_receipts) == 10
    order_receipts = len(list(ORDER.glob("fold_*/complete.json"))) if ORDER.exists() else 0
    order_logs = sorted(ORDER.glob(".fold_*/run.log"), key=lambda p: p.stat().st_mtime, reverse=True) if ORDER.exists() else []
    current_epoch = ""
    if order_logs:
        match = re.findall(r"ep=\s*(\d+)/99", order_logs[0].read_text(errors="replace"))
        if match:
            current_epoch = f"Epoch {match[-1]} in active fold"
    timestamp = datetime.now(ZoneInfo("Asia/Kolkata")).strftime("%d %b %Y, %H:%M IST")

    sheets = []
    add_sheet(sheets, "Executive Summary", f"Professor briefing · generated {timestamp}",
              ["Question", "Finding", "Meaning for project", "Evidence"], [32, 44, 73, 75])
    sheets[-1][1].extend([
        ["What is the project?", "Reproduce EEG-MoCE on EAV and evaluate new attention models", "EEG, audio and facial action units predict five emotions", "Paper Table 4 and local protocol report"],
        ["What does B0 mean?", "Original released EEG-MoCE architecture", "Our reference model, trained on author-preprocessed EAV inputs", "BASELINE_TRAINING_CONFIG.md"],
        ["Main reproduction result", f"{metrics['post_ba'][0]:.2f}% BA; {metrics['post_f1'][0]:.2f}% macro-F1", "Close to paper 75.88% BA and 75.47% macro-F1 after adaptation", "10 completion receipts; 42 subjects; 4,200 trials"],
        ["How far behind?", "Headline EAV accuracy is not behind", "Our score exceeds the paper by 0.74 BA points and 0.24 F1 points; exact protocol remains unconfirmed", "Paper Table 4 and corrected B0 aggregate"],
        ["What is adaptation?", "Unlabeled subject-specific normalization refit", "Paper reports scores after this step; pre-adaptation scores answer a different question", "Author email dated 4 Dec 2026"],
        ["Experiments completed", "One full B0 run, seven unique pilot fits", "10 B0 folds; initial pilot B0 / Matched Mass / Order Consensus; residual pilot R0–R3", "Completion receipts and both pilot RESULTS.md files"],
        ["Full novelty status", f"Order Consensus {order_receipts}/10 folds complete", current_epoch or "See training console for current fold", "experiments/eav_interaction/5fps/order_consensus/seed42"],
        ["Novelty candidate", "R3 residual attention", "Pilot post-adaptation F1 73.89% versus B0 67.11%; pre-adaptation F1 51.31% versus B0 52.34%", "residual_development_v1/seed42/RESULTS.md"],
        ["Reproduction conclusion", "Sufficient for a close EAV main-result reproduction", "Not sufficient for a claim that every paper table or exact author training setting was reproduced", "Protocol Differences and Paper Coverage sheets"],
    ])

    add_sheet(sheets, "Main Result", "Participant means · percent; differences in percentage points",
              ["Metric", "Paper mean %", "Paper SD", "Our mean %", "Our SD", "Our minus paper (points)", "Scope"],
              [35, 18, 16, 18, 16, 27, 55])
    for label, key, paper_mean, paper_sd in (("Post-adaptation balanced accuracy", "post_ba", 75.88, 8.31),
                                             ("Post-adaptation macro-F1", "post_f1", 75.47, 8.66)):
        mean, sd = metrics[key]
        sheets[-1][1].append([label, paper_mean, paper_sd, round(mean, 4), round(sd, 4), round(mean-paper_mean, 4), "10 folds, 42 subjects, one seed; close protocol match"])
    for label, key in (("Pre-adaptation balanced accuracy", "pre_ba"), ("Pre-adaptation macro-F1", "pre_f1")):
        mean, sd = metrics[key]
        sheets[-1][1].append([label, None, None, round(mean, 4), round(sd, 4), None, "No directly comparable paper headline result"])

    add_sheet(sheets, "Experiment Inventory", "A fit is one separately trained model; a ten-fold study contains ten fits",
              ["Experiment", "Scope", "Models / fits", "Status", "Key outcome", "Input and evaluation"],
              [36, 31, 38, 27, 68, 68])
    sheets[-1][1].extend([
        ["Author preprocessing and verification", "42 people, 4,200 trials", "No model fit", "Complete", "EEG/audio/video aligned and checked", "Author EEG/audio plus last 603 AU frames"],
        ["Corrected B0 baseline", "10 subject-disjoint outer folds", "B0, 10 fits", "Complete and frozen", f"{metrics['post_ba'][0]:.2f}% post BA; {metrics['post_f1'][0]:.2f}% post F1", "Author inputs; training-only EEG normalization"],
        ["Initial attention pilot", "30 train / 7 development", "B0, Matched Mass, Order Consensus; 3 fits", "Complete", "Order Consensus post F1 38.10% versus B0 67.11%", "Development scores only"],
        ["Residual attention pilot", "Same 30 / 7 split", "R0, R1, R2, R3; 4 new fits", "Complete", "R3 post F1 73.89%; primary pre F1 below B0", "Pilot B0 reused from initial pilot"],
        ["Order Consensus full novelty", "Planned 10 outer folds", f"{order_receipts} completed fits", "In progress" if order_logs or order_receipts else "Pending", "Final score pending", "Archived 5 fps inputs, different from corrected B0 inputs"],
        ["R3 full novelty", "Planned 10 outer folds", "0 fits", "Prepared, not started", "Full outer-fold result pending", "Runner prepared on same inputs/folds as B0"],
    ])

    add_sheet(sheets, "Novelty Pilots", "Seven development subjects, one seed; all values are percent",
              ["Model", "What it changes", "Trainable parameters", "Pre macro-F1 %", "Post macro-F1 %", "Difference post vs pilot B0 (points)", "Interpretation"],
              [25, 48, 22, 21, 22, 32, 76])
    rows = [
        ("B0", "Original EEG-MoCE", 186702, residual["B0"]),
        ("Matched Mass", "Attention control from first pilot", 95627, pilot["matched_mass"]),
        ("Order Consensus", "Order agreement attention from first pilot", 95627, pilot["order_consensus"]),
        ("R0", "Uniform residual control", 186766, residual["R0"]),
        ("R1", "Flat residual scoring", 186766, residual["R1"]),
        ("R2", "Curved residual scoring", 186766, residual["R2"]),
        ("R3", "Combined flat and curved residual scoring", 186766, residual["R3"]),
    ]
    for name, description, parameters, (pre, post, _) in rows:
        note = "R3 development gain after adaptation; pre adaptation trails B0" if name == "R3" else "Single-seed development estimate"
        sheets[-1][1].append([name, description, parameters, pre, post, round(post-residual["B0"][1], 2), note])

    coverage = [
        (1, "Raw and encoded hyperbolicity", "EAV EEG/audio/video values reported", "Not reproduced", "Recompute modality hyperbolicity"),
        (2, "Curvatures and attention contributions", "EAV EEG K -2.34, 36.0%; vision -2.29, 33.6%; audio -1.91, 30.5%", "Not reproduced", "Run model analysis without curvature-oriented fusion"),
        (3, "Learned curvature prior", "EAV lambda 0.464 ± 0.036", "Not independently aggregated", "Extract fold-wise values under paper protocol"),
        (4, "EAV main performance", "75.88 ± 8.31 BA; 75.47 ± 8.66 F1", "Close reproduction complete", "Resolve normalization/protocol gap for stricter claim"),
        (5, "ISRUC sleep staging", "78.53 ± 2.95 BA; 75.38 ± 4.05 F1", "Not reproduced", "Obtain ISRUC and run subject-wise evaluation"),
        (6, "Cognitive N-back", "62.39 ± 13.07 BA; 59.67 ± 13.08 F1", "Not reproduced", "Obtain cognitive dataset and run 10 folds"),
        (7, "EAV encoder and fusion ablation", "Full model 75.88 BA, 75.47 F1", "Only full model covered", "Run three architecture ablations"),
        (8, "EAV computational cost", "26.07 s/epoch; 2.71 ms/trial on RTX 4090", "Not hardware-matched", "Profile training and inference on controlled hardware"),
        (9, "Five-seed robustness", "EAV 75.79 ± 0.78 BA; 75.25 ± 0.76 F1 across seeds", "One seed completed", "Run four additional seeds under same protocol"),
        (10, "EAV single-modality ablation", "EEG 62.74; audio 60.52; video 53.75 BA", "Only all-modality result covered", "Run EEG-only, audio-only, video-only"),
        (11, "Fusion curvature design", "Mean 75.88 BA; learnable 75.55 BA on EAV", "Mean mode only", "Run learnable fusion curvature"),
        (12, "Mean versus optimized curvature", "EAV -2.2544 versus -2.2509", "Not reproduced", "Compute optimized curvature and paired equivalence test"),
        (13, "Cognitive Word Generation", "73.65 ± 6.93 BA; 73.36 ± 7.09 F1", "Not reproduced", "Obtain task data and run grouped 10 folds"),
    ]
    add_sheet(sheets, "Paper Coverage", "Paper tables 1–13 · EEG-MoCE row or key EAV value shown where relevant",
              ["Table", "Paper topic", "Paper result", "Our coverage", "Needed for full reproduction"],
              [12, 48, 75, 32, 70])
    sheets[-1][1].extend(coverage)

    eav_methods = [
        ("MM-DFN", 51.13, 6.81, 50.17, 6.95), ("CTMWA", 52.86, 5.63, 49.92, 6.33),
        ("AGF-IB", 54.59, 12.45, 54.20, 15.03), ("LMF", 57.29, 12.37, 56.80, 14.16),
        ("CMERC", 58.57, 11.95, 57.70, 14.30), ("MMML", 59.60, 11.83, 56.55, 14.31),
        ("Hyper-MML", 60.76, 12.15, 57.76, 13.89), ("GA2MIF", 61.10, 12.51, 58.46, 14.63),
        ("HEEGNet", 61.74, 8.33, 60.48, 8.24), ("EEG-MoCE authors", 75.88, 8.31, 75.47, 8.66),
    ]
    add_sheet(sheets, "Paper Table 4", "Original paper EAV comparison; other methods were not rerun locally",
              ["Paper method", "BA mean %", "BA SD", "F1 mean %", "F1 SD", "Our matching result"],
              [31, 18, 16, 18, 16, 62])
    for name, ba, ba_sd, f1, f1_sd in eav_methods:
        sheets[-1][1].append([name, ba, ba_sd, f1, f1_sd,
                              f"B0: {metrics['post_ba'][0]:.2f}% BA; {metrics['post_f1'][0]:.2f}% F1" if name == "EEG-MoCE authors" else "Published comparator; not rerun locally"])

    add_sheet(sheets, "Protocol Differences", "Author email and released code both inform the interpretation",
              ["Detail", "Paper / author clarification", "Completed B0 run", "Impact on claim"],
              [37, 66, 66, 77])
    sheets[-1][1].extend([
        ["Reported metric timing", "After subject adaptation", "After subject adaptation", "Matches"],
        ["Aggregation", "Mean of subject-level scores", "Mean of 42 subject-level scores", "Matches"],
        ["Outer split", "Subjects held out in grouped folds", "10 subject-disjoint folds", "Matches"],
        ["EEG channel normalization", "Combined inner train plus validation trials", "Inner train trials only", "Affects exact-protocol comparison"],
        ["Inner validation", "Author email describes subject-domain and label stratification", "Released StratifiedShuffleSplit stratifies labels; groups parameter ignored", "Needs exact implementation clarification or rerun"],
        ["Video", "Last 603 AU frames; paper's 5 fps statement is typo", "Last 603 native frames", "Matches author email"],
        ["Training inputs", "Author EEG/audio preprocessing; last 603 AU frames", "Author EEG/audio preprocessing and verified AU links", "Verified local structure; paper's historical bytes unavailable"],
        ["Model selection", "Validation loss in released runner", "Validation loss", "Matches released code"],
        ["Seeds", "Paper Table 9 has five seeds", "One seed (42)", "Limits robustness claim"],
    ])

    add_sheet(sheets, "Remaining Work", "Priority reflects the goal; full-paper work extends to other datasets",
              ["Goal", "Next experiment", "Why", "Required for close EAV?", "Required for whole paper?"],
              [29, 60, 75, 25, 25])
    sheets[-1][1].extend([
        ["Show professor", "Present this workbook and completed B0 evidence", "Main EAV score matches closely; explain protocol gap", "Yes", "Yes"],
        ["Strict EAV reproduction", "Clarify exact inner split and rerun B0 with train+validation EEG statistics", "Align with Runhe's protocol email", "Optional for close match", "Yes for exact-method claim"],
        ["Novel attention research", "Finish selected full novelty run and score paired subject differences", "Development pilot does not prove full-cohort gain", "No", "Outside original paper"],
        ["EAV architecture", "Train three Table 7 ablations", "Test encoder/fusion contribution", "No", "Yes"],
        ["EAV sensors", "Train EEG-only, audio-only, video-only", "Reproduce Table 10", "No", "Yes"],
        ["EAV geometry", "Reproduce Tables 1–3, 11–12 and Figure 4", "Measure curvature and attention mechanisms", "No", "Yes"],
        ["Robustness", "Run additional seeds", "Reproduce Table 9 variability", "No", "Yes"],
        ["Efficiency", "Measure epoch time, latency and memory under defined hardware", "Paper Table 8 uses a different GPU", "No", "Yes for runtime claim"],
        ["Other datasets", "ISRUC and Cognitive N-back / Word Generation", "Reproduce Tables 5, 6 and 13", "No", "Yes"],
    ])

    add_sheet(sheets, "B0 Fold Results", "Pooled per-fold values; participant mean is in Main Result",
              ["Fold", "Trials", "Subjects", "Epochs", "Best epoch", "Parameters", "Training min", "Peak GPU MiB", "Pre BA %", "Pre F1 %", "Post BA %", "Post F1 %"],
              [11, 13, 13, 13, 16, 17, 20, 19, 17, 17, 17, 17])
    with (HERE / "BASELINE_FOLD_RESULTS.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            sheets[-1][1].append([int(row["fold"]), int(row["trials"]), int(row["subjects"]), int(row["epochs"]),
                                  int(row["best_epoch_1based"]), int(row["parameters"]),
                                  round(float(row["training_seconds"])/60, 2), round(float(row["peak_train_bytes"])/1048576, 2),
                                  *[round(100*float(row[key]), 2) for key in ("pre_ba", "pre_f1", "post_ba", "post_f1")]])

    add_sheet(sheets, "Sources and Terms", "Paths are relative to the shared workspace; paper DOI page provided separately",
              ["Name", "Meaning or source", "Location"], [34, 85, 110])
    sheets[-1][1].extend([
        ["Paper", "Zhou et al., EEG-Based Multimodal Learning via Hyperbolic Mixture-of-Curvature Experts, ICML 2026", str(PAPER.relative_to(ROOT))],
        ["Paper publication", "Official proceedings page", "https://proceedings.mlr.press/v306/zhou26w.html"],
        ["B0", "Original architecture used as reference", str((HERE / "BASELINE_FINAL_REPORT.md").relative_to(ROOT))],
        ["Baseline evidence", "10 fold receipts, predictions and checkpoints", str(BASELINE.relative_to(ROOT))],
        ["Initial pilot", "B0, matched mass and Order Consensus on seven development subjects", str(PILOT.relative_to(ROOT))],
        ["Residual pilot", "R0–R3 on same seven development subjects", str(RESIDUAL.relative_to(ROOT))],
        ["Author clarification", "Email from Runhe Zhou on adaptation, splits, normalization, video and aggregation", "User-provided email text, 4 Dec 2026"],
        ["Balanced accuracy", "Mean recall over five emotion classes", "Metrics are percent in this workbook"],
        ["Macro-F1", "Mean of five class F1 scores", "Metrics are percent in this workbook"],
        ["Post-adaptation", "Score after unlabeled held-out subject BN refit", "Paper main metric"],
        ["Pre-adaptation", "Score before unlabeled held-out subject BN refit", "Novelty pilot primary development metric"],
        ["SD", "Sample standard deviation of subject scores; paper SD as reported", "Paper and baseline aggregate"],
    ])

    with ZipFile(OUTPUT, "w", ZIP_DEFLATED) as target:
        overrides = "".join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                            for i in range(1, len(sheets)+1))
        target.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'+overrides+'</Types>')
        target.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        names = "".join(f'<sheet name="{escape(name)}" sheetId="{i}" r:id="rId{i}"/>' for i, (name, _, _) in enumerate(sheets, 1))
        target.writestr("xl/workbook.xml", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'+names+'</sheets></workbook>')
        rels = "".join(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>' for i in range(1, len(sheets)+1))
        target.writestr("xl/_rels/workbook.xml.rels", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'+rels+'<Relationship Id="rId99" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>')
        target.writestr("xl/styles.xml", STYLES)
        for i, (_, rows, widths) in enumerate(sheets, 1):
            target.writestr(f"xl/worksheets/sheet{i}.xml", sheet_xml(rows, widths))
    print(f"Created {OUTPUT} with {len(sheets)} sheets")


if __name__ == "__main__":
    main()
