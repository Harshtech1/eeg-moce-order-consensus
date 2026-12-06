from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape
import re

here = Path("EEG_MoCE_Order_Consensus/research_audit/round_05")
source = here / "EEG_MoCE_Novelty_Results.xlsx"
out = here / "EEG_MoCE_Novelty_Results_with_Charts.xlsx"
n = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
c = "http://schemas.openxmlformats.org/drawingml/2006/chart"
a = "http://schemas.openxmlformats.org/drawingml/2006/main"
d = "http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing"
r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
pr = "http://schemas.openxmlformats.org/package/2006/relationships"
xml = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
ref = {"x": n}
navy, teal, amber, rust = "244B69", "008273", "C98732", "A75840"
with ZipFile(source) as book:
    parts = {p:book.read(p) for p in book.namelist()}

strings = ["".join(si.itertext()) for si in ET.fromstring(parts["xl/sharedStrings.xml"])]
workbook = ET.fromstring(parts["xl/workbook.xml"])
wb_rels = ET.fromstring(parts["xl/_rels/workbook.xml.rels"])
targets = {rel.get("Id"):rel.get("Target") for rel in wb_rels}
sheets = {}
for sheet in workbook.findall(".//x:sheet",ref):
    target = targets[sheet.get("{"+r+"}id")]
    cells = {}
    for cell in ET.fromstring(parts["xl/"+target]).findall(".//x:sheetData/x:row/x:c",ref):
        value = cell.findtext("x:v",namespaces=ref)
        if value is not None:
            cells[cell.get("r")] = strings[int(value)] if cell.get("t")=="s" else float(value)
    sheets[sheet.get("name")] = cells

def cache(sheet,col,first,last,numeric):
    kind = "num" if numeric else "str"
    vals = [sheets[sheet][f"{col}{row}"] for row in range(first,last+1)]
    assert all(isinstance(x,float) if numeric else isinstance(x,str) for x in vals)
    formula = f"'{sheet}'!${col}${first}:${col}${last}"
    points = "".join(f'<c:pt idx="{i}"><c:v>{escape(str(x))}</c:v></c:pt>' for i,x in enumerate(vals))
    fmt = "<c:formatCode>General</c:formatCode>" if numeric else ""
    return f'<c:{kind}Ref><c:f>{formula}</c:f><c:{kind}Cache>{fmt}<c:ptCount val="{len(vals)}"/>{points}</c:{kind}Cache></c:{kind}Ref>'

def fill(color):
    return f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'

def tx(size,bold=False):
    return f'<c:txPr><a:bodyPr/><a:lstStyle/><a:p><a:pPr><a:defRPr sz="{size}" b="{int(bold)}">{fill("253B4D")}<a:latin typeface="Aptos"/></a:defRPr></a:pPr><a:endParaRPr lang="en-US"/></a:p></c:txPr>'

def title(text):
    return f'<c:title><c:tx><c:rich><a:bodyPr/><a:lstStyle/><a:p><a:r><a:rPr lang="en-US" sz="1400" b="1">{fill(navy)}<a:latin typeface="Aptos"/></a:rPr><a:t>{escape(text)}</a:t></a:r></a:p></c:rich></c:tx><c:layout/><c:overlay val="0"/></c:title>'

def chart(heading,cats,series,lo,hi,tick,label_fmt,axis_fmt="0",colors=None):
    axis1,axis2=101,102
    ser=""
    for idx,(name,addr,color) in enumerate(series):
        dots=""
        if colors:
            dots="".join(f'<c:dPt><c:idx val="{j}"/><c:spPr>{fill(hue)}</c:spPr></c:dPt>' for j,hue in enumerate(colors))
        ser+=f'<c:ser><c:idx val="{idx}"/><c:order val="{idx}"/><c:tx><c:v>{escape(name)}</c:v></c:tx><c:spPr>{fill(color)}<a:ln><a:noFill/></a:ln></c:spPr>{dots}<c:cat>{cache(*cats,False)}</c:cat><c:val>{cache(*addr,True)}</c:val></c:ser>'
    labels=f'<c:dLbls><c:numFmt formatCode="{label_fmt}" sourceLinked="0"/>{tx(950,True)}<c:dLblPos val="outEnd"/><c:showLegendKey val="0"/><c:showVal val="1"/><c:showCatName val="0"/><c:showSerName val="0"/><c:showPercent val="0"/><c:showBubbleSize val="0"/></c:dLbls>'
    bars=f'<c:barChart><c:barDir val="col"/><c:grouping val="clustered"/><c:varyColors val="0"/>{ser}{labels}<c:gapWidth val="85"/><c:overlap val="0"/><c:axId val="{axis1}"/><c:axId val="{axis2}"/></c:barChart>'
    cat_axis=f'<c:catAx><c:axId val="{axis1}"/><c:scaling><c:orientation val="minMax"/></c:scaling><c:delete val="0"/><c:axPos val="b"/><c:majorTickMark val="none"/><c:minorTickMark val="none"/><c:tickLblPos val="low"/><c:spPr><a:ln w="14000">{fill("8193A0")}</a:ln></c:spPr>{tx(950)}<c:crossAx val="{axis2}"/><c:crosses val="autoZero"/><c:auto val="1"/><c:lblAlgn val="ctr"/><c:lblOffset val="100"/></c:catAx>'
    val_axis=f'<c:valAx><c:axId val="{axis2}"/><c:scaling><c:orientation val="minMax"/><c:max val="{hi}"/><c:min val="{lo}"/></c:scaling><c:delete val="0"/><c:axPos val="l"/><c:majorGridlines><c:spPr><a:ln w="7000">{fill("DFE7EB")}</a:ln></c:spPr></c:majorGridlines><c:numFmt formatCode="{axis_fmt}" sourceLinked="0"/><c:majorTickMark val="none"/><c:minorTickMark val="none"/><c:tickLblPos val="nextTo"/>{tx(900)}<c:crossAx val="{axis1}"/><c:crosses val="autoZero"/><c:crossBetween val="between"/><c:majorUnit val="{tick}"/></c:valAx>'
    legend=f'<c:legend><c:legendPos val="b"/><c:layout/><c:overlay val="0"/>{tx(1000)}</c:legend>' if len(series)>1 else ""
    return xml+f'<c:chartSpace xmlns:c="{c}" xmlns:a="{a}" xmlns:r="{r}"><c:lang val="en-US"/><c:chart>{title(heading)}<c:plotArea><c:layout/>{bars}{cat_axis}{val_axis}</c:plotArea>{legend}<c:plotVisOnly val="1"/><c:dispBlanksAs val="gap"/></c:chart><c:spPr>{fill("FFFFFF")}<a:ln w="11000">{fill("C5D3DA")}</a:ln></c:spPr></c:chartSpace>'

score = "Scores"
emotion = "By emotion"
cost = "Training cost"
charts = [
    chart("Paper reproduction after adaptation (%)",(score,"A",7,8),[
          ("Balanced accuracy",(score,"C",7,8),navy),("Macro-F1",(score,"E",7,8),teal)],0,100,20,"0.00"),
    chart("Same inputs: pre- and post-adaptation macro-F1 (%)",(score,"A",9,10),[
          ("Before adaptation",(score,"E",5,6),"8197AB"),("After adaptation",(score,"E",9,10),teal)],0,100,20,"0.00"),
    chart("F1 change by emotion after adaptation (points)",(emotion,"A",9,13),[
          ("Order Consensus minus 5 fps baseline",(emotion,"J",9,13),rust)],-12,4,4,"+0.00;-0.00;0.00",colors=[teal if sheets[emotion][f"J{i}"]>0 else rust for i in range(9,14)]),
    chart("Trainable parameters on the same inputs",(cost,"A",5,6),[
          ("Trainable parameters",(cost,"B",5,6),navy)],0,220000,50000,"#,##0","#,##0",colors=[navy,teal]),
]

def rels(rows):
    return xml+f'<Relationships xmlns="{pr}">'+''.join(f'<Relationship Id="rId{i}" Type="{r}/{kind}" Target="{path}"/>' for i,kind,path in rows)+'</Relationships>'

def anchor(i,left,top,right,bottom):
    def pin(kind,col,row):
        return f'<xdr:{kind}><xdr:col>{col}</xdr:col><xdr:colOff>0</xdr:colOff><xdr:row>{row}</xdr:row><xdr:rowOff>0</xdr:rowOff></xdr:{kind}>'
    return f'<xdr:twoCellAnchor>{pin("from",left,top)}{pin("to",right,bottom)}<xdr:graphicFrame macro=""><xdr:nvGraphicFramePr><xdr:cNvPr id="{i+1}" name="EAV chart {i}"/><xdr:cNvGraphicFramePr/></xdr:nvGraphicFramePr><xdr:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/></xdr:xfrm><a:graphic><a:graphicData uri="{c}"><c:chart xmlns:c="{c}" xmlns:r="{r}" r:id="rId{i}"/></a:graphicData></a:graphic></xdr:graphicFrame><xdr:clientData/></xdr:twoCellAnchor>'

def row(i,text,style,height):
    return f'<row r="{i}" ht="{height}" customHeight="1"><c r="A{i}" s="{style}" t="inlineStr"><is><t>{escape(text)}</t></is></c></row>'
content=row(1,"EEG-MoCE  |  Reproduction and novelty results",1,32)
content+=row(2,"EAV emotion recognition  •  42 participants  /  4,200 trials  /  10 folds  /  seed 42  •  Recognition scores give each participant equal weight.",2,24)
content+=row(18,"Corrected B0 is 0.24 points above the paper in macro-F1. With identical 5 fps inputs, Order Consensus is 4.59 points below the original model after adaptation.",2,26)
content+=row(34,"Happiness is the only emotion with higher post-adaptation F1 (+0.80 points). Neutral shows the largest drop (−9.78). Order Consensus uses 48.8% fewer trainable parameters.",2,26)
content+=row(35,"Source tables  •  Scores, By emotion and Training cost. Positive emotion differences favor Order Consensus. For individual results, see By participant.",4,22)
new_sheet=xml+f'<worksheet xmlns="{n}" xmlns:r="{r}"><sheetPr><tabColor rgb="FF008273"/><pageSetUpPr fitToPage="1"/></sheetPr><dimension ref="A1:Q35"/><sheetViews><sheetView showGridLines="0" tabSelected="1" zoomScale="85" workbookViewId="0"/></sheetViews><sheetFormatPr defaultRowHeight="15"/><cols><col min="1" max="17" width="10" customWidth="1"/></cols><sheetData>{content}</sheetData><mergeCells count="5">'+''.join(f'<mergeCell ref="A{i}:Q{i}"/>' for i in [1,2,18,34,35])+f'</mergeCells><pageMargins left=".25" right=".25" top=".25" bottom=".25" header="0" footer="0"/><pageSetup paperSize="9" orientation="landscape" fitToWidth="1" fitToHeight="1"/><drawing r:id="rId1"/></worksheet>'
new = {
    'xl/worksheets/sheet12.xml':new_sheet,
    'xl/worksheets/_rels/sheet12.xml.rels':rels([(1,"drawing","../drawings/drawing1.xml")]),
    'xl/drawings/drawing1.xml':xml+f'<xdr:wsDr xmlns:xdr="{d}" xmlns:a="{a}">'+''.join(anchor(i,*box) for i,box in enumerate([(0,2,8,17),(9,2,17,17),(0,18,8,33),(9,18,17,33)],1))+'</xdr:wsDr>',
    'xl/drawings/_rels/drawing1.xml.rels':rels([(i,'chart',f'../charts/chart{i}.xml') for i in range(1,5)]),
    **{f'xl/charts/chart{i}.xml':v for i,v in enumerate(charts,1)},
}
assert not (parts.keys() & new.keys())
def replace(part,old,new_text):
    raw=parts[part].decode()
    assert raw.count(old)==1
    parts[part]=raw.replace(old,new_text).encode()
assert b'localSheetId' not in parts['xl/workbook.xml']
rid=1+max(int(e.get("Id")[3:]) for e in wb_rels)
replace('xl/workbook.xml','<sheets>',f'<sheets><sheet name="Charts" sheetId="12" state="visible" r:id="rId{rid}"/>')
replace('xl/worksheets/sheet1.xml','tabSelected="true"','tabSelected="false"')
replace('xl/_rels/workbook.xml.rels','</Relationships>',f'<Relationship Id="rId{rid}" Type="{r}/worksheet" Target="worksheets/sheet12.xml"/></Relationships>')
types=[('xl/worksheets/sheet12.xml','spreadsheetml.worksheet'),('xl/drawings/drawing1.xml','drawing')]+[(f'xl/charts/chart{i}.xml','drawingml.chart') for i in range(1,5)]
replace('[Content_Types].xml','</Types>',''.join(f'<Override PartName="/{name}" ContentType="application/vnd.openxmlformats-officedocument.{typ}+xml"/>' for name,typ in types)+'</Types>')
if out.exists():
    raise FileExistsError(out)
with ZipFile(out,'x',ZIP_DEFLATED) as target:
    for path,body in {**parts,**new}.items():
        target.writestr(path,body)
print(out)
