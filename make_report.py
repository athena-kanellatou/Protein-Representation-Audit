"""Render the four-page research note from recorded experiment outputs."""
import json, sys
from pathlib import Path
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, KeepTogether
R=Path('results'); F=Path('figures')
load=lambda name:json.loads((R/name).read_text())
p=load('preparation.json'); m=load('metrics.json'); em=load('embedding_manifest.json'); pilot=load('pilot.json'); iv=load('interventions.json'); rt=load('evaluation_runtime.json'); prov=load('provenance.json')
g=m['grouped_split']; r=m['random_split']; d=g['paired_final_minus_composition']; dd=iv['paired_macro_f1_difference']; dc=iv['paired_ci']
fmt=lambda v:f'{v:.3f}'
interval=lambda v:f"[{fmt(v['low'])}, {fmt(v['high'])}]"
rows=pd.DataFrame(iv['rows'])
output=sys.argv[1] if len(sys.argv)>1 else 'Protein_Representations_Research_Note.pdf'
styles=getSampleStyleSheet()
for s in styles.byName.values(): s.textColor=colors.black
styles.add(ParagraphStyle(name='PaperTitle',fontName='Helvetica-Bold',fontSize=22,leading=25,spaceAfter=12,textColor=colors.black))
styles.add(ParagraphStyle(name='PaperBody',fontName='Helvetica',fontSize=10.4,leading=14,spaceAfter=8,textColor=colors.black))
styles.add(ParagraphStyle(name='PaperSmall',fontName='Helvetica',fontSize=8.7,leading=11.4,spaceAfter=6,textColor=colors.black))
styles.add(ParagraphStyle(name='PaperHeading',fontName='Helvetica-Bold',fontSize=13.7,leading=17,spaceBefore=10,spaceAfter=6,textColor=colors.black))
styles.add(ParagraphStyle(name='PaperSub',fontName='Helvetica',fontSize=11,leading=15,spaceAfter=9,textColor=colors.black))
story=[]
def para(txt,style='PaperBody'): story.append(Paragraph(txt,styles[style]))
def heading(txt): para(txt,'PaperHeading')
def img(path,width,height): story.append(Image(str(F/path),width=width,height=height)); story.append(Spacer(1,5))
def table(data,widths):
    converted=[[Paragraph(str(v),styles['PaperSmall']) for v in row] for row in data]
    t=Table(converted,colWidths=widths,repeatRows=1,hAlign='LEFT'); t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8e8e8')),('LINEBELOW',(0,0),(-1,0),.7,colors.black),('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#c0c0c0')),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),2)])); story.append(t); story.append(Spacer(1,7))
para('Protein Representations Under Controlled Evaluation','PaperTitle')
para('Probing and intervening on a frozen protein language model','PaperSub')
para('<b>Athina Kanellatou</b> | kanellatouathina@gmail.com<br/>github.com/athena-kanellatou | 16 December 2026','PaperSmall')
heading('Abstract')
para(f"This CPU-only study evaluated exclusive nucleus versus cytoplasm annotations using frozen ESM-2 (7.84M parameters) on {p['retained']} real proteins sampled from DeepLoc 2.0. On the published homology-partitioned holdout, the final-layer linear probe achieved macro-F1 {fmt(g['layer_6']['macro_f1'])}, versus {fmt(g['composition']['macro_f1'])} for length and residue composition (paired difference {fmt(d['estimate'])}; 95% group-bootstrap interval {interval(d['ci'])}). The incremental performance estimate was inconclusive (interval crosses zero). Targeted half-strength perturbation shifted probabilities more than matched random displacement, but did not clearly reduce macro-F1 relative to random. The intervention identifies dependence of the frozen supervised readout, not a native ESM-2 mechanism or a safety safeguard.")
heading('Question and cohort')
para('How robustly is an annotated biological property linearly recoverable from a compact protein language model, and how sensitive is a readout to perturbation of its learned direction? Localization is biologically meaningful but annotations need not capture all true locations; this task is not a family or function classifier.')
para(f"DeepLoc 2.0 uses experimentally annotated, non-fragment eukaryotic SwissProt proteins from release 2021_03 [1]. From {p['source_rows']:,} records, {p['eligible']:,} satisfied exclusive-target, canonical-residue and 50-350-residue filters and deduplication checks. Forty proteins per label and published partition were sampled with seed 2027. The audit removed {p['cross_partition_audit_excluded']} sampled proteins in components spanning official folds. No sequence was truncated. Balanced label sampling deliberately changes prevalence; length and taxonomy remain possible shortcuts.")
heading('Model and frozen design')
para('ESM-2 t6 8M UR50D [2,3], six transformer layers, 320 dimensions; immutable Hugging Face revision c731040fcd8d73dceaa04b0a8e6329b345b0f5df. Frozen evaluation-mode inference; mean of residue-level states at layers 3 and 6, excluding padding and special tokens. Logistic regression uses training-only standardization; C selected on development macro-F1. The protocol was frozen locally before test evaluation, not externally preregistered.')
para(f"Pilot: {pilot['n']} development-only proteins, {pilot['train']} train/{pilot['dev']} dev; pooled shape {pilot['shape']}, {pilot['variable_features']} varying coordinates. Dev macro-F1 composition {fmt(pilot['composition_dev_macro_f1'])}, layer 6 {fmt(pilot['final_dev_macro_f1'])}; no final-test selection.",'PaperSmall')
story.append(PageBreak())
heading('Evaluation and controls')
para('Primary split: published DeepLoc partitions 0-2 train, 3 development, 4 test (authors report 30% similarity partitioning). A local all-pairs Smith-Waterman alignment audit (BLOSUM62, gap -11/-1) links records at >=30% identity across alignment columns and >=80% coverage of each sequence. Connected components are operational relatedness groups; this misses some remote homology. Diagnostic random stratified 60/20/20 split can mix components.')
T=[['Split','Train n/groups','Dev n/groups','Test n/groups']]
for s in ['grouped_split','random_split']:
    T.append([s.split('_')[0].title()]+[f"{p['splits'][s][a]['n']} / {p['splits'][s][a]['groups']}" for a in ['train','dev','test']])
table(T,[100,125,125,125])
para(f"Audit: {p['audit_edges']} similarity edges, {p['audit_groups_retained']} retained components; {p['random_cross_split_components']} components span diagnostic random splits. Resampling uses held-out components (1,000 draws; single-class draws excluded). Main comparison is paired within the same holdout, not across the two different splits.",'PaperSmall')
T=[['Method','Random F1','Grouped F1 (95% CI)','Grouped BA','Grouped AUC']]
for name,label in [('majority','Majority'),('composition','Length + AA'),('layer_3','ESM-2 layer 3'),('layer_6','ESM-2 layer 6'),('shuffled_layer_6','Shuffled labels')]:
    q=g[name]; T.append([label,fmt(r[name]['macro_f1']),fmt(q['macro_f1'])+' '+interval(q['macro_f1_ci']),fmt(q['balanced_accuracy']),fmt(q['auroc'])])
table(T,[103,70,152,72,78])
img('baselines_and_splits.png',450,244)
para(f"Figure 1. Macro-F1 and 95% component-bootstrap intervals. Majority tests prevalence; length + amino-acid fractions test simple shortcuts; shuffled training labels test the fitted pipeline against label disruption. Grouped layer 6 minus composition: {fmt(d['estimate'])} {interval(d['ci'])}. The paired interval includes zero. Layer 3 leads on the random split, layer 6 on the grouped split; no consistent decline across depths. Random vs grouped results are descriptive rather than paired.",'PaperSmall')
para(f"Grouped layer 6 confusion (rows true, columns predicted; cytoplasm, nucleus): {g['layer_6']['confusion']}. Class precision {list(map(fmt,g['layer_6']['precision']))}; recall {list(map(fmt,g['layer_6']['recall']))}. All class metrics and predictions are in the repository.",'PaperSmall')
story.append(PageBreak())
heading('Intervention on the frozen final-layer readout')
para('For standardized pooled representation z and learned unit logistic weight vector u, target z_new = z - a (z dot u) u. For each of 20 seeded random unit directions v, use z_new = z - a (z dot u) v (strength a): equal per-protein L2 displacement in standardized coordinates, differing orientation. The original classifier remains frozen; compare to the unmodified readout. At a=1 the target removes all logit variation by construction (logit = intercept); this is a readout dependence check, not a discovery of an ESM-2 computation.')
img('interventions.png',480,216)
para('Figure 2. Mean random-direction outcome and min-max range across 20 directions (descriptive, not 20 independent biological samples). Strength 0 is the unmodified classifier. The right panel measures mean absolute probability change.','PaperSmall')
T=[['Strength','Target F1','Random mean F1','Target flip','Random flip','Matched L2']]
for a in [0,.25,.5,1.]:
    t=rows[(rows.strength==a)&(rows.condition=='targeted')].iloc[0]; q=rows[(rows.strength==a)&(rows.condition=='matched_random')]
    T.append([a,fmt(t.macro_f1),fmt(q.macro_f1.mean()),fmt(t.flip_rate),fmt(q.flip_rate.mean()),fmt(t.mean_displacement_z)])
table(T,[62,71,91,75,79,97])
para(f"Predefined strength 0.5: target minus mean matched-random macro-F1 {fmt(dd)}; paired 95% component-bootstrap interval {interval(dc)}. Displacements are equal in the standardized feature space, not necessarily in raw embedding coordinates (both recorded). The interval includes zero. At half strength the mean absolute probability change is 0.0545 (target) versus 0.0022 (random), with 2.5% versus 0% flips. At full removal the targeted F1 is the majority baseline by construction. The orientation effect is mathematically expected; no native causal claim follows.")
heading('Interpretation')
para('The probe establishes linear recoverability within the chosen cohort. The composition comparison tests incremental signal beyond simple global features, but not against exhaustive biological shortcuts. The intervention is a sanity check of the downstream geometry: a specificity comparison within the fitted readout cannot make a native masked-LM causal claim.')
story.append(PageBreak())
heading('What this experiment does not show')
para('<b>Decodability is not causal use.</b> A supervised linear probe can recover a label not computed by the original model. The downstream head is our classifier, not an ESM-2 native localization predictor.')
para('<b>Readout intervention is not native model computation.</b> The projection is mathematically tailored to the classifier. Random magnitude matching controls only an aspect of perturbation; it does not ensure in-distribution representations. No hidden-state intervention through subsequent layers or activation patching was executed.')
para('<b>Homology and pretraining.</b> The published partitions and local alignment components mitigate obvious relatedness but cannot rule out remote homologues, family/taxonomy shortcuts or overlap with the pretraining corpus. The small test and component intervals do not generalize to all proteins. Localization annotations are neither family labels nor comprehensive functional evidence.')
para('<b>No biosecurity safeguard demonstrated.</b> This is a benign research-method exercise, not evidence that a harmful capability can be detected, removed or prevented. Further work needs a defensible native target, validated intermediate intervention, independent data and robust controls.')
heading('Reproduction and resources')
para(f"Real checkpoint, real dataset, CPU only. Data audit {p['seconds']:.1f}s; pilot {pilot['seconds']:.1f}s; full extraction {em['seconds']:.1f}s; probe and intervention evaluation {rt['seconds']:.1f}s. Extraction peak RSS {em['max_rss_kib']/1024:.0f} MiB (Linux process high-water mark, includes libraries). Six synthetic unit tests passed separately; no synthetic biological results. No paid resources used.")
para('Reproduce from the archive: pip install the CPU PyTorch wheel and requirements; run <b>python study.py download</b>, then prepare, pilot, embed, evaluate, figures; run <b>python -m unittest discover -s tests -v</b>. See README, protocol.json, METHODS.md, accession manifest, prediction tables and environment versions. Model weights and raw data are downloaded separately. Dataset SHA-256:', 'PaperSmall')
para(prov['dataset_sha256'],'PaperSmall')
heading('References and provenance')
para('[1] Thumuluri V, Almagro Armenteros JJ, Johansen AR, Nielsen H, Winther O. DeepLoc 2.0. Nucleic Acids Res. 2022;50:W228-W234. doi:10.1093/nar/gkac278. Official data: services.healthtech.dtu.dk/services/DeepLoc-2.0/.','PaperSmall')
para('[2] Lin Z et al. Evolutionary-scale prediction of atomic-level protein structure with a language model. Science. 2023;379:1123-1130. doi:10.1126/science.ade2574.','PaperSmall')
para('[3] Meta FAIR ESM-2 checkpoint: huggingface.co/facebook/esm2_t6_8M_UR50D (MIT). UniProt copyrightable database content: CC BY 4.0; derivative CSV-specific terms unconfirmed, so raw sequences not redistributed.','PaperSmall')
para('<b>Development note:</b> AI assistance was used materially for study design, implementation, experiment execution, analysis and drafting. The named investigator should review and independently reproduce the study before publication.','PaperSmall')
def footer(c,doc):
    c.setFillColor(colors.black); c.setFont('Helvetica',8); c.line(54,41,541,41); c.drawString(54,29,'Protein representations | Research note'); c.drawRightString(541,29,str(doc.page))
SimpleDocTemplate(output,pagesize=A4,rightMargin=54,leftMargin=54,topMargin=42,bottomMargin=54,title='Protein Representations Under Controlled Evaluation',author='Athina Kanellatou').build(story,onFirstPage=footer,onLaterPages=footer)
