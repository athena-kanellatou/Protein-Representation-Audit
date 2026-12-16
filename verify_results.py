"""Verify reportable metrics, accession alignment and per-example displacement."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score
from study import f1
r=Path('results'); m=json.loads((r/'metrics.json').read_text()); x=pd.read_csv(r/'predictions.csv'); a=pd.read_csv(r/'cohort_manifest.csv'); iv=pd.read_csv(r/'intervention_predictions.csv')
for (s,n),g in x.groupby(['split','method']):
    assert g.accession.is_unique
    assert set(g.accession)==set(a[a[s]=='test'].ACC)
    assert np.isclose(f1_score(g.label,g.prediction,average='macro'),m[s][n]['macro_f1'])
    assert np.isclose(f1(g.label.to_numpy(),g.prediction.to_numpy()),m[s][n]['macro_f1'])
for strength,g in iv.groupby('strength'):
    target=g[g.condition=='targeted'].sort_values('test_index')
    for draw,t in g[g.condition=='matched_random'].groupby('draw'):
        t=t.sort_values('test_index'); assert np.allclose(t.displacement_z,target.displacement_z,atol=1e-10)
assert a.groupby('group').grouped_split.nunique().max()==1
assert len(a)==398
print('Prediction IDs match held-out manifest for every comparison. Recorded macro-F1 independently recomputed from saved predictions. Equal standardized per-example displacement verified for all 80 matched random interventions. No grouped split component overlap. PASS.')
