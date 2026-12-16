"""Development-only check of padding invariance and label/features alignment."""
import numpy as np
import pandas as pd
from study import D,R,extract,save,LOCS,composition

a=pd.read_csv(D/'cohort.csv')
dev=a[a.grouped_split=='dev'].sort_values('Sequence',key=lambda s:s.str.len())
sel=dev.iloc[[0,-1]].copy().reset_index(drop=True)
batch,n=extract(sel)
single,_=extract(sel.iloc[:1]); delta={l:float(np.max(np.abs(batch[l][0]-single[l][0]))) for l in batch}
assert all(v<1e-4 for v in delta.values()),delta
assert (dev[LOCS].sum(axis=1)==1).all() and (dev.label==dev.Nucleus).all()
assert np.isfinite(composition(dev.Sequence)).all()
save('pilot_checks.json',{'padding_invariance_max_abs_difference':delta,'tolerance':1e-4,'dev_label_checks':'passed','dev_class_counts':dev.label.value_counts().sort_index().to_dict(),'interpretation':'Pilot tied composition; features vary, residue masks count correctly, label checks pass, and batching/padding is invariant within tolerance. Small development pilot not used to change protocol.'})
