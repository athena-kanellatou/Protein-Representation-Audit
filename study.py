"""Small frozen-protein-representation study; run individual stages from repo root."""
import argparse, csv, hashlib, json, os, platform, resource, sys, time, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (f1_score, balanced_accuracy_score, roc_auc_score,
                             precision_recall_fscore_support, confusion_matrix)
from sklearn.dummy import DummyClassifier

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
P = json.loads(Path("protocol.json").read_text())
D = Path("data"); R = Path("results"); F = Path("figures")
AA = "ACDEFGHIKLMNPQRSTVWY"
LOCS = ["Cytoplasm","Nucleus","Extracellular","Cell membrane","Mitochondrion","Plastid",
        "Endoplasmic reticulum","Lysosome/Vacuole","Golgi apparatus","Peroxisome"]
MODEL_FILES = ["config.json","vocab.txt","tokenizer_config.json","special_tokens_map.json","model.safetensors"]
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name, value):
    (R/name).write_text(json.dumps(value, indent=2, default=lambda x: x.item() if isinstance(x,np.generic) else str(x))+"\n")
def download():
    paths = [(P["dataset_url"], D/"raw/deeploc.csv")] + [
        (f'https://huggingface.co/{P["model"]}/resolve/{P["revision"]}/{f}',D/"model"/f) for f in MODEL_FILES]
    for url,path in paths:
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            tmp=path.with_suffix(path.suffix+".part")
            urllib.request.urlretrieve(url,tmp); tmp.replace(path)
    if digest(paths[0][1])!=P["dataset_sha256"]: raise ValueError("Dataset checksum changed")
    save("provenance.json",{"dataset_sha256":digest(paths[0][1]),"model":P["model"],"revision":P["revision"],
      "model_sha256":{f:digest(D/"model"/f) for f in MODEL_FILES},"protocol_sha256":digest("protocol.json")})
def eligible(raw):
    a=raw.copy(); counts={"source_rows":len(a)}
    def filt(mask,name):
        nonlocal a
        counts[name]=int((~mask).sum()); a=a.loc[mask].copy()
    filt(a[LOCS].isin([0,1]).all(axis=1),"invalid_labels")
    filt(a[LOCS].sum(axis=1).eq(1)&(a.Cytoplasm.eq(1)|a.Nucleus.eq(1)),"not_exclusive_target")
    filt(a.Sequence.str.fullmatch(f"[{AA}]+",na=False),"noncanonical")
    filt(a.Sequence.str.len().between(P["min_length"],P["max_length"]),"length")
    filt(a.Partition.isin(range(5))&a.ACC.notna(),"invalid_id_partition")
    a["label"]=a.Nucleus.astype(int)
    conflicts=a.groupby("Sequence").label.transform("nunique").gt(1)
    filt(~conflicts,"conflicting_sequences")
    cross=a.groupby("Sequence").Partition.transform("nunique").gt(1)
    filt(~cross,"duplicate_cross_partition")
    a=a.sort_values("ACC")
    filt(~a.Sequence.duplicated(),"duplicate_same_partition")
    filt(~a.ACC.duplicated(keep=False),"duplicate_accession")
    counts["eligible"]=len(a)
    return a,counts
def groups(seqs):
    from Bio.Align import PairwiseAligner, substitution_matrices
    aligner=PairwiseAligner(mode="local")
    aligner.substitution_matrix=substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score=-11; aligner.extend_gap_score=-1
    parent=list(range(len(seqs))); edges=[]
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]; i=parent[i]
        return i
    for i,a in enumerate(seqs):
        for j in range(i):
            b=seqs[j]
            alns=aligner.align(a,b)
            if not alns: continue
            al=alns[0]; ai,bi=al.indices
            both=(ai>=0)&(bi>=0)
            if (ai>=0).sum()/len(a)<P["audit_min_coverage_each"] or (bi>=0).sum()/len(b)<P["audit_min_coverage_each"]: continue
            ident=sum(a[x]==b[y] for x,y in zip(ai[both],bi[both]))/len(ai)
            if ident>=P["audit_min_identity"]:
                parent[find(i)]=find(j); edges.append((i,j,ident))
    return np.array([find(i) for i in range(len(seqs))]),edges
def check_splits(a):
    assert a.ACC.is_unique and a.Sequence.is_unique
    assert a.groupby("group").grouped_split.nunique().max()==1
    for split in ["grouped_split","random_split"]:
        for part in ["train","dev","test"]:
            assert set(a.loc[a[split]==part,"label"])=={0,1}
def prepare():
    start=time.monotonic()
    path=D/"raw/deeploc.csv"
    if digest(path)!=P["dataset_sha256"]: raise ValueError("dataset checksum mismatch")
    a,counts=eligible(pd.read_csv(path))
    samples=[]; rng=np.random.default_rng(P["seed"])
    for _,g in a.groupby(["Partition","label"],sort=True):
        if len(g)<P["per_class_partition"]: raise ValueError("insufficient sample")
        samples.append(g.iloc[rng.choice(len(g),P["per_class_partition"],replace=False)])
    a=pd.concat(samples).sort_values("ACC").reset_index(drop=True)
    a["group"],edges=groups(a.Sequence.tolist())
    pd.DataFrame([(a.ACC[i],a.ACC[j],ident) for i,j,ident in edges],
                 columns=["accession_a","accession_b","identity"]).to_csv(R/"audit_edges.csv",index=False)
    cross=a.groupby("group").Partition.transform("nunique").gt(1)
    counts["sampled"]=len(a); counts["cross_partition_audit_excluded"]=int(cross.sum())
    a=a.loc[~cross].copy().reset_index(drop=True)
    a["grouped_split"]=a.Partition.map({0:"train",1:"train",2:"train",3:"dev",4:"test"})
    tr,rest=train_test_split(np.arange(len(a)),test_size=.4,random_state=P["seed"],stratify=a.label)
    de,te=train_test_split(rest,test_size=.5,random_state=P["seed"],stratify=a.label.iloc[rest])
    a["random_split"]=""; a.loc[tr,"random_split"]="train"; a.loc[de,"random_split"]="dev"; a.loc[te,"random_split"]="test"
    check_splits(a)
    a.to_csv(D/"cohort.csv",index=False)
    a[["ACC","Kingdom","Partition","label","group","grouped_split","random_split"]].assign(length=a.Sequence.str.len()).to_csv(R/"cohort_manifest.csv",index=False)
    summaries={}
    for s in ["grouped_split","random_split"]:
        summaries[s]={}
        for part,g in a.groupby(s):
            summaries[s][part]={"n":len(g),"groups":g.group.nunique(),"labels":g.label.value_counts().sort_index().to_dict(),
                "mean_length":g.Sequence.str.len().mean(),"kingdoms":g.Kingdom.value_counts().to_dict()}
    counts.update({"retained":len(a),"audit_edges":len(edges),"audit_groups_retained":a.group.nunique(),
      "random_cross_split_components":int(a.groupby("group").random_split.nunique().gt(1).sum()),
      "seconds":time.monotonic()-start,"splits":summaries})
    save("preparation.json",counts); print(json.dumps(counts,default=str))
def composition(seqs):
    return np.array([[len(s)]+[s.count(c)/len(s) for c in AA] for s in seqs])
def pool_numpy(h,attention,special):
    mask=np.asarray(attention,dtype=bool)&~np.asarray(special,dtype=bool)
    if not mask.sum(axis=1).min(): raise ValueError("empty residue mask")
    return (h*mask[:,:,None]).sum(axis=1)/mask.sum(axis=1)[:,None]
def extract(a):
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    torch.set_num_threads(P["torch_threads"])
    tokenizer=AutoTokenizer.from_pretrained(D/"model",local_files_only=True)
    lm=AutoModelForMaskedLM.from_pretrained(D/"model",local_files_only=True).eval()
    lm.requires_grad_(False)
    out={l:[] for l in P["layers"]}
    with torch.inference_mode():
        for k in range(0,len(a),P["batch_size"]):
            seqs=a.Sequence.iloc[k:k+P["batch_size"]].tolist()
            t=tokenizer(seqs,padding=True,truncation=False,return_special_tokens_mask=True,return_tensors="pt")
            mask=t.pop("special_tokens_mask").numpy()
            assert np.array_equal((t["attention_mask"].numpy().astype(bool)&~mask.astype(bool)).sum(1),[len(s) for s in seqs])
            hidden=lm(**t,output_hidden_states=True).hidden_states
            for l in out:
                out[l].append(pool_numpy(hidden[l].numpy(),t["attention_mask"].numpy(),mask))
            if k%80==0: print(f"embedded {min(k+P['batch_size'],len(a))}/{len(a)}",flush=True)
    arr={str(l):np.concatenate(v) for l,v in out.items()}
    for x in arr.values(): assert x.shape==(len(a),320) and np.isfinite(x).all()
    return arr,sum(x.numel() for x in lm.parameters())
def probe(X,y,tr,de,shuffle=False):
    yy=y[tr].copy()
    if shuffle: yy=np.random.default_rng(P["seed"]+17).permutation(yy)
    scores=[]; best=None; best_score=-1
    for c in P["regularization"]:
        m=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=2000,random_state=P["seed"]))
        m.fit(X[tr],yy)
        score=f1_score(y[de],m.predict(X[de]),average="macro",labels=[0,1],zero_division=0)
        scores.append({"C":c,"dev_macro_f1":score})
        if score>best_score: best_score=score; best=m
    return best,scores
def pilot():
    start=time.monotonic()
    a=pd.read_csv(D/"cohort.csv")
    # Development-only pilot: 20 per class train and 10 per class dev.
    p=pd.concat([g.head(20 if part=="train" else 10) for (part,l),g in a[a.grouped_split!="test"].groupby(["grouped_split","label"])],ignore_index=True)
    x,n=extract(p); y=p.label.to_numpy(); tr=np.flatnonzero(p.grouped_split=="train"); de=np.flatnonzero(p.grouped_split=="dev")
    m1,s1=probe(composition(p.Sequence),y,tr,de); m2,s2=probe(x["6"],y,tr,de)
    save("pilot.json",{"n":len(p),"train":len(tr),"dev":len(de),"model_parameter_count":n,"shape":list(x["6"].shape),
        "variable_features":int((x["6"].std(0)>0).sum()),"composition_dev_macro_f1":f1_score(y[de],m1.predict(composition(p.Sequence)[de]),average="macro"),
        "final_dev_macro_f1":f1_score(y[de],m2.predict(x["6"][de]),average="macro"),"seconds":time.monotonic()-start,
        "max_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
def embed():
    start=time.monotonic()
    a=pd.read_csv(D/"cohort.csv"); x,n=extract(a)
    np.savez_compressed(D/"embeddings.npz",ids=a.ACC.to_numpy(dtype=str),**x)
    save("embedding_manifest.json",{"cohort_sha256":digest(D/"cohort.csv"),"cache_sha256":digest(D/"embeddings.npz"),"model":P["model"],
      "revision":P["revision"],"layers":P["layers"],"parameter_count":n,"n":len(a),"seconds":time.monotonic()-start,
      "max_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"pool":"mean nonpadding nonspecial residues"})
def metrics(y,p,prob):
    pr,rc,_,support=precision_recall_fscore_support(y,p,labels=[0,1],zero_division=0)
    return {"macro_f1":f1_score(y,p,average="macro",labels=[0,1],zero_division=0),"balanced_accuracy":balanced_accuracy_score(y,p),
        "auroc":roc_auc_score(y,prob),"precision":pr.tolist(),"recall":rc.tolist(),"support":support.tolist(),"confusion":confusion_matrix(y,p,labels=[0,1]).tolist()}
def bootstrap_indices(y,groups):
    rng=np.random.default_rng(P["seed"]+761)
    blocks=[np.where(groups==g)[0] for g in np.unique(groups)]
    for _ in range(P["bootstrap_replicates"]):
        ii=np.concatenate([blocks[j] for j in rng.integers(len(blocks),size=len(blocks))])
        if len(np.unique(y[ii]))==2: yield ii
def f1(y,p):
    return float(np.mean([2*np.sum((y==c)&(p==c))/max(1,np.sum(y==c)+np.sum(p==c)) for c in (0,1)]))
def ci(vals):
    return {"low":float(np.quantile(vals,.025)),"high":float(np.quantile(vals,.975)),"draws":len(vals)}
def perturb(z,u,v,alpha):
    # exactly matched Euclidean displacement in standardized coordinates
    return z-alpha*(z@u)[:,None]*v[None,:]
def intervene(m,X,y,groups):
    scaler,lr=m.steps[0][1],m.steps[1][1]
    z=scaler.transform(X); u=lr.coef_[0]/np.linalg.norm(lr.coef_[0])
    orig=lr.predict(z); prob=lr.predict_proba(z)[:,1]
    rng=np.random.default_rng(P["seed"]+93)
    vs=rng.normal(size=(P["random_directions"],z.shape[1])); vs/=np.linalg.norm(vs,axis=1)[:,None]
    rows=[]; preds_by_condition={}; records=[]
    for alpha in P["intervention_strengths"]:
        for name,vs_ in [("targeted",[u]),("matched_random",vs)]:
            for i,v in enumerate(vs_):
                zp=perturb(z,u,v,alpha); pred=lr.predict(zp); proba=lr.predict_proba(zp)[:,1]
                row={"strength":alpha,"condition":name,"draw":i,**metrics(y,pred,proba),
                  "mean_abs_probability_change":float(np.mean(abs(proba-prob))),"flip_rate":float(np.mean(pred!=orig)),
                  "mean_displacement_z":float(np.linalg.norm(zp-z,axis=1).mean()),
                  "mean_displacement_raw":float(np.linalg.norm((zp-z)*scaler.scale_,axis=1).mean())}
                rows.append(row); preds_by_condition.setdefault((alpha,name),[]).append(pred)
                for k in range(len(y)):
                    records.append({"strength":alpha,"condition":name,"draw":i,"test_index":k,"label":y[k],"prediction":pred[k],"probability":proba[k],
                        "original_probability":prob[k],"displacement_z":np.linalg.norm(zp[k]-z[k])})
    a=preds_by_condition[(.5,"targeted")][0]; rs=preds_by_condition[(.5,"matched_random")]
    diffs=[f1(y[ii],a[ii])-np.mean([f1(y[ii],r[ii]) for r in rs]) for ii in bootstrap_indices(y,groups)]
    save("interventions.json",{"rows":rows,"primary_strength":.5,"paired_macro_f1_difference":f1(y,a)-np.mean([f1(y,r) for r in rs]),"paired_ci":ci(diffs),
        "intercept":lr.intercept_[0],"coef_norm":np.linalg.norm(lr.coef_[0])})
    pd.DataFrame(records).to_csv(R/"intervention_predictions.csv",index=False)
def evaluate():
    start=time.monotonic()
    a=pd.read_csv(D/"cohort.csv"); cache=np.load(D/"embeddings.npz",allow_pickle=False)
    manifest=json.loads((R/"embedding_manifest.json").read_text())
    assert manifest["cohort_sha256"]==digest(D/"cohort.csv") and manifest["cache_sha256"]==digest(D/"embeddings.npz")
    assert np.array_equal(cache["ids"],a.ACC.to_numpy(dtype=str))
    y=a.label.to_numpy(); x={"composition":composition(a.Sequence),"layer_3":cache["3"],"layer_6":cache["6"],"shuffled_layer_6":cache["6"]}
    result={}; recs=[]
    for split in ["random_split","grouped_split"]:
        tr,de,te=[np.flatnonzero(a[split]==part) for part in ["train","dev","test"]]
        g=a.group.to_numpy()[te]; yt=y[te]; block=list(bootstrap_indices(yt,g))
        result[split]={}; preds={}
        for name in ["majority",*x]:
            if name=="majority":
                m=DummyClassifier(strategy="most_frequent").fit(np.zeros((len(tr),1)),y[tr])
                inp=np.zeros((len(te),1)); scores=[]
            else:
                m,scores=probe(x[name],y,tr,de,name.startswith("shuffled")); inp=x[name][te]
            p=m.predict(inp); prob=m.predict_proba(inp)[:,1]
            r=metrics(yt,p,prob); r["macro_f1_ci"]=ci([f1(yt[ii],p[ii]) for ii in block]); r["development_grid"]=scores
            if name!="majority": r["chosen_C"]=m.steps[1][1].C
            result[split][name]=r; preds[name]=p
            for idx,pr,pp in zip(te,p,prob):
                recs.append({"split":split,"method":name,"accession":a.ACC.iloc[idx],"label":int(y[idx]),"group":int(a.group.iloc[idx]),"prediction":int(pr),"probability":float(pp)})
            if split=="grouped_split" and name=="layer_6": intervene(m,inp,yt,g)
        vals=[f1(yt[ii],preds["layer_6"][ii])-f1(yt[ii],preds["composition"][ii]) for ii in block]
        result[split]["paired_final_minus_composition"]={"estimate":f1(yt,preds["layer_6"])-f1(yt,preds["composition"]),"ci":ci(vals)}
    save("metrics.json",result); pd.DataFrame(recs).to_csv(R/"predictions.csv",index=False)
    save("evaluation_runtime.json",{"seconds":time.monotonic()-start,"max_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "python":sys.version,"platform":platform.platform()})
def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"text.color":"black","axes.labelcolor":"black","xtick.color":"black","ytick.color":"black"})
    m=json.loads((R/"metrics.json").read_text()); prep=json.loads((R/"preparation.json").read_text())
    styles={"random_split":"#9d9d9d","grouped_split":"#333333"}
    names=["majority","composition","layer_3","layer_6","shuffled_layer_6"]
    labels=["Majority","Length + AA","Layer 3","Layer 6","Shuffled"]
    def bars(keys,fn,heading):
        fig,ax=plt.subplots(figsize=(7,3.8)); v=np.arange(len(keys))
        for k,split in enumerate(styles):
            r=[m[split][n] for n in keys]; vals=np.array([t["macro_f1"] for t in r])
            lows=np.array([t["macro_f1_ci"]["low"] for t in r]); highs=np.array([t["macro_f1_ci"]["high"] for t in r])
            off=(k-.5)*.34; ax.bar(v+off,vals,.32,color=styles[split],label=f"{split.split('_')[0].title()} (n={prep['splits'][split]['test']['n']})"); ax.vlines(v+off,lows,highs,color="black",linewidth=1.1)
        ax.set_xticks(v,[labels[names.index(n)] for n in keys]); ax.set_ylim(0,1.05); ax.set_ylabel("Test macro-F1"); ax.set_title(heading); ax.legend(frameon=False,loc="upper left",fontsize=8); ax.spines[["top","right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(F/fn,dpi=180); plt.close(fig)
    bars(names,"baselines_and_splits.png","Baselines and frozen protein representations")
    bars(["layer_3","layer_6"],"layers.png","Decodability at two depths")
    data=pd.DataFrame(json.loads((R/"interventions.json").read_text())["rows"])
    fig,ax=plt.subplots(1,2,figsize=(8,3.6))
    for j,key in enumerate(["macro_f1","mean_abs_probability_change"]):
        for name,c,lin in [("targeted","black","-"),("matched_random","#777777","--")]:
            g=data[data.condition==name].groupby("strength")[key].agg(["mean","min","max"])
            ax[j].plot(g.index,g["mean"],marker="o",color=c,linestyle=lin,label=name.replace("_"," "))
            if name=="matched_random": ax[j].fill_between(g.index,g["min"],g["max"],color=c,alpha=.16)
        ax[j].set_xlabel("Intervention strength"); ax[j].set_ylabel(["Macro-F1","Mean |probability change|"][j]); ax[j].set_ylim(0,1 if j==0 else .15); ax[j].spines[["top","right"]].set_visible(False)
    ax[0].legend(frameon=False,fontsize=8); fig.tight_layout(); fig.savefig(F/"interventions.png",dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,3.5))
    for name,c,lin in [("targeted","black","-"),("matched_random","#777777","--")]:
        g=data[data.condition==name].groupby("strength")["mean_displacement_z"].mean()
        ax.plot(g.index,g,marker="o",color=c,linestyle=lin,label=name.replace("_"," "))
    ax.set_xlabel("Intervention strength"); ax.set_ylabel("Mean L2 displacement (standardized)"); ax.legend(frameon=False); ax.spines[["top","right"]].set_visible(False); fig.tight_layout(); fig.savefig(F/"displacement.png",dpi=180); plt.close(fig)
def main():
    R.mkdir(exist_ok=True); F.mkdir(exist_ok=True)
    stages={k:globals()[k] for k in ["download","prepare","pilot","embed","evaluate","figures"]}
    ap=argparse.ArgumentParser(); ap.add_argument("stage",choices=stages); args=ap.parse_args()
    t=time.monotonic(); stages[args.stage](); print(f"{args.stage}: {time.monotonic()-t:.2f} s",flush=True)
if __name__=="__main__": main()
