"""Latent-only multimodal fusion and validation-ARI clustering selection."""
from pathlib import Path
import json
import hashlib
import numpy as np
import torch
import h5py
from anndata.io import read_elem
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score
from threadpoolctl import threadpool_limits
from ._clustering_backend import leiden_clusters, embedding_graph
from .config import RunConfig
from .data import load_contexts
from .trainer import load_run

def fuse_latents(rna,atac,rna_weight=.5,mode='concat',normalization='rms',fit_indices=None):
    rna=np.asarray(rna,dtype=np.float64);atac=np.asarray(atac,dtype=np.float64)
    if rna.shape!=atac.shape or rna.ndim!=2 or not np.isfinite(rna).all() or not np.isfinite(atac).all():
        raise ValueError('latent blocks must be finite with matching shapes')
    if not 0<=rna_weight<=1 or mode not in ('concat','mean') or normalization not in ('rms','std'):
        raise ValueError('invalid fusion profile')
    fit=np.arange(len(rna)) if fit_indices is None else np.asarray(fit_indices)
    if not len(fit):raise ValueError('empty fusion fitting subset')
    def normalize(x):
        center=x[fit].mean(0);centered=x-center
        scale=(np.sqrt(np.mean(np.sum(centered[fit]**2,axis=1))) if normalization=='rms'
               else centered[fit].std(0))
        return centered/np.maximum(scale,1e-6)
    r,a=normalize(rna),normalize(atac)
    if mode=='mean':return rna_weight*r+(1-rna_weight)*a
    return np.concatenate((np.sqrt(rna_weight)*r,np.sqrt(1-rna_weight)*a),axis=1)

def match_leiden(graph,k,seed=42,budget=100):
    """Find first exact count; never receives reference labels or ARI."""
    seen={};trace=[]
    def evaluate(res):
        res=round(float(res),12)
        if res in seen:return seen[res]
        labels=leiden_clusters(graph,resolution=res,seed=seed)
        count=len(np.unique(labels));trace.append(dict(resolution=res,count=count))
        seen[res]=(labels,count)
        return labels,count
    low,high=.001,1.
    for res in [.5,1.,2.,4.,8.,16.,32.]:
        labels,count=evaluate(res)
        if count==k:return labels,trace
        if count>k:high=res;break
        low=res
    else: high=64.
    original=(low,high)
    for _ in range(24):
        mid=(low+high)/2
        labels,count=evaluate(mid)
        if count==k:return labels,trace
        if count<k:low=mid
        else:high=mid
    for res in np.linspace(*original,60):
        if len(trace)>=budget:break
        labels,count=evaluate(res)
        if count==k:return labels,trace
    raise ValueError(f'No exact K={k} Leiden partition in {len(trace)} count-only attempts')

def extract_latents(checkpoint,output_dir,device='cuda',batch_size=128):
    out=Path(output_dir)
    model,state,pres=load_run(checkpoint,device)
    cfg=RunConfig.from_dict(state['config']);contexts,_=load_contexts(cfg)
    for c in contexts:
        if c.genes.tolist()!=state['genes']: raise ValueError('checkpoint ordered gene identities differ')
        if not np.array_equal(c.available,pres[c.modality].available): raise ValueError('checkpoint availability differs')
        saved=state['splits'][c.key]
        expected=saved['train']+saved['validation']+saved.get('test',[])
        if len(expected)!=len(set(expected)) or set(expected)!=set(c.spots):
            raise ValueError('checkpoint spot/split identities differ')
        lookup={spot:i for i,spot in enumerate(c.spots)}
        c.train_indices=np.asarray([lookup[s] for s in saved['train']],dtype=np.int64)
        c.val_indices=np.asarray([lookup[s] for s in saved['validation']],dtype=np.int64)
        c.test_indices=np.asarray([lookup[s] for s in saved.get('test',[])],dtype=np.int64)
    if cfg.max_rows is not None or cfg.max_features is not None:
        raise ValueError('full validation requires all rows and genes')
    out.mkdir(parents=True,exist_ok=False)
    metadata={'checkpoint':str(Path(checkpoint).resolve()),'checkpoint_sha256':hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
              'genes':len(state['genes']),'slices':{},'label_key':'Combined_Clusters_annotation'}
    for sid in state['slices']:
        selected={c.modality:c for c in contexts if c.slice==sid}
        if set(selected)!= {'rna','atac'}:continue
        ref=selected['rna'];blocks={}
        for modality,c in selected.items():
            rows=[];lookup={s:i for i,s in enumerate(c.spots)}
            order=np.asarray([lookup[s] for s in ref.spots])
            with torch.no_grad():
                for start in range(0,len(order),batch_size):
                    x=torch.tensor(c.batch(order[start:start+batch_size],pres[modality]),device=device)
                    mask=torch.tensor(np.broadcast_to(c.available,x.shape).copy(),device=device)
                    rows.append(model.encode(x,state['modalities'].index(modality),mask).cpu().numpy())
            blocks[modality]=np.concatenate(rows)
        # Labels are not stored in latent training caches; only the evaluator reads them.
        np.savez_compressed(out/f'{sid}.npz',**blocks,spots=ref.spots,spatial=ref.coordinates,
                            train=ref.train_indices,validation=ref.val_indices,test=ref.test_indices)
        diagnostics={}
        for modality,z in blocks.items():
            svals=np.linalg.svd(z-z.mean(0),compute_uv=False)
            energy=svals**2/max(np.sum(svals**2),1e-20)
            diagnostics[modality]=dict(mean_feature_std=float(z.std(0).mean()),
                                       effective_rank=float(np.exp(-np.sum(energy*np.log(energy+1e-30)))))
        metadata['slices'][sid]=dict(path=ref.path,spots=len(ref.spots),
                    train=len(ref.train_indices),validation=len(ref.val_indices),test=len(ref.test_indices),
                    latent_diagnostics=diagnostics)
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    return metadata

def _labels(meta,sid,spots):
    with h5py.File(meta['slices'][sid]['path']) as f:
        obs=read_elem(f['obs'])
    labels=obs.loc[spots,meta['label_key']]
    if labels.isna().any() or any(not str(v).strip() for v in labels): raise ValueError('incomplete annotations')
    return np.asarray(labels.astype(str).to_numpy(),dtype=str)

def search_fusion(latent_dir,weights=(.25,.5,.75),neighbors=(10,20,40),modes=('concat','mean'),normalizations=('rms','std'),target_counts=None,output_name='fusion_search.json'):
    """Transductive feature graph; validation labels only determine the chosen profile."""
    root=Path(latent_dir);meta=json.loads((root/'metadata.json').read_text())
    counts={'11':8,'13':12,'18':14} if target_counts is None else target_counts
    summary={'selection':'validation ARI only; Leiden primary, KMeans secondary','slices':{}}
    with threadpool_limits(limits=4):
        for sid in meta['slices']:
            data=np.load(root/f'{sid}.npz');labels=_labels(meta,sid,data['spots'])
            k=counts[sid];val=data['validation']
            candidates=[]
            for mode in modes:
                for normalization in normalizations:
                    for weight in weights:
                        features=fuse_latents(data['rna'],data['atac'],weight,mode,normalization,data['train'])
                        km=KMeans(n_clusters=k,n_init=20,random_state=42).fit_predict(features)
                        km_ari=float(adjusted_rand_score(labels[val],km[val]))
                        for nn in neighbors:
                            profile=dict(mode=mode,normalization=normalization,rna_weight=weight,neighbors=nn)
                            graph=embedding_graph(features,nn)
                            try:
                                le,trace=match_leiden(graph,k)
                            except ValueError as e:
                                candidates.append(dict(profile=profile,error=str(e)));continue
                            candidates.append(dict(profile=profile,validation_leiden=float(adjusted_rand_score(labels[val],le[val])),
                                                   validation_kmeans=km_ari,count=k,resolution=trace[-1]['resolution'],count_search_trace=trace))
            valid=[c for c in candidates if 'error' not in c]
            if not valid:raise ValueError(f'no feasible fusion for slice {sid}')
            best=max(valid,key=lambda c:(c['validation_leiden'],c['validation_kmeans']))
            summary['slices'][sid]={'selected':best,'candidates':candidates}
            print(sid,'best validation ARI',best['validation_leiden'],best['profile'],flush=True)
    summary['macro_validation_leiden']=float(np.mean([v['selected']['validation_leiden'] for v in summary['slices'].values()]))
    (root/output_name).write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary

def final_clusters(latent_dir,selection,output_dir,seeds=(42,0,1)):
    """Call only after the run and fusion choices have been frozen."""
    root=Path(latent_dir);out=Path(output_dir);out.mkdir(parents=True,exist_ok=False)
    meta=json.loads((root/'metadata.json').read_text());results={}
    with threadpool_limits(limits=4):
        for sid,item in selection['slices'].items():
            data=np.load(root/f'{sid}.npz');labels=_labels(meta,sid,data['spots'])
            p=item['selected']['profile'];k=item['selected']['count']
            z=fuse_latents(data['rna'],data['atac'],p['rna_weight'],p['mode'],p['normalization'],data['train'])
            graph=embedding_graph(z,p['neighbors'])
            rows=[];predictions={}
            for seed in seeds:
                leiden,trace=match_leiden(graph,k,seed)
                km=KMeans(n_clusters=k,n_init=20,random_state=seed).fit_predict(z)
                predictions[f'leiden_{seed}']=leiden;predictions[f'kmeans_{seed}']=km
                row={'seed':seed,'count':k,'resolution':trace[-1]['resolution'],'count_search_trace':trace}
                for split,indices in [('test',data['test']),('validation',data['validation']),('full',np.arange(len(labels)))]:
                    for name,pred in [('leiden',leiden),('kmeans',km)]:
                        row[f'{split}_{name}_ari']=float(adjusted_rand_score(labels[indices],pred[indices]))
                        row[f'{split}_{name}_nmi']=float(normalized_mutual_info_score(labels[indices],pred[indices]))
                rows.append(row)
            np.savez_compressed(out/f'{sid}_clusters.npz',X_fused=z,z_rna=data['rna'],z_atac=data['atac'],
                     spots=data['spots'],spatial=data['spatial'],reference=labels,train=data['train'],
                     validation=data['validation'],test=data['test'],**predictions)
            results[sid]={'profile':p,'scores':rows}
    (out/'metrics.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    return results
