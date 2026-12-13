"""Streaming source-indexed artifacts; full correspondence uses every target key."""
from pathlib import Path
import hashlib
import json
import math
import torch
import numpy as np
import h5py
from .config import RunConfig
from .data import load_contexts
from .bridge import BridgeSchedule,SAMPLER_VERSION,sampler_version
from .sampling import generate

def _strings(f,key,values):
    f.create_dataset(key,data=np.asarray(values,dtype=object),dtype=h5py.string_dtype('utf-8'))

def _load_input(path,modality,state):
    # Source slice identity is irrelevant to the modality-conditioned encoder.
    cfg=RunConfig.from_dict(dict(contexts=[dict(slice='input',modality=modality,path=str(path))],
                                  output_dir='unused',max_features=state['config']['max_features']))
    contexts,_=load_contexts(cfg,inference=True)
    context=contexts[0]
    if context.genes.tolist()!=state['genes']: raise ValueError('inference ordered gene axis differs from checkpoint')
    return context

def export(checkpoint,*,source_path,source_modality,output_path,kind='generate',
           target_modality=None,target_slice=None,target_path=None,batch_size=64,steps=None,device='cpu',
           source_slice=None,he_manifest=None):
    from .trainer import load_run
    out=Path(output_path)
    if out.exists(): raise FileExistsError(f'refusing to overwrite: {out}')
    if kind not in ('generate','encode','correspondence'): raise ValueError('unknown export kind')
    if type(batch_size)!=int or batch_size<1: raise ValueError('batch_size must be positive')
    model,state,pres=load_run(checkpoint,device)
    modalities=state['modalities'];slices=state['slices']
    if source_modality not in modalities: raise ValueError('unknown source modality')
    if kind!='encode' and (target_modality not in modalities or target_slice not in slices):
        raise ValueError('target modality/slice must have been observed during training')
    if he_manifest is not None and (kind!='correspondence' or not model.he_dim):
        raise ValueError('he_manifest is only used for correspondence with an H&E-trained model')
    if kind=='correspondence' and model.he_dim and (not source_slice or not he_manifest):
        raise ValueError('H&E correspondence requires --source-slice and --he-manifest')
    source_he=target_he=None
    source=_load_input(source_path,source_modality,state)
    if not np.array_equal(source.available,pres[source_modality].available): raise ValueError('source availability differs from checkpoint')
    target=None
    if kind=='correspondence':
        if target_path is None: raise ValueError('correspondence requires target_path')
        target=_load_input(target_path,target_modality,state)
        if not np.array_equal(target.available,pres[target_modality].available): raise ValueError('target availability differs from checkpoint')
        if model.he_dim:
            from .histology import load_he
            source_he,source_audit=load_he(he_manifest,source_slice,source.spots,source.coordinates)
            target_he,target_audit=load_he(he_manifest,target_slice,target.spots,target.coordinates)
            if source_he.shape[1]!=model.he_dim or target_he.shape[1]!=model.he_dim:
                raise ValueError('H&E feature dimension differs from checkpoint')
    n=len(source.spots);am=modalities.index(source_modality)
    bm=None if kind=='encode' else modalities.index(target_modality)
    bs=None if kind=='encode' else slices.index(target_slice)
    def correspondence_rows(z,features,start):
        he=None if features is None else torch.as_tensor(features[start:start+len(z)],device=device)
        return model.correspondence_input(z,he)
    def latent_rows(context,modality):
        pieces=[]
        for start in range(0,len(context.spots),batch_size):
            x=torch.tensor(context.batch(np.arange(start,min(start+batch_size,len(context.spots))),pres[modality]),device=device)
            mask=torch.tensor(np.broadcast_to(context.available,x.shape).copy(),device=device)
            z=model.encode(x,modalities.index(modality),mask)
            pieces.append(correspondence_rows(z,target_he,start).cpu())
        return torch.cat(pieces)
    with torch.no_grad():
        target_z=latent_rows(target,target_modality) if target is not None else None
        out.parent.mkdir(parents=True,exist_ok=True)
        # Exclusive creation prevents races from overwriting another run.
        with h5py.File(out,'x') as f:
            f.attrs['kind']=kind;f.attrs['sampler_version']=state['sampler_version']
            f.attrs['noise_family']=state['config'].get('noise_family','laplace')
            f.attrs['source_path']=str(Path(source_path).resolve());f.attrs['source_modality']=source_modality
            f.attrs['checkpoint_sha256']=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
            f.attrs['status']='writing';f.attrs['index_semantics']='source spots'
            _strings(f,'source_spots',source.spots);_strings(f,'genes',source.genes)
            f.create_dataset('spatial',data=source.coordinates)
            if kind=='encode':
                values=f.create_dataset('z',(n,model.latent_dim),dtype='f4')
            elif kind=='generate':
                values=f.create_dataset('standardized',(n,model.n_features),dtype='f4',compression='gzip')
                logs=f.create_dataset('log_normalized',(n,model.n_features),dtype='f4',compression='gzip')
                f.create_dataset('target_feature_available',data=pres[target_modality].available)
                f.attrs['target_modality']=target_modality;f.attrs['target_slice']=target_slice
                f.attrs['unseen_context_combination']=target_slice+'/'+target_modality not in state['trained_contexts']
                f.attrs['reverse_steps']=steps if steps is not None else state['config']['reverse_steps']
                f.attrs['eps']=state['config']['eps'];f.attrs['peak_scale']=state['config']['peak_scale']
                f.attrs['output_units']='standardized and unclipped continuous log-normalized; not raw counts'
            else:
                if model.he_dim:
                    f.attrs['he_audit']=json.dumps(dict(source=source_audit,target=target_audit))
                _strings(f,'target_spots',target.spots)
                f.attrs['target_path']=str(Path(target_path).resolve())
                f.attrs['target_modality']=target_modality
                f.attrs['normalization']='full target key set, per head, then mean heads'
                values=f.create_dataset('P',(n,len(target.spots)),dtype='f4',compression='gzip')
            for start in range(0,n,batch_size):
                stop=min(start+batch_size,n)
                x=torch.tensor(source.batch(np.arange(start,stop),pres[source_modality]),device=device)
                mask=torch.tensor(np.broadcast_to(source.available,x.shape).copy(),device=device)
                z=model.encode(x,am,mask)
                if kind=='encode':
                    values[start:stop]=z.cpu().numpy()
                elif kind=='generate':
                    output=generate(model,x,am,bm,bs,source_mask=mask,
                                    schedule=BridgeSchedule(state['config']['peak_scale'],state['config']['eps'],state['config'].get('noise_family','laplace')),
                                    steps=steps if steps is not None else state['config']['reverse_steps'])
                    array=output.cpu().numpy()
                    values[start:stop]=array;logs[start:stop]=pres[target_modality].inverse(array)
                else:
                    # Two passes over target chunks give exact per-head softmax denominators
                    # without allocating an N_source x N_target GPU matrix.
                    h=model.heads;d=model.latent_dim//h
                    q=model.query(correspondence_rows(z,source_he,start)).reshape(-1,h,d).transpose(0,1)
                    lognorm=torch.full((h,len(z)),float('-inf'),device=device)
                    for j in range(0,len(target_z),batch_size):
                        k=model.key(target_z[j:j+batch_size].to(device)).reshape(-1,h,d).transpose(0,1)
                        logits=q@k.transpose(1,2)/math.sqrt(d)
                        lognorm=torch.logaddexp(lognorm,torch.logsumexp(logits,dim=-1))
                    for j in range(0,len(target_z),batch_size):
                        k=model.key(target_z[j:j+batch_size].to(device)).reshape(-1,h,d).transpose(0,1)
                        logits=q@k.transpose(1,2)/math.sqrt(d)
                        p=(logits-lognorm[:,:,None]).exp().mean(0)
                        values[start:stop,j:j+len(k[0])]=p.cpu().numpy()
            f.attrs['status']='complete'
    return str(out)
