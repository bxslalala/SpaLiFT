"""Joint SpaLIFT training with observed-only normalization and held-out score selection."""
from pathlib import Path
from dataclasses import asdict
import hashlib
import json
import time
import torch
import numpy as np
from .config import RunConfig
from .data import load_contexts,fit_preprocessors,Preprocessor
from .model import SpaLIFT
from .objectives import bridge_loss
from .bridge import BridgeSchedule,SAMPLER_VERSION,sampler_version
from .sampling import generate
from .representation_regularization import variance_covariance_regularizer
from torch.nn import functional as F

def paired_latent_nce(source,target,temperature=.2):
    if len(source)<2: return source.sum()*0+target.sum()*0
    logits=F.normalize(source,dim=-1)@F.normalize(target,dim=-1).T/temperature
    labels=torch.arange(len(source),device=source.device)
    return .5*(F.cross_entropy(logits,labels)+F.cross_entropy(logits.T,labels))

def _json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')

def build_tasks(contexts,weights):
    tasks={name:[] for name,w in weights.items() if w>0}
    for a in contexts:
        for b in contexts:
            if a is b:
                family='reconstruction'
                if 'masked' in tasks and a.available.sum()>1: tasks['masked'].append((a,b))
            elif a.slice==b.slice: family='cross_modal'
            elif a.modality==b.modality: family='cross_slice'
            else: family='multi_slice_multi_omics'
            if family in tasks: tasks[family].append((a,b))
    return {k:v for k,v in tasks.items() if v}

def full_pass_batches(contexts,batch_size,rng):
    batches=[]
    for context in contexts:
        rows=rng.permutation(context.train_indices)
        batches.extend((context,rows[start:start+batch_size]) for start in range(0,len(rows),batch_size))
    rng.shuffle(batches)
    return batches

def _load_histology(manifest,tasks,audit):
    from .histology import load_he
    # Load one image per active slice. Paired contexts can have different row orders.
    active={c.key:c for family in ('cross_slice','multi_slice_multi_omics')
            for pair in tasks.get(family,[]) for c in pair}
    if not active: raise ValueError('he_manifest requires an active cross-slice task')
    cache={};features={};dim=None
    for c in active.values():
        if c.slice not in cache:
            rows,record=load_he(manifest,c.slice,c.spots,c.coordinates)
            if dim is not None and dim!=rows.shape[1]: raise ValueError('H&E feature dimensions differ across slices')
            dim=rows.shape[1]
            cache[c.slice]=(rows,{spot:i for i,spot in enumerate(c.spots)})
            audit.append(dict(component='H&E',context=c.key,**record))
            features[c.key]=rows
        else:
            rows,lookup=cache[c.slice]
            features[c.key]=rows[[lookup[s] for s in c.spots]]
    return features,dim

def _he_batch(features,a,b,ai,bi,device):
    if features is None or a.slice==b.slice: return {}
    return dict(source_he=torch.as_tensor(features[a.key][ai],device=device),
                target_he=torch.as_tensor(features[b.key][bi],device=device))

def _batch(a,b,paired,split,batch_size,rng,source_indices=None):
    pool=getattr(a,split+'_indices')
    ai=rng.choice(pool,size=min(batch_size,len(pool)),replace=False) if source_indices is None else source_indices
    if paired:
        lookup={s:i for i,s in enumerate(b.spots)}
        bi=np.array([lookup[s] for s in a.spots[ai]])
        if not np.isin(bi,getattr(b,split+'_indices')).all(): raise ValueError('paired split inconsistency')
    else:
        pool=getattr(b,split+'_indices')
        bi=rng.choice(pool,size=min(batch_size,len(pool)),replace=False)
    return ai,bi

def task_loss(model,pres,task,family,config,modalities,slices,rng,split,source_indices=None,
              *,mask_rng=None,time_generator=None,noise_generator=None,he_features=None):
    a,b=task;paired=family in ('reconstruction','masked','cross_modal')
    ai,bi=_batch(a,b,paired,split,config.batch_size,rng,source_indices)
    device=next(model.parameters()).device
    source=torch.tensor(a.batch(ai,pres[a.modality]),device=device)
    target=torch.tensor(b.batch(bi,pres[b.modality]),device=device)
    sm=torch.tensor(np.broadcast_to(a.available,source.shape).copy(),device=device)
    tm=torch.tensor(np.broadcast_to(b.available,target.shape).copy(),device=device)
    variance_weight=getattr(config,'latent_variance_weight',0.)
    covariance_weight=getattr(config,'latent_covariance_weight',0.)
    regularize_source=(variance_weight>0 or covariance_weight>0) and len(source)>=2
    if regularize_source:
        # Preserve the CURRENT observed condition before masked-task augmentation.
        # References are safe: the masked branch creates new source/sm tensors.
        full_observed_source,full_availability=source,sm
    lm=None
    if family=='masked':
        lm=torch.zeros_like(tm)
        available=np.flatnonzero(a.available)
        effective=(available[model.encoder_feature_mask.detach().cpu().numpy()[available]]
                   if hasattr(model,'encoder_feature_mask') else available)
        if not len(effective): raise ValueError('no effective observed encoder features')
        count=max(1,min(len(available)-1,round(config.mask_fraction*len(available))))
        for row in range(len(source)):
            hidden=(rng if mask_rng is None else mask_rng).choice(available,count,replace=False)
            if np.isin(effective,hidden).all():
                # Keep an actual encoder feature, not just a non-HVG feature.
                # A single effective feature can still predict masked non-HVG targets.
                keep=effective[0]
                replacement=np.setdiff1d(available,hidden)[0]
                hidden[np.flatnonzero(hidden==keep)[0]]=replacement
            lm[row,torch.tensor(hidden,device=device)]=True
        sm=sm & ~lm
        source=torch.where(sm,source,0)
    loss=bridge_loss(model,source,target,modalities.index(a.modality),modalities.index(b.modality),
                       slices.index(b.slice),paired=paired,source_mask=sm,target_mask=tm,loss_mask=lm,
                       schedule=BridgeSchedule(config.peak_scale,config.eps,config.noise_family),
                       chunk_size=config.pair_chunk_size,time_generator=time_generator,noise_generator=noise_generator,
                       **_he_batch(he_features,a,b,ai,bi,device))
    if paired and config.endpoint_weight>0:
        endpoint=model.decode(model.encode(source,modalities.index(a.modality),sm),modalities.index(b.modality))
        selected=tm if lm is None else tm & lm
        auxiliary=torch.where(selected,(endpoint-target).square(),0).sum()/selected.sum()
        if config.hvg_reconstruction_weight>0:
            hvg_selected=selected & model.encoder_feature_mask[None,:]
            if hvg_selected.any():
                hvg_loss=torch.where(hvg_selected,(endpoint-target).square(),0).sum()/hvg_selected.sum()
                auxiliary=(1-config.hvg_reconstruction_weight)*auxiliary+config.hvg_reconstruction_weight*hvg_loss
        loss=loss+config.endpoint_weight*auxiliary
    if family=='cross_modal' and config.pair_contrastive_weight>0:
        zs=model.encode(source,modalities.index(a.modality),sm)
        zt=model.encode(target,modalities.index(b.modality),tm)
        loss=loss+config.pair_contrastive_weight*paired_latent_nce(zs,zt,config.contrastive_temperature)
    if regularize_source:
        clean_z=model.encode(full_observed_source,modalities.index(a.modality),full_availability)
        regularizer=variance_covariance_regularizer(clean_z,context_ids=a.key,
            variance_weight=variance_weight,covariance_weight=covariance_weight,source_is_masked=False)
        loss=loss+regularizer['loss']
    return loss

def _checkpoint(model,config,pres,contexts,modalities,slices,epoch,validation):
    return dict(format_version=1,sampler_version=sampler_version(config.noise_family),model_state=model.state_dict(),
                architecture=model.architecture,config=config.to_dict(),
                preprocessing={m:p.state() for m,p in pres.items()},modalities=modalities,slices=slices,
                genes=contexts[0].genes.tolist(),epoch=epoch,validation_loss=validation,
                trained_contexts=[c.key for c in contexts],
                approximation='candidate-minibatch attention; heuristic reverse ODE; epsilon-cutoff endpoint',
                output_semantics='continuous profiles indexed by source spots',
                splits={c.key:dict(train=c.spots[c.train_indices].tolist(),validation=c.spots[c.val_indices].tolist(),
                                  test=c.spots[c.test_indices].tolist()) for c in contexts})

def load_run(path,device='cpu'):
    state=torch.load(path,map_location='cpu',weights_only=True)
    if state.get('format_version')!=1:
        raise ValueError('incompatible SpaLIFT checkpoint/sampler version')
    cfg=RunConfig.from_dict(state['config'])
    if state.get('sampler_version')!=sampler_version(cfg.noise_family):
        raise ValueError('incompatible SpaLIFT checkpoint/sampler version')
    model=SpaLIFT(**state['architecture'])
    model.load_state_dict(state['model_state'],strict=True)
    model=model.to(device);model.eval()
    pres={m:Preprocessor.from_state(s) for m,s in state['preprocessing'].items()}
    if model.n_features!=len(state['genes']) or set(pres)!=set(state['modalities']):
        raise ValueError('checkpoint feature/context identity mismatch')
    return model,state,pres

def _generation_diagnostic(model,contexts,pres,config,modalities,slices):
    """Held-out generation is reported separately; it never selects the checkpoint."""
    a=contexts[0]
    b=next((c for c in contexts if c.slice==a.slice and c.modality!=a.modality),a)
    ai,bi=_batch(a,b,True,'val',min(8,config.batch_size),np.random.default_rng(config.seed+123))
    device=next(model.parameters()).device
    x=torch.tensor(a.batch(ai,pres[a.modality]),device=device)
    y=torch.tensor(b.batch(bi,pres[b.modality]),device=device)
    mask=torch.tensor(np.broadcast_to(a.available,x.shape).copy(),device=device)
    target_mask=torch.tensor(b.available,device=device)
    am,bm,bs=modalities.index(a.modality),modalities.index(b.modality),slices.index(b.slice)
    with torch.no_grad():
        endpoint=model.decode(model.encode(x,am,mask),bm)
        output=generate(model,x,am,bm,bs,source_mask=mask,schedule=BridgeSchedule(config.peak_scale,config.eps,config.noise_family),steps=config.reverse_steps)
        refined=generate(model,x,am,bm,bs,source_mask=mask,schedule=BridgeSchedule(config.peak_scale,config.eps,config.noise_family),steps=2*config.reverse_steps)
        smaller_eps=generate(model,x,am,bm,bs,source_mask=mask,schedule=BridgeSchedule(config.peak_scale,config.eps/2,config.noise_family),steps=2*config.reverse_steps)
    def mse(z): return float((z[:,target_mask]-y[:,target_mask]).square().mean().item())
    return dict(source=a.key,target=b.key,spots=len(ai),standardized_mse=mse(output),
                endpoint_mse=mse(endpoint),training_mean_mse=mse(torch.zeros_like(y)),
                double_steps_mse=mse(refined),half_eps_double_steps_mse=mse(smaller_eps),
                double_steps_rms_change=float((refined-output).square().mean().sqrt().item()),
                interpretation='diagnostic only; heuristic ODE accuracy is not implied by score loss')

def _state_hash(model):
    digest=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def balanced_manifest(tasks,config,rng):
    """Balance task/source groups, and cycle every source row before reshuffling."""
    groups=[]
    for family,choices in tasks.items():
        for key in sorted({a.key for a,b in choices}):
            groups.append((family,[(a,b) for a,b in choices if a.key==key]))
    decks={};positions={};rows=[];execution=[]
    while len(execution)<config.max_updates:
        for group_index in rng.permutation(len(groups)):
            family,choices=groups[group_index]
            a,b=choices[rng.integers(len(choices))]
            if a.key not in decks or positions[a.key]>=len(decks[a.key]):
                decks[a.key]=rng.permutation(a.train_indices);positions[a.key]=0
            start=positions[a.key];stop=min(start+config.batch_size,len(decks[a.key]))
            indices=decks[a.key][start:stop].copy();positions[a.key]=stop
            execution.append((family,(a,b),indices))
            rows.append(dict(update=len(rows)+1,task_family=family,source=a.key,target=b.key,
                             source_indices=indices.tolist()))
            if len(execution)==config.max_updates:break
    return rows,execution


def _train_fixed_budget(model,optimizer,contexts,pres,tasks,modalities,slices,config,out,he_features=None):
    """A separately versioned exact-update experiment path; legacy runs are unchanged."""
    initialization_hash=_state_hash(model)
    stream_seeds=dict(initialization=config.seed,task_batch=config.seed+101,mask=config.seed+102,
                      time=config.seed+103,noise=config.seed+104)
    task_rng=np.random.default_rng(config.seed+101)
    mask_rng=np.random.default_rng(config.seed+102)
    time_gen=torch.Generator(device=config.device).manual_seed(config.seed+103)
    noise_gen=torch.Generator(device=config.device).manual_seed(config.seed+104)
    rows,execution=balanced_manifest(tasks,config,task_rng)
    manifest_path=out/'training_manifest.jsonl'
    with manifest_path.open('x',encoding='utf-8') as f:
        for row in rows:f.write(json.dumps(row,separators=(',',':'))+'\n')
    manifest_hash=hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    mean_weight=np.mean([config.task_weights[k] for k in tasks])
    history=[];start=time.monotonic();updates=0;clipped=0
    if config.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats(config.device)
    try:
        for block,start_index in enumerate(range(0,config.max_updates,config.checkpoint_interval),1):
            model.train();logs={k:[] for k in tasks}
            for family,task,indices in execution[start_index:start_index+config.checkpoint_interval]:
                loss=task_loss(model,pres,task,family,config,modalities,slices,task_rng,'train',indices,
                               mask_rng=mask_rng,time_generator=time_gen,noise_generator=noise_gen,he_features=he_features)
                optimizer.zero_grad(set_to_none=True)
                (loss*config.task_weights[family]/mean_weight).backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                clipped+=int(norm>5);optimizer.step();updates+=1
                logs[family].append(float(loss.detach()))
            model.eval();validation={}
            vrng=np.random.default_rng(config.seed+11001)
            vmrng=np.random.default_rng(config.seed+11002)
            vtgen=torch.Generator(device=config.device).manual_seed(config.seed+11003)
            vngen=torch.Generator(device=config.device).manual_seed(config.seed+11004)
            with torch.no_grad():
                for family,choices in tasks.items():
                    values=[]
                    for k in range(config.validation_batches):
                        values.append(float(task_loss(model,pres,choices[k%len(choices)],family,config,
                            modalities,slices,vrng,'val',mask_rng=vmrng,
                            time_generator=vtgen,noise_generator=vngen,he_features=he_features)))
                    validation[family]=float(np.mean(values))
            value=sum(config.task_weights[k]*v for k,v in validation.items())/sum(config.task_weights[k] for k in tasks)
            record=dict(epoch=block,total_updates=updates,updates=updates-start_index,
                        train={k:float(np.mean(v)) for k,v in logs.items() if v},
                        validation=validation,validation_loss=value,
                        elapsed_seconds=time.monotonic()-start,gradient_clip_fraction=clipped/updates)
            history.append(record)
            state=_checkpoint(model,config,pres,contexts,modalities,slices,block,value)
            state.update(total_updates=updates,checkpoint_selection='final_update',
                         initialization_sha256=initialization_hash,training_manifest_sha256=manifest_hash)
            name='final_checkpoint.pt' if updates==config.max_updates else f'checkpoint_step_{updates}.pt'
            torch.save(state,out/name)
            _json(out/'history.json',history)
            print(f'updates {updates}/{config.max_updates} validation_objective={value:.6f} elapsed={record["elapsed_seconds"]:.1f}s',flush=True)
        metrics=(_generation_diagnostic(model,contexts,pres,config,modalities,slices)
                 if config.generation_diagnostics else {'status':'skipped','reason':'external paired evaluator'})
        _json(out/'generation_metrics.json',metrics)
        result=dict(status='complete',total_updates=updates,checkpoint_selection='final_update',
                    noise_family=config.noise_family,initialization_sha256=initialization_hash,
                    rng_stream_seeds=stream_seeds,
                    rng_final_sha256=dict(
                        task_batch=hashlib.sha256(json.dumps(task_rng.bit_generator.state,sort_keys=True).encode()).hexdigest(),
                        mask=hashlib.sha256(json.dumps(mask_rng.bit_generator.state,sort_keys=True).encode()).hexdigest(),
                        time=hashlib.sha256(time_gen.get_state().cpu().numpy().tobytes()).hexdigest(),
                        noise=hashlib.sha256(noise_gen.get_state().cpu().numpy().tobytes()).hexdigest()),
                    training_manifest_sha256=manifest_hash,active_tasks=list(tasks),history=history,
                    elapsed_seconds=time.monotonic()-start,gradient_clip_fraction=clipped/updates,
                    peak_cuda_memory_bytes=(torch.cuda.max_memory_allocated(config.device) if config.device.startswith('cuda') else 0),
                    sampler_version=sampler_version(config.noise_family),generation_metrics=metrics,
                    checkpoint_sha256=hashlib.sha256((out/'final_checkpoint.pt').read_bytes()).hexdigest())
        _json(out/'summary.json',result)
        return result
    except Exception as error:
        _json(out/'failure.json',dict(type=type(error).__name__,message=str(error),total_updates=updates))
        raise


def train(config):
    if isinstance(config,(str,Path)): config=RunConfig.load(config)
    config.validate()
    BridgeSchedule(config.peak_scale,config.eps,config.noise_family).validate_dtype(torch.float32)
    out=Path(config.output_dir)
    if out.exists(): raise FileExistsError(f'refusing to overwrite run: {out}')
    if config.device.startswith('cuda') and not torch.cuda.is_available(): raise ValueError('CUDA requested but unavailable')
    torch.manual_seed(config.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(config.seed)
    contexts,audit=load_contexts(config)
    pres=fit_preprocessors(contexts,config.target_sum)
    tasks=build_tasks(contexts,config.task_weights)
    if not tasks: raise ValueError('no requested task has observed source/target data')
    he_features,he_dim=(None,0) if config.he_manifest is None else _load_histology(config.he_manifest,tasks,audit)
    modalities=sorted(pres);slices=sorted({c.slice for c in contexts})
    feature_indices=None
    if config.encoder_hvg_count is not None:
        indices=[]
        for pre in pres.values():
            variance=np.where(pre.available,pre.variance,-np.inf)
            order=np.argsort(-variance,kind='stable')[:min(config.encoder_hvg_count,int(pre.available.sum()))]
            indices.extend(order.tolist())
        feature_indices=sorted(set(indices))
    model=SpaLIFT(len(contexts[0].genes),len(modalities),len(slices),
                  config.latent_dim,config.hidden_dims,config.heads,
                  local_score_skip=config.local_score_skip,score_peak_scale=config.peak_scale,
                  encoder_feature_indices=feature_indices,he_dim=he_dim).to(config.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config.learning_rate,weight_decay=config.weight_decay)
    rng=np.random.default_rng(config.seed);families=list(tasks)
    out.mkdir(parents=True,exist_ok=False)
    _json(out/'config.json',config.to_dict());_json(out/'data_access_audit.json',audit)
    source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}
    _json(out/'source_hashes.json',source_hashes)
    if config.max_updates is not None:
        return _train_fixed_budget(model,optimizer,contexts,pres,tasks,modalities,slices,config,out,he_features)
    # Preserve the original epoch/full-pass task and NumPy mask scheduling.
    # Optional explicit Torch streams isolate time draws from the chosen noise CDF.
    initialization_hash=_state_hash(model) if config.independent_rng else None
    time_generator=(torch.Generator(device=config.device).manual_seed(config.seed+103)
                    if config.independent_rng else None)
    noise_generator=(torch.Generator(device=config.device).manual_seed(config.seed+104)
                     if config.independent_rng else None)
    trace=[];total_updates=0
    history=[];best=float('inf');start=time.monotonic()
    mean_weight=np.mean([config.task_weights[k] for k in families])
    try:
        for epoch in range(config.epochs):
            model.train();logs={name:[] for name in families}
            batches=full_pass_batches(contexts,config.batch_size,rng) if config.full_pass else [None]*config.steps_per_epoch
            for step,batch in enumerate(batches):
                eligible=families if batch is None else [f for f in families if any(a is batch[0] for a,b in tasks[f])]
                if not eligible: raise ValueError('no enabled task can cover a source context')
                family=eligible[(epoch*len(batches)+step)%len(eligible)]
                choices=tasks[family] if batch is None else [(a,b) for a,b in tasks[family] if a is batch[0]]
                task=choices[rng.integers(len(choices))]
                if config.independent_rng:
                    trace.append(dict(epoch=epoch+1,step=step+1,task_family=family,
                        source=task[0].key,target=task[1].key,
                        source_indices=None if batch is None else batch[1].tolist(),
                        numpy_rng_before=hashlib.sha256(json.dumps(rng.bit_generator.state,sort_keys=True).encode()).hexdigest()))
                loss=task_loss(model,pres,task,family,config,modalities,slices,rng,'train',None if batch is None else batch[1],
                               time_generator=time_generator,noise_generator=noise_generator,he_features=he_features)
                optimizer.zero_grad(set_to_none=True)
                (loss*config.task_weights[family]/mean_weight).backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                optimizer.step();logs[family].append(float(loss.detach()))
                total_updates+=1
            model.eval();validation={}
            # Same validation RNG each epoch; fork preserves training's random stream.
            devices=[torch.device(config.device).index or 0] if config.device.startswith('cuda') else []
            with torch.random.fork_rng(devices=devices),torch.no_grad():
                torch.manual_seed(config.seed+10000)
                if devices: torch.cuda.manual_seed_all(config.seed+10000)
                vrng=np.random.default_rng(config.seed+10000)
                validation_time=(torch.Generator(device=config.device).manual_seed(config.seed+10003)
                                 if config.independent_rng else None)
                validation_noise=(torch.Generator(device=config.device).manual_seed(config.seed+10004)
                                  if config.independent_rng else None)
                for family in families:
                    values=[]
                    for k in range(config.validation_batches):
                        task=tasks[family][k%len(tasks[family])]
                        values.append(float(task_loss(model,pres,task,family,config,modalities,slices,vrng,'val',
                                                      time_generator=validation_time,noise_generator=validation_noise,he_features=he_features)))
                    validation[family]=float(np.mean(values))
            value=sum(config.task_weights[k]*v for k,v in validation.items())/sum(config.task_weights[k] for k in families)
            record=dict(epoch=epoch+1,train={k:float(np.mean(v)) for k,v in logs.items() if v},
                        validation=validation,validation_loss=value,elapsed_seconds=time.monotonic()-start,
                        updates=len(batches),full_source_coverage=config.full_pass)
            history.append(record)
            if config.independent_rng:
                with (out/'training_manifest.jsonl').open('w',encoding='utf-8') as handle:
                    for entry in trace:handle.write(json.dumps(entry,separators=(',',':'))+'\n')
            if value<best:
                best=value
                torch.save(_checkpoint(model,config,pres,contexts,modalities,slices,epoch+1,value),out/'checkpoint.pt')
            _json(out/'history.json',history)
            print(f'epoch {epoch+1}/{config.epochs} validation_objective={value:.6f} elapsed={time.monotonic()-start:.1f}s',flush=True)
        model,state,pres=load_run(out/'checkpoint.pt',config.device)
        metrics=(_generation_diagnostic(model,contexts,pres,config,modalities,slices)
                 if config.generation_diagnostics else {'status':'skipped','reason':'clustering objective'})
        _json(out/'generation_metrics.json',metrics)
        with torch.no_grad():
            entropy={}
            for family in ('cross_slice','multi_slice_multi_omics'):
                if family not in tasks: continue
                a,b=tasks[family][0]
                ai,bi=_batch(a,b,False,'val',config.batch_size,np.random.default_rng(config.seed))
                x=torch.tensor(a.batch(ai,pres[a.modality]),device=config.device)
                y=torch.tensor(b.batch(bi,pres[b.modality]),device=config.device)
                ma=torch.tensor(np.broadcast_to(a.available,x.shape).copy(),device=config.device)
                mb=torch.tensor(np.broadcast_to(b.available,y.shape).copy(),device=config.device)
                p=model.correspondence(model.encode(x,modalities.index(a.modality),ma),
                                       model.encode(y,modalities.index(b.modality),mb),
                                       **_he_batch(he_features,a,b,ai,bi,config.device))
                entropy[family]=float(-(p*p.clamp_min(1e-12).log()).sum(1).mean())
        result=dict(status='complete',best_epoch=state['epoch'],best_validation_loss=best,
                    active_tasks=families,inactive_tasks=[k for k,v in config.task_weights.items() if v>0 and k not in tasks],
                    attention_entropy=entropy,history=history,generation_metrics=metrics,
                    sampler_version=sampler_version(config.noise_family),torch_version=str(torch.__version__),
                    checkpoint_sha256=hashlib.sha256((out/'checkpoint.pt').read_bytes()).hexdigest())
        result.update(training_mode='epochs',total_updates=total_updates,noise_family=config.noise_family)
        if config.independent_rng:
            result.update(initialization_sha256=initialization_hash,
                training_manifest_sha256=hashlib.sha256((out/'training_manifest.jsonl').read_bytes()).hexdigest(),
                rng_stream_seeds=dict(initialization=config.seed,numpy_task_mask=config.seed,
                                      time=config.seed+103,noise=config.seed+104),
                rng_final_sha256=dict(
                    numpy=hashlib.sha256(json.dumps(rng.bit_generator.state,sort_keys=True).encode()).hexdigest(),
                    time=hashlib.sha256(time_generator.get_state().cpu().numpy().tobytes()).hexdigest(),
                    noise=hashlib.sha256(noise_generator.get_state().cpu().numpy().tobytes()).hexdigest()))
        _json(out/'summary.json',result)
        return result
    except Exception as error:
        _json(out/'failure.json',dict(type=type(error).__name__,message=str(error)))
        raise

def export(*args,**kwargs):
    from .exports import export as export_impl
    return export_impl(*args,**kwargs)
