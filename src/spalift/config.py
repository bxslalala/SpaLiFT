"""Strict, serializable run configuration. Unknown fields fail instead of being ignored."""
from dataclasses import dataclass,field,asdict,fields
from pathlib import Path
import math
import yaml
from .bridge import BridgeSchedule

TASKS=('reconstruction','masked','cross_modal','cross_slice','multi_slice_multi_omics')

@dataclass
class RunConfig:
    contexts: list
    output_dir: str
    seed: int = 42
    device: str = 'cpu'
    latent_dim: int = 64
    hidden_dims: tuple = (512,256)
    heads: int = 4
    batch_size: int = 16
    pair_chunk_size: int = 32
    epochs: int = 30
    steps_per_epoch: int = 30
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    validation_fraction: float = .2
    test_fraction: float = 0.
    split_seed: int | None = None
    full_pass: bool = False
    endpoint_weight: float = 0.
    pair_contrastive_weight: float = 0.
    latent_variance_weight: float = 0.
    latent_covariance_weight: float = 0.
    contrastive_temperature: float = .2
    generation_diagnostics: bool = True
    local_score_skip: bool = False
    encoder_hvg_count: int | None = None
    hvg_reconstruction_weight: float = 0.
    validation_batches: int = 1
    mask_fraction: float = .2
    peak_scale: float = .5
    noise_family: str = 'laplace'
    max_updates: int | None = None
    checkpoint_interval: int = 500
    independent_rng: bool = False
    balanced_tasks: bool = False
    eps: float = .001
    reverse_steps: int = 128
    max_rows: int | None = None
    max_features: int | None = None
    target_sum: float = 1e4
    task_weights: dict = field(default_factory=lambda:{k:1. for k in TASKS})

    he_manifest: str | None = None

    @classmethod
    def from_dict(cls,values):
        if not isinstance(values,dict): raise ValueError('configuration must be a mapping')
        unknown=set(values)-{f.name for f in fields(cls)}
        if unknown: raise ValueError(f'unknown configuration fields: {sorted(unknown)}')
        try: obj=cls(**values)
        except TypeError as e: raise ValueError(str(e)) from e
        obj.validate()
        return obj

    @classmethod
    def load(cls,path):
        path=Path(path).resolve()
        obj=cls.from_dict(yaml.safe_load(path.read_text(encoding='utf-8')))
        # Resolve paths against the configuration, never the caller's current directory.
        for context in obj.contexts:
            context['path']=str((path.parent/context['path']).resolve())
        if obj.he_manifest is not None:
            obj.he_manifest=str((path.parent/obj.he_manifest).resolve())
        obj.output_dir=str((path.parent/obj.output_dir).resolve())
        return obj

    def validate(self):
        for name in ('seed','latent_dim','heads','batch_size','pair_chunk_size','epochs','steps_per_epoch','reverse_steps','validation_batches','checkpoint_interval'):
            x=getattr(self,name)
            if isinstance(x,bool) or not isinstance(x,int) or x<(0 if name=='seed' else 1):
                raise ValueError(f'{name} must be a valid integer')
        if self.reverse_steps<2: raise ValueError('reverse_steps must be >=2')
        if not isinstance(self.hidden_dims,(tuple,list)) or not self.hidden_dims or any(type(x)!=int or x<2 for x in self.hidden_dims):
            raise ValueError('hidden_dims must contain integers >=2')
        self.hidden_dims=tuple(self.hidden_dims)
        if self.latent_dim%self.heads: raise ValueError('latent_dim must be divisible by heads')
        for name in ('max_rows','max_features'):
            x=getattr(self,name)
            if x is not None and (type(x)!=int or x<(3 if name=='max_rows' else 1)):
                raise ValueError(f'{name} is invalid')
        for name in ('learning_rate','target_sum','weight_decay','validation_fraction','test_fraction','endpoint_weight','pair_contrastive_weight','latent_variance_weight','latent_covariance_weight','contrastive_temperature','mask_fraction'):
            x=getattr(self,name)
            if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or x<0:
                raise ValueError(f'{name} must be finite nonnegative')
        if self.learning_rate==0 or self.target_sum==0: raise ValueError('learning rate and target sum must be positive')
        if not 0<self.validation_fraction<1 or not 0<self.mask_fraction<1:
            raise ValueError('validation_fraction and mask_fraction must lie in (0,1)')
        if self.test_fraction+self.validation_fraction>=1: raise ValueError('validation + test fractions must be below one')
        if type(self.full_pass)!=bool: raise ValueError('full_pass must be bool')
        if type(self.generation_diagnostics)!=bool: raise ValueError('generation_diagnostics must be bool')
        if type(self.local_score_skip)!=bool: raise ValueError('local_score_skip must be bool')
        if type(self.independent_rng)!=bool or type(self.balanced_tasks)!=bool:
            raise ValueError('independent_rng and balanced_tasks must be bool')
        if self.max_updates is not None and (type(self.max_updates)!=int or self.max_updates<1):
            raise ValueError('max_updates must be positive')
        if self.noise_family not in ('laplace','gaussian'):
            raise ValueError('noise_family must be laplace or gaussian')
        if self.noise_family=='gaussian' and self.local_score_skip:
            raise ValueError('Gaussian score targets require unbounded output; local_score_skip must be false')
        if self.max_updates is not None and not (self.independent_rng and self.balanced_tasks):
            raise ValueError('fixed-budget comparisons require independent_rng and balanced_tasks')
        if self.encoder_hvg_count is not None and (type(self.encoder_hvg_count)!=int or self.encoder_hvg_count<1): raise ValueError('encoder_hvg_count must be positive')
        if not 0<=self.hvg_reconstruction_weight<=1: raise ValueError('hvg_reconstruction_weight must lie in [0,1]')
        if self.hvg_reconstruction_weight and self.encoder_hvg_count is None: raise ValueError('HVG reconstruction requires selected encoder features')
        if self.contrastive_temperature<=0: raise ValueError('contrastive_temperature must be positive')
        if self.split_seed is not None and (type(self.split_seed)!=int or self.split_seed<0): raise ValueError('split_seed must be nonnegative')
        BridgeSchedule(self.peak_scale,self.eps,self.noise_family)
        if not isinstance(self.task_weights,dict) or set(self.task_weights)-set(TASKS):
            raise ValueError('unknown task weights')
        if not self.task_weights or any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in self.task_weights.values()) or not any(self.task_weights.values()):
            raise ValueError('task weights must be finite nonnegative with a positive entry')
        if self.he_manifest is not None and (not isinstance(self.he_manifest,str) or not self.he_manifest.strip()):
            raise ValueError('he_manifest must be a nonempty path')
        if not isinstance(self.output_dir,str) or not self.output_dir: raise ValueError('output_dir required')
        if not isinstance(self.device,str) or not (self.device=='cpu' or self.device=='cuda' or (self.device.startswith('cuda:') and self.device[5:].isdigit())):
            raise ValueError('device must be cpu or cuda[:index]')
        if not isinstance(self.contexts,list) or not self.contexts: raise ValueError('contexts required')
        seen=set()
        for c in self.contexts:
            if not isinstance(c,dict) or set(c)-{'slice','modality','path','observed'} or not {'slice','modality','path'}<=set(c):
                raise ValueError('context requires slice, modality, path, optional observed')
            if not all(isinstance(c[k],str) and c[k] for k in ('slice','modality','path')):
                raise ValueError('context identities/paths must be nonempty strings')
            if c['modality'] not in ('rna','atac'): raise ValueError('first baseline supports rna and atac gene scores')
            if type(c.get('observed',True))!=bool: raise ValueError('observed must be bool')
            key=(c['slice'],c['modality'])
            if key in seen: raise ValueError('duplicate context')
            seen.add(key)
        if not any(c.get('observed',True) for c in self.contexts): raise ValueError('no observed contexts')

    def to_dict(self):
        result=asdict(self);result['hidden_dims']=list(self.hidden_dims)
        if self.he_manifest is None: result.pop('he_manifest')
        return result
