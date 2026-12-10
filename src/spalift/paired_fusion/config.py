"""Configuration for paired single-slice fusion."""
from dataclasses import dataclass, fields, asdict
from pathlib import Path
import math
import yaml


@dataclass(frozen=True)
class V2Config:
    rna_path: Path
    atac_path: Path
    output_dir: Path
    model_version: str = 's1_fusion_v2'
    loss_version: str = 's1_objective_v2'
    seed: int = 42
    batch_size: int = 128
    latent_dim: int = 64
    hidden_dims: tuple[int,...] = (512,256)
    molecular_epochs: int = 100
    spatial_epochs: int = 150
    kl_warmup_epochs: int = 30
    molecular_learning_rate: float = 3e-4
    finetune_encoder_learning_rate: float = 1e-4
    spatial_learning_rate: float = 3e-4
    weight_decay: float = 1e-5
    gradient_clip: float = 5.0
    validation_interval: int = 5
    validation_patience: int = 4
    modality_dropout_start_epoch: int = 10
    modality_dropout_probability: float = 0.1
    kl_mean_beta_max: float = 1.0
    kl_reduction: str = 'mean'
    self_reconstruction_weight: float = 1.0
    joint_reconstruction_weight: float = 0.5
    pair_contrastive_weight: float = 0.1
    fusion_contrastive_weight: float = 0.1
    hvg_reconstruction_weight: float = 0.5
    contrastive_temperature: float = 0.5
    spatial_alpha_max: float = 0.30
    spatial_alpha_init: float = 0.05
    spatial_dropout: float = 0.1
    spatial_enabled: bool = True
    freeze_encoders_during_spatial: bool = False
    explicit_coordinates: bool = False
    spatial_neighbors: int = 8
    spatial_distance_factor: float = 3.0
    hvg_count: int = 3000
    target_sum: float = 10000.0
    threads: int = 4
    n_clusters: int = 8
    clustering_seed: int = 42
    leiden_resolution: float = 0.5
    embedding_neighbors: int = 15

    def __post_init__(self):
        for name in ('rna_path','atac_path','output_dir'):
            value=getattr(self,name)
            if not isinstance(value,(str,Path)): raise TypeError(f'{name} must be a path')
            object.__setattr__(self,name,Path(value))
        if self.model_version!='s1_fusion_v2' or self.loss_version!='s1_objective_v2':
            raise ValueError('unsupported model/loss version')
        positive_ints=('batch_size','latent_dim','molecular_epochs','validation_interval',
                       'validation_patience','spatial_neighbors','hvg_count','threads',
                       'n_clusters','embedding_neighbors')
        nonnegative_ints=('seed','clustering_seed','spatial_epochs','kl_warmup_epochs','modality_dropout_start_epoch')
        for name in positive_ints+nonnegative_ints:
            value=getattr(self,name); low=1 if name in positive_ints else 0
            if type(value) is not int or value<low: raise ValueError(f'{name} must be an integer >= {low}')
        if not isinstance(self.hidden_dims,(list,tuple)) or not self.hidden_dims:
            raise ValueError('hidden_dims must be a nonempty sequence')
        if any(type(v) is not int or v<2 for v in self.hidden_dims): raise ValueError('hidden_dims must contain integers >=2')
        object.__setattr__(self,'hidden_dims',tuple(self.hidden_dims))
        positives=('molecular_learning_rate','finetune_encoder_learning_rate','spatial_learning_rate',
                   'gradient_clip','contrastive_temperature','spatial_distance_factor','target_sum','leiden_resolution')
        nonnegatives=('weight_decay','kl_mean_beta_max','self_reconstruction_weight','joint_reconstruction_weight',
                      'pair_contrastive_weight','fusion_contrastive_weight','hvg_reconstruction_weight',
                      'spatial_alpha_max','spatial_alpha_init','spatial_dropout','modality_dropout_probability')
        for name in positives+nonnegatives:
            value=getattr(self,name)
            if type(value) not in (float,int) or not math.isfinite(value) or value<0 or (name in positives and value==0):
                raise ValueError(f'{name} must be finite and '+('positive' if name in positives else 'nonnegative'))
        if not 0 <= self.spatial_alpha_init <= self.spatial_alpha_max <= 0.3: raise ValueError('invalid spatial alpha bounds')
        if not 0<=self.hvg_reconstruction_weight<=1: raise ValueError('invalid HVG reconstruction weight')
        if not 0<=self.spatial_dropout<1: raise ValueError('invalid spatial dropout')
        if not 0<=self.modality_dropout_probability<=0.5: raise ValueError('invalid modality dropout probability')
        for name in ('spatial_enabled','freeze_encoders_during_spatial','explicit_coordinates'):
            if type(getattr(self,name)) is not bool: raise ValueError(f'{name} must be bool')
        if self.explicit_coordinates: raise ValueError('explicit coordinates are not implemented in the approved initial v2')
        if self.kl_reduction not in ('mean','sum'): raise ValueError('kl_reduction must be mean or sum')

    def to_dict(self):
        result=asdict(self)
        for name in ('rna_path','atac_path','output_dir'): result[name]=str(result[name])
        result['hidden_dims']=list(self.hidden_dims)
        return result


def load_config(path):
    path = Path(path).resolve()
    value=yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(value,dict): raise ValueError('configuration must be a mapping')
    unknown=set(value)-{f.name for f in fields(V2Config)}
    if unknown: raise ValueError(f'unknown configuration keys: {sorted(unknown)}')
    for name in ('rna_path', 'atac_path', 'output_dir'):
        if not isinstance(value.get(name), (str, Path)) or not str(value[name]).strip():
            raise ValueError(f'{name} must be a nonempty path')
        value[name] = path.parent / value[name]
    return V2Config(**value)
