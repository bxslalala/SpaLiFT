"""Paired arrays and training-only preprocessing, independent of annotations."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import torch
import anndata as ad
import numpy as np
import scipy.sparse as sp
from sklearn.cluster import KMeans
from ._preprocess import ModalityPreprocessor


@dataclass(frozen=True)
class PairData:
    rna: sp.csr_matrix
    atac: sp.csr_matrix
    atac_feature_mask: np.ndarray
    obs_names: np.ndarray
    var_names: np.ndarray
    spatial: np.ndarray


@dataclass(frozen=True)
class PreparedData:
    features: dict[str,np.ndarray]
    targets: dict[str,np.ndarray]
    libraries: dict[str,np.ndarray]
    preprocessors: dict[str,ModalityPreprocessor]


def file_hash(path):
    digest=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): digest.update(block)
    return digest.hexdigest()


def _csr(x):
    result=sp.csr_matrix(x,dtype=np.float64,copy=True)
    result.sum_duplicates();result.eliminate_zeros()
    if min(result.shape)<1 or not np.isfinite(result.data).all() or np.any(result.data<0):
        raise ValueError('input matrices must be nonempty finite nonnegative')
    if np.any(result.data>np.finfo(np.float32).max):raise ValueError('input values exceed float32 range')
    return result.astype(np.float32)


def load_pair(rna_path,atac_path):
    r=ad.read_h5ad(Path(rna_path));a=ad.read_h5ad(Path(atac_path))
    if not (r.obs_names.is_unique and a.obs_names.is_unique and r.var_names.is_unique and a.var_names.is_unique):
        raise ValueError('spot and gene names must be unique')
    if r.shape!=a.shape or not r.obs_names.equals(a.obs_names) or not r.var_names.equals(a.var_names):
        raise ValueError('paired matrices must have identical ordered spots and genes')
    spatial=np.asarray(r.obsm['spatial'],dtype=np.float64)
    if spatial.shape!=(r.n_obs,2) or not np.isfinite(spatial).all() or not np.array_equal(spatial,a.obsm['spatial']):
        raise ValueError('paired spatial coordinates must be finite and identical')
    mask=a.var['genescore_annotation_available'].to_numpy(copy=True)
    if mask.dtype!=np.bool_ or mask.shape!=(a.n_vars,) or not mask.any():
        raise ValueError('ATAC feature mask must be nonempty bool')
    rx=_csr(r.X);ax=_csr(a.X)
    if 'spatial_rna' not in a.layers or (_csr(a.layers['spatial_rna'])!=rx).nnz:
        raise ValueError('gene-score paired RNA layer must equal RNA X')
    return PairData(rx,ax,mask,np.asarray(r.obs_names,dtype=str),np.asarray(r.var_names,dtype=str),spatial.copy())


def make_spatial_split(coords):
    values=np.asarray(coords,dtype=np.float64)
    if values.ndim!=2 or values.shape[1]!=2 or len(values)<5 or not np.isfinite(values).all():
        raise ValueError('spatial split requires at least 5 finite 2D coordinates')
    scale=values.std(axis=0);standard=(values-values.mean(axis=0))/np.where(scale>0,scale,1)
    count=min(20,len(values))
    if len(np.unique(standard,axis=0))<count: raise ValueError('spatial split requires enough distinct coordinates')
    blocks=KMeans(n_clusters=count,random_state=42,n_init=10).fit_predict(standard)
    validation=np.flatnonzero(np.isin(blocks,[b for b in [0,5,10,15] if b<count]))
    train=np.flatnonzero(~np.isin(np.arange(len(values)),validation))
    if not len(train) or not len(validation): raise ValueError('empty spatial train/validation partition')
    return train,validation


def prepare_pair(pair,fit_indices,config):
    indices=np.asarray(fit_indices)
    if indices.ndim!=1 or indices.dtype.kind not in 'iu' or not len(indices) or len(np.unique(indices))!=len(indices):
        raise ValueError('fit indices must be nonempty distinct integers')
    if indices.min()<0 or indices.max()>=pair.rna.shape[0]: raise ValueError('fit indices out of range')
    pres={}; features={};targets={};libraries={}
    for name,matrix in [('rna',pair.rna),('atac',pair.atac)]:
        mask=None if name=='rna' else pair.atac_feature_mask
        pre=ModalityPreprocessor(config.target_sum,min(config.hvg_count,matrix.shape[1])).fit([matrix[indices]],feature_mask=mask)
        features[name],targets[name],libraries[name]=pre.transform_rows(matrix)
        pres[name]=pre
    return PreparedData(features,targets,libraries,pres)


def tensor_batch(prepared,indices,device):
    indices=np.asarray(indices,dtype=np.int64)
    features=torch.stack([torch.as_tensor(prepared.features[m][indices],device=device) for m in ('rna','atac')],dim=1)
    targets={m:torch.as_tensor(prepared.targets[m][indices],device=device) for m in ('rna','atac')}
    quality=torch.stack([torch.log1p(torch.as_tensor(prepared.libraries[m][indices],device=device)) for m in ('rna','atac')],dim=1).unsqueeze(-1)
    return features,targets,quality


def feature_masks(pair,prepared,device):
    return {m:(torch.as_tensor(np.ones(pair.rna.shape[1],dtype=bool) if m=='rna' else pair.atac_feature_mask,device=device),
               torch.as_tensor(prepared.preprocessors[m].hvg_feature_mask(),device=device)) for m in ('rna','atac')}
