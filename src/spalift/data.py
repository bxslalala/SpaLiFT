"""Selective observed-only H5AD loading and sparse training-only normalization."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import torch  # Required before AnnData on this Windows installation.
import h5py
from anndata.io import read_elem
import numpy as np
import scipy.sparse as sp

def _names(group):
    key=group.attrs.get('_index','_index')
    if isinstance(key,bytes): key=key.decode()
    return np.asarray(read_elem(group[key]),dtype=str)

def _matrix(node,nrows,nvars):
    if isinstance(node,h5py.Dataset):
        return sp.csr_matrix(node[:nrows,:nvars],dtype=np.float64)
    encoding=node.attrs.get('encoding-type','')
    if isinstance(encoding,bytes):encoding=encoding.decode()
    if encoding=='csr_matrix':
        ptr=node['indptr'][:nrows+1];end=int(ptr[-1])
        shape=(nrows,int(node.attrs['shape'][1]))
        return sp.csr_matrix((node['data'][:end],node['indices'][:end],ptr),shape=shape,dtype=np.float64)[:,:nvars]
    if encoding=='csc_matrix':
        return sp.csr_matrix(read_elem(node)[:nrows,:nvars],dtype=np.float64)
    raise ValueError('X must be dense, CSR, or CSC')

@dataclass
class Context:
    slice: str
    modality: str
    path: str
    matrix: sp.csr_matrix
    spots: np.ndarray
    genes: np.ndarray
    coordinates: np.ndarray
    available: np.ndarray
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray | None = None

    @property
    def key(self): return self.slice+'/'+self.modality

    def batch(self,indices,preprocessor):
        return preprocessor.transform(self.matrix[np.asarray(indices,dtype=np.int64)])

def load_contexts(config, *, inference=False):
    contexts=[];audit=[];genes=None
    for spec in config.contexts:
        if not spec.get('observed',True):
            continue  # No stat/open/metadata or hidden paired-layer reads.
        path=Path(spec['path'])
        with h5py.File(path,'r') as f:
            spots=_names(f['obs']);names=_names(f['var'])
            n=min(len(spots),config.max_rows or len(spots))
            p=min(len(names),config.max_features or len(names))
            spots=spots[:n];names=names[:p]
            minimum=1 if inference else 3
            if n<minimum or p<1: raise ValueError(f'each context requires >={minimum} spots and >=1 feature')
            if len(set(spots))!=n or len(set(names))!=p: raise ValueError('spot and gene identifiers must be unique')
            if genes is not None and not np.array_equal(genes,names):
                raise ValueError('ordered gene axes must match')
            genes=names
            if spec['modality']=='atac':
                if 'genescore_annotation_available' not in f['var']:
                    raise ValueError('ATAC gene scores require genescore_annotation_available')
                mask=np.asarray(read_elem(f['var']['genescore_annotation_available']))[:p]
                if mask.dtype!=np.bool_: raise ValueError('availability must be boolean')
            else: mask=np.ones(p,dtype=bool)
            if not mask.any(): raise ValueError('no available features')
            matrix=_matrix(f['X'],n,p)
            # Remove unavailable stored entries without multiplying NaN by zero.
            coo=matrix.tocoo();keep=mask[coo.col]
            matrix=sp.csr_matrix((coo.data[keep],(coo.row[keep],coo.col[keep])),shape=(n,p))
            matrix.sum_duplicates();matrix.eliminate_zeros()
            if not np.isfinite(matrix.data).all() or (matrix.data<0).any():
                raise ValueError('available molecular values must be finite nonnegative')
            if 'obsm' not in f or 'spatial' not in f['obsm']:
                raise ValueError('spatial coordinates are required')
            coords=np.asarray(read_elem(f['obsm']['spatial']))[:n]
            if coords.shape!=(n,2) or not np.isfinite(coords).all(): raise ValueError('invalid spatial coordinates')
        # Stable per-slice split; paired modalities with equal spot sets get identical membership.
        split_seed=config.seed if config.split_seed is None else config.split_seed
        ranking=sorted(range(n),key=lambda i:hashlib.sha256(f'{split_seed}|{spec["slice"]}|{spots[i]}'.encode()).digest())
        test_count=0 if inference or config.test_fraction==0 else max(1,round(n*config.test_fraction))
        val_count=0 if inference else max(1,min(n-1,round(n*config.validation_fraction)))
        if not inference and test_count+val_count>=n: raise ValueError('too few spots for requested three-way split')
        test=np.asarray(sorted(ranking[:test_count]),dtype=np.int64)
        val=np.asarray(sorted(ranking[test_count:test_count+val_count]),dtype=np.int64)
        train=np.asarray(sorted(ranking[test_count+val_count:]),dtype=np.int64)
        contexts.append(Context(spec['slice'],spec['modality'],str(path),matrix,spots,names,coords,mask,train,val,test))
        audit.append(dict(path=str(path),context=contexts[-1].key,component='X,spot_ids,gene_ids,availability,spatial',rows=n,features=p))
    by_slice={}
    for c in contexts:
        if c.slice in by_slice:
            other=by_slice[c.slice]
            if set(c.spots)!=set(other.spots): raise ValueError('paired slice spot identities must match')
            lookup={s:i for i,s in enumerate(c.spots)}
            order=[lookup[s] for s in other.spots]
            if not np.allclose(c.coordinates[order],other.coordinates,rtol=0,atol=1e-6):
                raise ValueError('paired spot coordinates disagree')
        by_slice[c.slice]=c
    return contexts,audit

@dataclass
class Preprocessor:
    mean: np.ndarray
    scale: np.ndarray
    available: np.ndarray
    target_sum: float = 1e4
    variance: np.ndarray | None = None

    def log_normalize(self,matrix):
        x=matrix.astype(np.float64,copy=True)
        coo=x.tocoo();keep=self.available[coo.col]
        x=sp.csr_matrix((coo.data[keep],(coo.row[keep],coo.col[keep])),shape=x.shape)
        libraries=np.asarray(x.sum(1)).ravel()
        factors=np.divide(self.target_sum,libraries,out=np.zeros_like(libraries),where=libraries>0)
        x=sp.diags(factors)@x
        x=x.tocsr();x.data=np.log1p(x.data)
        return x

    @classmethod
    def fit(cls,matrices,available,target_sum=1e4):
        available=np.asarray(available,dtype=bool)
        obj=cls(np.zeros(len(available)),np.ones(len(available)),available.copy(),target_sum)
        count=0;sums=np.zeros(len(available));squares=sums.copy()
        for x in matrices:
            y=obj.log_normalize(x);count+=y.shape[0]
            sums+=np.asarray(y.sum(0)).ravel()
            squares+=np.asarray(y.power(2).sum(0)).ravel()
        if not count: raise ValueError('empty training data')
        obj.mean=sums/count
        obj.variance=np.maximum(squares/count-obj.mean**2,0)
        obj.scale=np.sqrt(obj.variance)
        obj.scale[obj.scale<1e-6]=1.
        return obj

    def transform(self,matrix):
        if matrix.shape[1]!=len(self.mean): raise ValueError('preprocessor feature mismatch')
        x=(self.log_normalize(matrix).toarray()-self.mean)/self.scale
        x[:,~self.available]=0
        if not np.isfinite(x).all(): raise ValueError('normalization produced nonfinite values')
        return x.astype(np.float32)

    def inverse(self,x):
        # Continuous log-normalized profile; no clipping and no invented library depth.
        y=np.asarray(x)*self.scale+self.mean
        return np.where(self.available,y,0).astype(np.float32)

    def state(self):
        return dict(mean=torch.tensor(self.mean),scale=torch.tensor(self.scale),
                    available=torch.tensor(self.available),target_sum=self.target_sum,
                    variance=torch.tensor(self.variance if self.variance is not None else self.scale**2))

    @classmethod
    def from_state(cls,state):
        obj=cls(state['mean'].cpu().numpy().copy(),state['scale'].cpu().numpy().copy(),
                state['available'].cpu().numpy().copy(),float(state['target_sum']))
        obj.variance=(state['variance'].cpu().numpy().copy() if 'variance' in state else obj.scale**2)
        if obj.mean.ndim!=1 or obj.scale.shape!=obj.mean.shape or obj.available.shape!=obj.mean.shape or obj.available.dtype!=np.bool_ or not obj.available.any() or not np.isfinite(obj.mean).all() or not np.isfinite(obj.scale).all() or (obj.scale<=0).any():
            raise ValueError('invalid preprocessing state')
        return obj

def fit_preprocessors(contexts,target_sum=1e4):
    result={}
    for modality in sorted({c.modality for c in contexts}):
        selected=[c for c in contexts if c.modality==modality]
        mask=selected[0].available
        if any(not np.array_equal(c.available,mask) for c in selected):
            raise ValueError('availability masks must match within modality')
        result[modality]=Preprocessor.fit([c.matrix[c.train_indices] for c in selected],mask,target_sum)
    return result
