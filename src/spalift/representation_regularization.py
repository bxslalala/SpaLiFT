"""Canonical clean-source within-context variance/covariance regularization."""
import math
from numbers import Integral,Real

import torch


def _control(name,value,*,positive=False):
    if (isinstance(value,bool) or not isinstance(value,Real) or not math.isfinite(value)
            or value<0 or (positive and value==0)):
        raise ValueError(f'{name} must be finite {"positive" if positive else "nonnegative"}')


def _groups(context_ids,rows):
    if context_ids is None:
        keys=['single_context']*rows
    elif isinstance(context_ids,(str,Integral)) and not isinstance(context_ids,bool):
        keys=[context_ids]*rows
    elif isinstance(context_ids,torch.Tensor):
        if (context_ids.ndim!=1 or len(context_ids)!=rows or context_ids.dtype not in
                (torch.uint8,torch.int8,torch.int16,torch.int32,torch.int64)):
            raise ValueError('context_ids must contain one categorical integer ID per row')
        keys=context_ids.detach().cpu().tolist()
    else:
        try:keys=list(context_ids)
        except TypeError as error:raise ValueError('invalid context_ids') from error
        if len(keys)!=rows:raise ValueError('context_ids must match embedding rows')
    groups={}
    for row,key in enumerate(keys):
        if key is None or isinstance(key,bool) or isinstance(key,Real) and not isinstance(key,Integral):
            raise ValueError('context_ids must be categorical slice/modality metadata')
        try:groups.setdefault(key,[]).append(row)
        except TypeError as error:raise ValueError('context IDs must be hashable') from error
    if any(len(indices)<2 for indices in groups.values()):
        raise ValueError('each context needs at least two clean observed embeddings')
    return list(groups.values())


def variance_covariance_regularizer(clean_source_z,context_ids=None,*,
        variance_weight=.1,covariance_weight=.001,target_std=1.,eps=1e-4,source_is_masked=False):
    """Return weighted penalties and detached diagnostics for clean source z.

    Contract: z is an encoder output from the CURRENT observed condition before
    the masked-task augmentation. Keep experimental observation zeros; never
    substitute simulation-truth counts, bridge states or an augmented mask view.
    ``source_is_masked`` is an explicit caller declaration, not a way to infer
    provenance from a tensor. No biological/cluster labels are accepted.

    The usual training batch contains one (slice, modality) context. When a
    mixed batch is supplied, context_ids must identify that metadata so slice
    mean offsets cannot fake variance. Contexts receive equal penalty weight.

    For each context, std=sqrt(sample_variance+eps), variance=mean(relu(1-std))
    at the default target, covariance=sum(offdiag(sample_covariance)^2)/D.
    Low-precision statistics are promoted to float32; gradients still reach z.
    An exactly constant z has a positive penalty but zero variance derivative;
    this helper does not claim to escape an exactly stationary collapsed point.
    """
    if type(source_is_masked)!=bool or source_is_masked:
        raise ValueError('regularizer requires full unmasked observed source encoding')
    if (not isinstance(clean_source_z,torch.Tensor) or clean_source_z.ndim!=2
            or clean_source_z.shape[0]<2 or clean_source_z.shape[1]<1
            or not torch.is_floating_point(clean_source_z) or not torch.isfinite(clean_source_z).all()):
        raise ValueError('clean source embeddings must be a finite floating matrix with >=2 rows and >=1 dimension')
    _control('variance_weight',variance_weight);_control('covariance_weight',covariance_weight)
    _control('target_std',target_std,positive=True);_control('eps',eps,positive=True)
    groups=_groups(context_ids,len(clean_source_z))
    z=clean_source_z.float() if clean_source_z.dtype in (torch.float16,torch.bfloat16) else clean_source_z
    variance=[];covariance=[];standards=[]
    for indices in groups:
        selected=z.index_select(0,torch.tensor(indices,device=z.device,dtype=torch.long))
        centered=selected-selected.mean(0)
        sample_covariance=centered.T@centered/(len(indices)-1)
        std=torch.sqrt(sample_covariance.diagonal()+eps)
        variance.append(torch.relu(target_std-std).mean())
        offdiag=sample_covariance-torch.diag_embed(sample_covariance.diagonal())
        covariance.append(offdiag.square().sum()/z.shape[1])
        standards.append(std)
    var=torch.stack(variance).mean();cov=torch.stack(covariance).mean()
    return dict(loss=variance_weight*var+covariance_weight*cov,variance=var,covariance=cov,
                std_mean=torch.stack([s.mean() for s in standards]).mean().detach(),
                std_min=torch.stack([s.min() for s in standards]).min().detach(),
                context_count=len(groups),context_sizes=[len(indices) for indices in groups],
                variance_weight=float(variance_weight),covariance_weight=float(covariance_weight),
                target_std=float(target_std))
