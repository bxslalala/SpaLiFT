"""Shared context-conditioned molecular networks and differentiable correspondence."""
import math
import torch
from torch import nn

def mlp(widths):
    layers=[]
    for a,b in zip(widths[:-1], widths[1:]):
        layers.extend([nn.Linear(a,b),nn.LayerNorm(b),nn.SiLU()])
    return nn.Sequential(*layers)

class SpaLIFT(nn.Module):
    def __init__(self,n_features,n_modalities,n_slices,latent_dim=64,hidden_dims=(512,256),heads=4,
                 local_score_skip=False,score_peak_scale=.5,encoder_feature_indices=None,he_dim=0):
        super().__init__()
        values=(n_features,n_modalities,n_slices,latent_dim,heads,*hidden_dims)
        if not hidden_dims or any(isinstance(x,bool) or not isinstance(x,int) or x<1 for x in values):
            raise ValueError("network dimensions must be positive integers")
        if latent_dim % heads:
            raise ValueError("latent_dim must be divisible by heads")
        self.n_features,self.n_modalities,self.n_slices=n_features,n_modalities,n_slices
        self.latent_dim,self.heads=latent_dim,heads
        self.local_score_skip=local_score_skip
        self.score_peak_scale=score_peak_scale
        self.architecture=dict(n_features=n_features,n_modalities=n_modalities,n_slices=n_slices,
                               latent_dim=latent_dim,hidden_dims=tuple(hidden_dims),heads=heads,
                               local_score_skip=local_score_skip,score_peak_scale=score_peak_scale,
                               encoder_feature_indices=encoder_feature_indices)
        if encoder_feature_indices is not None:
            if not encoder_feature_indices or min(encoder_feature_indices)<0 or max(encoder_feature_indices)>=n_features:
                raise ValueError('invalid encoder feature indices')
            feature_mask=torch.zeros(n_features,dtype=torch.bool)
            feature_mask[encoder_feature_indices]=True
            self.register_buffer('encoder_feature_mask',feature_mask)
        if local_score_skip:
            self.local_score_gain=nn.Parameter(torch.tensor(1.))
        self.modality_embedding=nn.Embedding(n_modalities,16)
        self.slice_embedding=nn.Embedding(n_slices,16)
        self.encoder=nn.Sequential(mlp((2*n_features+16,*hidden_dims)),nn.Linear(hidden_dims[-1],latent_dim))
        self.decoder=nn.Sequential(mlp((latent_dim+16,*reversed(hidden_dims))),nn.Linear(hidden_dims[0],n_features))
        width=hidden_dims[0]
        self.score_net=nn.ModuleDict({
            'input':nn.Linear(2*n_features+32+16,width),
            'residual':nn.Sequential(nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,width)),
            'output':nn.Sequential(nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,n_features))
        })
        self.query=nn.Linear(latent_dim,latent_dim,bias=False)
        self.key=nn.Linear(latent_dim,latent_dim,bias=False)
        self.register_buffer('time_frequencies', torch.exp(torch.linspace(0,math.log(1000),8)))
        if type(he_dim) is not int or he_dim < 0:
            raise ValueError('he_dim must be a nonnegative integer')
        self.he_dim = he_dim
        if he_dim:
            self.architecture['he_dim'] = he_dim
            self.he_projection = nn.Linear(he_dim, self.latent_dim, bias=False)

    def correspondence_input(self, z, he=None):
        """Condition only Q/K on the registered morphology of these same rows."""
        if not self.he_dim:
            if he is not None:
                raise ValueError('H&E features supplied to a molecular-only model')
            return z
        if he is None or he.shape != (len(z), self.he_dim) or not torch.isfinite(he).all():
            raise ValueError('expected finite H&E features for every correspondence row')
        return z + self.he_projection(he.to(z))

    def _embedding(self, table, index, rows):
        if isinstance(index,bool) or not isinstance(index,int) or not 0<=index<table.num_embeddings:
            raise ValueError("invalid context index")
        return table.weight[index].expand(rows,-1)

    def encode(self,x,modality,mask=None):
        if x.ndim!=2 or x.shape[1]!=self.n_features or x.shape[0]==0:
            raise ValueError("encoder input has invalid shape")
        if mask is None: mask=torch.ones_like(x,dtype=torch.bool)
        if mask.dtype!=torch.bool or mask.shape!=x.shape:
            raise ValueError("encoder mask must be boolean and match input")
        if hasattr(self,'encoder_feature_mask'): mask=mask & self.encoder_feature_mask[None,:]
        clean=torch.where(mask,x,0)
        if not mask.any(dim=1).all() or not torch.isfinite(clean).all():
            raise ValueError("each row must have finite observed features")
        em=self._embedding(self.modality_embedding,modality,len(x))
        return self.encoder(torch.cat((clean,mask.to(x.dtype),em),dim=-1))

    def decode(self,z,target_modality):
        em=self._embedding(self.modality_embedding,target_modality,len(z))
        return self.decoder(torch.cat((z,em),dim=-1))

    def scaled_score(self,state,t,endpoint,target_modality,target_slice):
        """Return a scaled score; the bridge selects its family-specific target."""
        if state.shape!=endpoint.shape or state.ndim!=2 or state.shape[1]!=self.n_features:
            raise ValueError("score input shape mismatch")
        if t.ndim==0: t=t.expand(len(state))
        angles=t[:,None]*self.time_frequencies.to(state.dtype)[None,:]
        time=torch.cat((angles.sin(),angles.cos()),dim=1)
        em=self._embedding(self.modality_embedding,target_modality,len(state))
        es=self._embedding(self.slice_embedding,target_slice,len(state))
        h=self.score_net['input'](torch.cat((state,endpoint,time,em,es),dim=-1))
        h=h+self.score_net['residual'](h)
        global_score=self.score_net['output'](h)
        if self.local_score_skip:
            sigma=2*self.score_peak_scale*torch.sqrt(t*(1-t))
            if torch.any(sigma<=0): raise ValueError('local score requires interior time')
            displacement=(state-endpoint)/sigma[:,None]
            # Coordinatewise nonlinear path removes the fixed low-rank output
            # restriction and respects the [-1,1] scaled-score target range.
            return torch.tanh(global_score-torch.nn.functional.softplus(self.local_score_gain)*displacement)
        return global_score

    def correspondence(self,z_source,z_target,source_he=None,target_he=None):
        z_source = self.correspondence_input(z_source, source_he)
        z_target = self.correspondence_input(z_target, target_he)
        d=self.latent_dim//self.heads
        q=self.query(z_source).reshape(-1,self.heads,d).transpose(0,1)
        k=self.key(z_target).reshape(-1,self.heads,d).transpose(0,1)
        return (torch.matmul(q,k.transpose(1,2))/math.sqrt(d)).softmax(-1).mean(0)
