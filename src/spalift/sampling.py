"""Common heuristic reverse transport for both conditional score families.

Neither family is claimed to be an exact reverse diffusion by this control.
"""
import torch
from .bridge import BridgeSchedule

def heun(field,initial,times):
    if times.ndim!=1 or len(times)<2 or not torch.isfinite(times).all() or not (times[1:]<times[:-1]).all():
        raise ValueError("integration times must be finite strictly descending")
    x=initial.clone()
    for t,next_t in zip(times[:-1],times[1:]):
        dt=next_t-t
        first=field(x,t)
        second=field(x+dt*first,next_t)
        x=x+dt*(first+second)/2
        if not torch.isfinite(x).all(): raise ValueError("nonfinite reverse integration")
    return x

@torch.no_grad()
def generate(model,source,source_modality,target_modality,target_slice,*,source_mask=None,
             schedule=BridgeSchedule(),steps=128):
    if isinstance(steps,bool) or not isinstance(steps,int) or steps<2:
        raise ValueError("steps must be an integer >=2")
    schedule.validate_dtype(source.dtype)
    z=model.encode(source,source_modality,source_mask)
    endpoint=model.decode(z,target_modality)
    times=torch.linspace(1-schedule.eps,schedule.eps,steps+1,device=source.device,dtype=source.dtype)
    def field(state,t):
        batch_time=t.expand(len(state))
        # sigma is Laplace b or Gaussian sqrt(2)*b.  gamma remains the fixed
        # reference gain, avoiding a second family-dependent sampler change.
        score=model.scaled_score(state,batch_time,endpoint,target_modality,target_slice)/schedule.sigma(batch_time)[:,None]
        return (endpoint-state)/(1-t)-schedule.gamma*score
    return heun(field,endpoint,times)
