"""Equal-variance Laplace/Gaussian kernels and versioned transport schedules."""
from dataclasses import dataclass
import math
import torch

SAMPLER_VERSION = "laplace-score-heuristic-heun-v1"


def _validate_noise_family(noise_family):
    if not isinstance(noise_family, str) or noise_family not in ("laplace", "gaussian"):
        raise ValueError("noise_family must be 'laplace' or 'gaussian'")


def sampler_version(noise_family="laplace"):
    """Identify the conditional score family used by the common Heun transport."""
    _validate_noise_family(noise_family)
    return f"{noise_family}-score-heuristic-heun-v1"


@dataclass(frozen=True)
class BridgeSchedule:
    peak_scale: float = .5
    eps: float = .001
    noise_family: str = "laplace"

    def __post_init__(self):
        _validate_noise_family(self.noise_family)
        if isinstance(self.peak_scale,bool) or not math.isfinite(self.peak_scale) or self.peak_scale <= 0:
            raise ValueError("peak_scale must be positive finite")
        if isinstance(self.eps,bool) or not math.isfinite(self.eps) or not 0 < self.eps < .5:
            raise ValueError("eps must be strictly between zero and .5")

    def sigma(self, t):
        if not torch.isfinite(t).all() or torch.any((t < 0) | (t > 1)):
            raise ValueError("time must lie in [0,1]")
        # peak_scale is always the reference Laplace b at t=.5.  Gaussian
        # standard deviation is sqrt(2)*b, so conditional variances match.
        scale = 2 * self.peak_scale * torch.sqrt(t * (1-t))
        return scale * math.sqrt(2) if self.noise_family == "gaussian" else scale

    @property
    def gamma(self):
        # The shared heuristic transport gain is independent of noise family.
        return 4 * self.peak_scale ** 2

    def validate_dtype(self,dtype):
        times=torch.tensor([self.eps,1-self.eps],dtype=dtype)
        family_peak=self.peak_scale*(math.sqrt(2) if self.noise_family=="gaussian" else 1)
        scale=torch.tensor([family_peak,self.gamma],dtype=dtype)
        if not (torch.isfinite(times).all() and (times>0).all() and (times<1).all()
                and times[0]<times[1] and torch.isfinite(scale).all() and (scale>0).all()):
            raise ValueError(f'schedule must have representable interior cutoffs and scale in {dtype}')

def bridge_noise(reference, noise_family="laplace", *, generator=None, uniform=None):
    """Standard family noise; explicit streams share one inverse-CDF uniform draw.

    Supplied uniforms must be strictly interior and match the reference shape,
    dtype and device.  With no explicit stream, the Laplace path preserves the
    existing reparameterized sampler and its global-RNG sequence.
    """
    _validate_noise_family(noise_family)
    if not torch.is_floating_point(reference):
        raise ValueError("noise reference must have floating dtype")
    if uniform is not None and generator is not None:
        raise ValueError("supply uniform or generator, not both")
    if uniform is None and generator is None and noise_family == "laplace":
        return torch.distributions.Laplace(torch.zeros_like(reference), torch.ones_like(reference)).rsample()
    if uniform is None:
        uniform = torch.rand(reference.shape, device=reference.device, dtype=reference.dtype, generator=generator)
        # rand includes zero.  Its finite probability resolution, rather than
        # the much smaller normal/subnormal floor, bounds meaningful quantiles
        # and avoids artificial extreme-tail draws at the zero endpoint.
        uniform = uniform.clamp_min(torch.finfo(reference.dtype).eps)
    elif (uniform.shape != reference.shape or uniform.device != reference.device
          or uniform.dtype != reference.dtype or not torch.isfinite(uniform).all()
          or torch.any((uniform <= 0) | (uniform >= 1))):
        raise ValueError("uniform must be finite, strictly interior and match the noise reference")
    if noise_family == "laplace":
        return torch.where(uniform < .5, torch.log(2*uniform), -torch.log(2*(1-uniform)))
    # ndtri avoids the subtraction precision loss of erfinv(2*u-1) near zero.
    calculation = uniform if uniform.dtype in (torch.float32, torch.float64) else uniform.float()
    return torch.special.ndtri(calculation).to(reference.dtype)


def laplace_noise(reference, *, generator=None, uniform=None):
    """Reparameterized independent unit-scale Laplace coordinates (legacy API)."""
    return bridge_noise(reference, "laplace", generator=generator, uniform=uniform)


def normalized_score_target(noise, noise_family="laplace"):
    """Return sigma times the conditional score: -sign(eps_L) or -eps_G."""
    _validate_noise_family(noise_family)
    return -noise.sign() if noise_family == "laplace" else -noise

def _time(t, x):
    t = torch.as_tensor(t, device=x.device, dtype=x.dtype)
    if t.ndim == 0:
        t = t.expand(x.shape[0])
    if t.shape != (x.shape[0],):
        raise ValueError("time must be scalar or one per row")
    return t

def bridge_sample(x0, xT, t, noise, schedule=BridgeSchedule()):
    if x0.ndim != 2 or x0.shape != xT.shape or noise.shape != x0.shape:
        raise ValueError("endpoints and noise must be matching matrices")
    if not all(torch.isfinite(x).all() for x in (x0,xT,noise)):
        raise ValueError("bridge inputs must be finite")
    t = _time(t,x0)
    sig = schedule.sigma(t)[:,None]
    return (1-t[:,None])*x0 + t[:,None]*xT + sig*noise

def bridge_score(state, center, t, schedule=BridgeSchedule()):
    if state.shape != center.shape or state.ndim != 2:
        raise ValueError("state and center must be matching matrices")
    if not torch.isfinite(state).all() or not torch.isfinite(center).all():
        raise ValueError("state and center must be finite")
    sig = schedule.sigma(_time(t,state))
    if torch.any(sig <= 0):
        raise ValueError("score is singular at endpoints")
    if schedule.noise_family == "laplace":
        return -(state-center).sign()/sig[:,None]
    return -(state-center)/sig[:,None].square()


def laplace_score(state, center, t, schedule=BridgeSchedule()):
    """Legacy Laplace conditional score; use bridge_score for other families."""
    if schedule.noise_family != "laplace":
        raise ValueError("laplace_score requires noise_family='laplace'")
    return bridge_score(state, center, t, schedule)
