from discrete_diffusion_lm.methods.base import Method
from discrete_diffusion_lm.methods.ar import AR
from discrete_diffusion_lm.methods.dmmd import DMMD
from discrete_diffusion_lm.methods.masked import MaskedDiffusion


def build(name: str) -> Method:
    name = name.lower()
    if name == "ar":
        return AR()
    if name in {"md", "masked"}:
        return MaskedDiffusion()
    if name == "dmmd":
        return DMMD()
    raise ValueError(f"unknown method: {name}")


__all__ = ["Method", "AR", "DMMD", "MaskedDiffusion", "build"]
