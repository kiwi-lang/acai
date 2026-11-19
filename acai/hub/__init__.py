"""Inference hub runtime: the single-GPU service manager (see :mod:`acai.hub.manager`)."""

from acai.hub.manager import Hub, HubError, gpu_fraction

__all__ = ["Hub", "HubError", "gpu_fraction"]
