"""Standalone Ocula vision-language-action policies."""

__all__ = ["OculaVLAPolicy"]


def __getattr__(name: str):
    if name == "OculaVLAPolicy":
        from ocula_vla.policy import OculaVLAPolicy

        return OculaVLAPolicy
    raise AttributeError(name)
