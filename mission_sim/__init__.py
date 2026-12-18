"""CPU mission simulator for morphology-aware multi-agent experiments.

This package deliberately has no Isaac, ROS, or robot hardware imports.
"""

from .core import World, route

__all__ = ["World", "route"]
