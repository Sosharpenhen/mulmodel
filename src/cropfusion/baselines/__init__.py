"""Fair comparison models that share CropFusion's data and evaluation protocol."""

from .models import (
    DLinearBaseline,
    EarlyFusionGRUBaseline,
    MultiModelFusionGRUBaseline,
    PatchTSTBaseline,
    PersistenceBaseline,
    RSSMWorldModel,
    build_baseline,
)

__all__ = [
    "DLinearBaseline",
    "EarlyFusionGRUBaseline",
    "MultiModelFusionGRUBaseline",
    "PatchTSTBaseline",
    "PersistenceBaseline",
    "RSSMWorldModel",
    "build_baseline",
]
