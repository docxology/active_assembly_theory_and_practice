"""Assembly package adapter layer and trace bundle schema."""

from .schema import (
    BasicBlock,
    CfgEdge,
    PackageProvenance,
    TraceBundle,
    build_static_cfg,
    build_trace_bundle,
    trace_bundle_to_json,
)

__version__ = "0.1.0"

__all__ = [
    "BasicBlock",
    "CfgEdge",
    "PackageProvenance",
    "TraceBundle",
    "build_static_cfg",
    "build_trace_bundle",
    "trace_bundle_to_json",
]
