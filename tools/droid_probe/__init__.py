"""droid_probe: read-only runtime instrumentation of the official DROID-SLAM (research/probe_spec.md, v1).

Usage (see scripts/run_euroc.py --probe {L0,L1}):
    import droid_probe
    probe = droid_probe.install(out_dir / "probe", level="L1", args=args)   # before Droid(args)
    ...  droid.track(...) / droid.terminate(...)
    probe.close()
Nothing in external/DROID-SLAM is modified; methods are wrapped on the classes at run time.
"""
from .probe import Probe, install, SPEC_VERSION  # noqa: F401
