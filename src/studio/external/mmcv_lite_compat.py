"""
MMPose with mmcv-lite (imported by the MMPose runner before mmpose).

mmcv-lite is the OpenMMLab core without compiled CUDA ops: full mmcv has no
wheels for current PyTorch / RTX 50 GPUs and would have to be compiled.
RTMPose (CSPNeXt + SimCC head) needs none of those ops, but mmpose 1.3.2
imports MultiScaleDeformableAttention at module level for its EDPose model.
When mmcv.ops can't load, this registers a stand-in mmcv.ops whose classes
raise only if a model actually builds them. Other mmcv.ops imports in
mmpose / mmengine are optional (inside try / except ImportError) and still
see them as missing.
"""
import sys
import types


def install():
    try:
        import mmcv.ops  # noqa: F401  (full mmcv: nothing to do)
        return False
    except Exception:
        pass
    import mmcv
    ops = types.ModuleType("mmcv.ops")
    ops.__doc__ = "Stand-in: compiled mmcv ops are not available (mmcv-lite)."

    class MultiScaleDeformableAttention:  # noqa: D401
        def __init__(self, *a, **k):
            raise RuntimeError("This model needs compiled mmcv ops (MultiScaleDeformableAttention), which "
                               "mmcv-lite doesn't have. RTMPose models don't need them.")

    ops.MultiScaleDeformableAttention = MultiScaleDeformableAttention
    sys.modules["mmcv.ops"] = ops
    mmcv.ops = ops
    return True
