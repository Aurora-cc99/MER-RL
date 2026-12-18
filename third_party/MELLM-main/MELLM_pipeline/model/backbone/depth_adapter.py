from contextlib import ExitStack
from importlib import import_module
from inspect import signature


def depth_module():
    for name in ("thirdparty.DepthAnythingV2.depth_anything_v2.dpt", "depth_anything_v2.dpt"):
        try:
            return import_module(name)
        except ModuleNotFoundError as exc:
            if exc.name != name and not name.startswith(f"{exc.name}."):
                raise
    raise ModuleNotFoundError(
        "MEFlowNet requires Depth Anything V2. Add the directory containing "
        "depth_anything_v2/dpt.py to PYTHONPATH."
    )


def intermediate_features(head, features, patch_h, patch_w):
    if "return_intermediate" in signature(head.forward).parameters:
        return head(features, patch_h, patch_w, return_intermediate=True)

    paths = {}
    scratch = head.scratch
    with ExitStack() as hooks:
        for index in range(1, 5):
            block = getattr(scratch, f"refinenet{index}")
            hooks.enter_context(block.register_forward_hook(
                lambda module, args, output, i=index: paths.update({i: output})
            ))
        hooks.enter_context(scratch.output_conv2.register_forward_pre_hook(
            lambda module, args: paths.update({0: args[0]})
        ))
        head(features, patch_h, patch_w)
    if len(paths) != 5:
        raise RuntimeError("DPTHead must expose its four refinement paths and pre-depth features")
    return tuple(paths[i] for i in range(5))
