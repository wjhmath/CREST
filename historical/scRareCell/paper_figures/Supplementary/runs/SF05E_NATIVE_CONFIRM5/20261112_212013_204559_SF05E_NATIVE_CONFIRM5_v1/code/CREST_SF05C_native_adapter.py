#!/usr/bin/env python3
"""Run one critical-module ablation through the original frozen CREST entry point."""
import argparse
import ast
from functools import wraps
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import runpy
import sys

ARMS = ("FULL", "NO_PRUNING", "NO_MIX")
PARAMS = {
    "phase1_epochs": 30, "phase2_epochs": 30, "batch_size": 256, "lr": 0.2,
    "tag_num": 50, "temperature": 0.5, "z_dim": 128, "random_prune_percent": 0,
    "num_workers": 0, "n_hvg": 2000, "n_gini": 0, "mask_prob": 0.3,
    "rare_threshold": 0.05, "print_freq": 20, "save_freq": 999,
}


def entry_argv(core, data_path, output, arm, seed):
    argv = [str(Path(core) / "run_rarecell.py"), arm,
            "--data_path", str(data_path), "--save_dir", str(output), "--seed", str(seed),
            "--prune_percent", "0" if arm == "NO_PRUNING" else "0.75"]
    for name, value in PARAMS.items():
        argv.extend(["--" + name, str(value)])
    return argv


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_sha256(value):
    """Hash tensor values and structured states without pickle or RNG draws."""
    import numpy as np
    import torch
    digest = hashlib.sha256()

    def add(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(b"tensor\0" + str(tensor.dtype).encode() + repr(tuple(tensor.shape)).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, np.ndarray):
            digest.update(b"array\0" + item.dtype.str.encode() + repr(item.shape).encode())
            digest.update(item.tobytes(order="C"))
        elif isinstance(item, dict):
            digest.update(b"dict\0")
            for key in sorted(item, key=lambda key: (type(key).__name__, repr(key))):
                add(key)
                add(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(type(item).__name__.encode() + b"\0" + str(len(item)).encode() + b"\0")
            for part in item:
                add(part)
        else:
            require(item is None or isinstance(item, (str, int, float, bool)),
                    "Unsupported state value: " + type(item).__name__)
            encoded = repr(item).encode()
            digest.update(type(item).__name__.encode() + b"\0" + str(len(encoded)).encode() + b"\0" + encoded)
    add(value)
    return digest.hexdigest()


def rng_sha256():
    import numpy as np
    import torch
    return tree_sha256({"python": random.getstate(), "numpy": np.random.get_state(),
                        "torch_cpu": torch.get_rng_state(),
                        "torch_cuda": torch.cuda.get_rng_state_all()})


def validate_core(core):
    tree = ast.parse((core / "ConMix.py").read_text(encoding="utf-8"))
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    require("train_ConMix" in functions and "generateLoss" in functions,
            "Missing frozen ConMix functions")
    train = functions["train_ConMix"]
    loss = functions["generateLoss"]
    require([arg.arg for arg in loss.args.args] ==
            ["feature1", "feature2", "random_labels", "temperature", "n_labels"],
            "Frozen generateLoss signature differs")
    loss_calls = [node for node in ast.walk(train) if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Name) and node.func.id == "generateLoss"]
    steps = [node for node in ast.walk(train) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == "step"
             and isinstance(node.func.value, ast.Name) and node.func.value.id == "optimizer"]
    require(len(loss_calls) == 2 and len(steps) == 1,
            "Expected two loss calls and one optimizer step in frozen ConMix")


def check_mask_epoch(layers, epoch, arm):
    require(len(layers) == 3, "Expected three effective masked layers in epoch " + str(epoch))
    count = sum(item["weights"] for item in layers)
    zeros = sum(item["zeros"] for item in layers)
    if arm == "NO_PRUNING":
        require(zeros == 0, "NO_PRUNING still masks weights")
    else:
        require(abs(zeros / count - 0.75) <= 0.01, "Unexpected effective mask sparsity")


def run_native(core, data_path, output, arm, seed):
    require(arm in ARMS and 0 <= seed < 2**32, "Invalid arm or seed")
    core = Path(core).resolve(strict=True)
    data_path = Path(data_path).absolute()
    require(data_path.is_file(), "Missing dataset: " + str(data_path))
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    result_dir = output / arm
    require(not result_dir.exists(), "Result directory already exists: " + str(result_dir))
    validate_core(core)
    source = core / "run_rarecell.py"
    source_path = str(source)
    audited_sources = ("run_rarecell.py", "ConMix.py", "models/sc_encoder.py", "prune/mask.py")
    audit = {"state": "FAILED", "arm": arm, "seed": seed, "data_path": str(data_path),
             "source_sha256": {name: file_sha256(core / name) for name in audited_sources},
             "phase1_mask_epochs": [], "phase2_optimizer_updates_by_epoch": [],
             "phase2_loss_calls_by_epoch": [], "loss_calls": 0, "inference_rng_sha256": {},
             "protocol": "ORIGINAL_ENTRY_NO_RNG_RESEED_NO_CHECKPOINT_RESTORE_V1"}
    original_cwd = Path.cwd()
    original_path = sys.path.copy()
    original_argv = sys.argv
    original_profiler = sys.getprofile()
    restores = []
    try:
        import numpy as np
        import torch
        require(torch.cuda.is_available(), "CUDA is unavailable")
        os.chdir(core)
        sys.path.insert(0, str(core))
        import ConMix
        from models.sc_encoder import PruneLinear
        from prune.mask import Mask
        require(Path(ConMix.__file__).resolve() == core / "ConMix.py", "Unexpected ConMix module")
        original_loss = ConMix.generateLoss
        original_train = ConMix.train_ConMix
        signature = inspect.signature(original_train)
        require({"model", "optimizer", "epoch"} <= set(signature.parameters),
                "Frozen training signature differs")
        original_prune = Mask.magnitudePruning
        original_forward = PruneLinear.forward
        seen = set()
        epochs = audit["phase1_mask_epochs"]

        @wraps(original_prune)
        def pruning(self, *args, **kwargs):
            if epochs:
                check_mask_epoch(epochs[-1], len(epochs), arm)
            require(len(epochs) < 30, "Unexpected extra SDCLR epoch")
            result = original_prune(self, *args, **kwargs)
            epochs.append([])
            seen.clear()
            return result

        @wraps(original_forward)
        def forward(self, *args, **kwargs):
            if self.prune_flag and id(self) not in seen:
                require(epochs, "Masked forward before a mask refresh")
                mask = self.prune_mask.detach()
                size = mask.numel()
                zeros = int((mask == 0).sum().item())
                ones = int((mask == 1).sum().item())
                require(size > 0 and tuple(mask.shape) == tuple(self.weight.shape)
                        and zeros + ones == size, "Invalid effective mask")
                epochs[-1].append({"weights": size, "zeros": zeros})
                seen.add(id(self))
            return original_forward(self, *args, **kwargs)

        @wraps(original_loss)
        def loss(feature1, feature2, random_labels, temperature, n_labels):
            audit["loss_calls"] += 1
            if arm != "NO_MIX":
                return original_loss(feature1, feature2, random_labels, temperature, n_labels)
            require(feature1.shape == feature2.shape and feature1.ndim == 2
                    and len(random_labels) == len(feature1), "Mismatched two-view representations")
            normalize = torch.nn.functional.normalize
            return ConMix.nt_xent(x=normalize(feature1, dim=-1), t=temperature,
                                  features2=normalize(feature2, dim=-1))

        @wraps(original_train)
        def training(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            model = bound.arguments["model"]
            optimizer = bound.arguments["optimizer"]
            epoch = int(bound.arguments["epoch"])
            calls = len(audit["phase2_optimizer_updates_by_epoch"])
            require(epoch == 31 + calls, "Unexpected original phase-2 epoch numbering")
            if calls == 0:
                audit["phase1_weights_sha256"] = tree_sha256(model.state_dict())
                audit["phase2_entry_rng_sha256"] = rng_sha256()
                audit["phase2_entry_optimizer_sha256"] = tree_sha256(optimizer.state_dict())
            initial_loss_calls = audit["loss_calls"]
            previous_loss_calls = initial_loss_calls
            updates = 0

            def updated(*unused):
                nonlocal updates, previous_loss_calls
                require(audit["loss_calls"] - previous_loss_calls == 2,
                        "Expected two loss calls per phase-2 optimizer update")
                previous_loss_calls = audit["loss_calls"]
                updates += 1

            if hasattr(optimizer, "register_step_post_hook"):
                hook = optimizer.register_step_post_hook(updated)
                try:
                    result = original_train(*args, **kwargs)
                finally:
                    hook.remove()
            else:
                original_step = optimizer.step
                @wraps(original_step)
                def step(*step_args, **step_kwargs):
                    value = original_step(*step_args, **step_kwargs)
                    updated()
                    return value
                optimizer.step = step
                try:
                    result = original_train(*args, **kwargs)
                finally:
                    optimizer.step = original_step
            count = audit["loss_calls"] - initial_loss_calls
            require(updates > 0 and count == 2 * updates, "Incomplete phase-2 updates or loss calls")
            audit["phase2_optimizer_updates_by_epoch"].append(updates)
            audit["phase2_loss_calls_by_epoch"].append(count)
            return result

        def profile(frame, event, arg):
            if event == "call" and frame.f_code.co_filename == source_path:
                label = {"adaptive_dim_fusion": "C5", "unsupervised_leiden_t5": "T5"}.get(frame.f_code.co_name)
                if label:
                    require(label not in audit["inference_rng_sha256"], "Repeated inference stage")
                    audit["inference_rng_sha256"][label] = rng_sha256()

        for obj, name, replacement in ((Mask, "magnitudePruning", pruning),
                                        (PruneLinear, "forward", forward),
                                        (ConMix, "generateLoss", loss),
                                        (ConMix, "train_ConMix", training)):
            restores.append((obj, name, getattr(obj, name)))
            setattr(obj, name, replacement)
        sys.argv = entry_argv(core, data_path, output, arm, seed)
        audit["core_argv"] = sys.argv.copy()
        sys.setprofile(profile)
        runpy.run_path(source_path, run_name="__main__")
        sys.setprofile(original_profiler)
        require(len(epochs) == 30, "Expected 30 SDCLR epochs")
        check_mask_epoch(epochs[-1], 30, arm)
        require(len(audit["phase2_optimizer_updates_by_epoch"]) == 30,
                "Expected 30 original phase-2 epochs")
        require(list(audit["inference_rng_sha256"]) == ["C5", "T5"], "Missing C5/T5 inference audit")
        for name in ("result.csv", "phase1.pt", "phase2.pt", "embeddings_cl.npy", "embeddings_fused.npy"):
            path = result_dir / name
            require(path.is_file() and path.stat().st_size > 0, "Missing output: " + str(path))
        options = {"map_location": "cpu"}
        if "weights_only" in inspect.signature(torch.load).parameters:
            options["weights_only"] = True
        checkpoint = torch.load(result_dir / "phase1.pt", **options)
        require(isinstance(checkpoint, dict), "Invalid original phase1 checkpoint")
        weights = checkpoint.get("state_dict", checkpoint)
        require(tree_sha256(weights) == audit["phase1_weights_sha256"],
                "Phase-2 entry weights differ from saved original phase1 checkpoint")
        for name, digest in audit["source_sha256"].items():
            require(file_sha256(core / name) == digest, "Frozen source changed: " + name)
        audit["output_sha256"] = {name: file_sha256(result_dir / name)
                                  for name in ("result.csv", "phase1.pt", "phase2.pt",
                                               "embeddings_cl.npy", "embeddings_fused.npy")}
        audit["phase1_checkpoint_sha256"] = file_sha256(result_dir / "phase1.pt")
        audit["state"] = "PASS"
        return result_dir
    except BaseException as exc:
        audit["error"] = repr(exc)
        raise
    finally:
        sys.setprofile(original_profiler)
        for obj, name, original in reversed(restores):
            setattr(obj, name, original)
        sys.argv = original_argv
        sys.path[:] = original_path
        os.chdir(original_cwd)
        temporary = output / "NATIVE_AUDIT.json.tmp"
        temporary.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output / "NATIVE_AUDIT.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    print(run_native(args.core, args.data_path, args.output, args.arm, args.seed))


if __name__ == "__main__":
    main()
