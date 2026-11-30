"""Private bounded LTX25 import worker. Never activates Suite/vendor init."""
import importlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import types


class TensorWriter:
    """Safetensors streaming writer with a reserved, space-padded JSON header."""
    RESERVE = 2 * 1024 * 1024

    def __init__(self, path):
        self.stream = Path(path).open("wb")
        self.stream.seek(8 + self.RESERVE)
        self.header = {}
        self.offset = 0

    def add(self, key, array):
        import mlx.core as mx
        import numpy as np
        mx.eval(array)
        dtype = {mx.float32: "F32", mx.float16: "F16", mx.bfloat16: "BF16", mx.uint32: "U32"}[array.dtype]
        value = array.view(mx.uint16) if array.dtype == mx.bfloat16 else array
        data = np.asarray(value).tobytes(order="C")
        self.header[key] = dict(dtype=dtype, shape=list(array.shape), data_offsets=[self.offset, self.offset + len(data)])
        self.stream.write(data)
        self.offset += len(data)

    def close(self):
        try:
            raw = json.dumps(self.header, separators=(",", ":")).encode()
            if len(raw) > self.RESERVE:
                raise ValueError("Safetensors header exceeded reserved space.")
            self.stream.seek(0)
            self.stream.write(struct.pack("<Q", self.RESERVE))
            self.stream.write(raw + b" " * (self.RESERVE - len(raw)))
        finally:
            self.stream.close()


def support(name):
    package = "_sdmlx_ltx25_convert"
    if package not in sys.modules:
        module = types.ModuleType(package)
        module.__path__ = [str(Path(__file__).parent)]
        sys.modules[package] = module
    return importlib.import_module(package + "." + name)


def clone_copy(source, target):
    return support('package_files').clone_or_copy(source, target)


def convert(request):
    import mlx.core as mx
    lab = support("ltx25_lab")
    support("ltx25_worker").verify_runtime(lab.RUNTIME_COMMIT)
    community = support("ltx25_community")
    donor = lab.inspect_package(request["donor"])
    source = support("ltx25_source").CommunitySource(request["source"]).validate_against(donor)
    before = source.path.stat()
    source_hash = community.digest(source.path)
    profile = request.get("profile", community.PROFILE)
    if profile not in {community.PROFILE, community.WORKFLOW_PROFILE}:
        raise ValueError("Unsupported LTX25 import profile.")
    neutral = profile == community.WORKFLOW_PROFILE
    output = Path(request["output"])
    output.mkdir()
    changed = {"README.md", "embedded_config.json", "split_model.json", "transformer-distilled.safetensors", "connector.safetensors", "spatial_upscaler_x2_v1_0.safetensors", "spatial_upscaler_x2_v1_0_config.json"}
    if neutral:
        changed -= {community.NATIVE_UPSCALER, community.NATIVE_UPSCALER.replace(".safetensors", "_config.json")}
    for name in lab.SOURCE_FILES.keys() - changed:
        clone_copy(donor / name, output / name)
    if not neutral and community.digest(request["upscaler"]) != community.UPSCALER_SHA256:
        raise ValueError("Upscaler changed before conversion.")
    if not neutral:
        clone_copy(request["upscaler"], output / community.UPSCALER)
        (output / community.UPSCALER.replace(".safetensors", "_config.json")).write_text(json.dumps({"config": community.UPSCALER_CONFIG}))
    decode = support("ltx25_quant").decode
    quantized = 0
    for component, filename in (("transformer", "transformer-distilled.safetensors"), ("connector", "connector.safetensors")):
        writer = TensorWriter(output / filename)
        try:
            for index, (key, plan) in enumerate(sorted(source.plan.items())):
                if not key.startswith(component + "."):
                    continue
                value = decode(plan)
                mx.eval(value)
                if not bool(mx.all(mx.isfinite(value)).item()):
                    raise ValueError(f"Nonfinite decoded weight: {key}")
                if key.startswith("transformer.transformer_blocks.") and key.endswith(".weight") and value.ndim == 2:
                    packed, scales, biases = mx.quantize(value.astype(mx.bfloat16), bits=8, group_size=64)
                    writer.add(key, packed)
                    writer.add(key[:-6] + "scales", scales)
                    writer.add(key[:-6] + "biases", biases)
                    del packed, scales, biases
                    quantized += 1
                else:
                    writer.add(key, value)
                del value
                mx.clear_cache()
                if index % 100 == 0:
                    print(f"converted {index}/{len(source.plan)} targets", flush=True)
        finally:
            writer.close()
        support('package_reuse').reuse_identical_file(output / filename)
    config = dict(source.config, model_version="2.5.0")
    config["transformer"] = dict(config["transformer"])
    config["transformer"]["text_encoder_norm_type"] = config["transformer"]["text_encoder_norm_type"].lower()
    (output / "embedded_config.json").write_text(json.dumps(config, indent=2))
    (output / "split_model.json").write_text(json.dumps({"recipe": "ltx-2.5", "source": "community", "profile": profile}))
    (output / "source_contract.json").write_text(json.dumps({"source_sha256": source_hash, "metadata": source.metadata, "logical_targets": len(source.plan), "source_formats": source.formats, "q8_weights": quantized, "recipe": community.RECIPE}, indent=2))
    (output / "README.md").write_text("Experimental LTX25 community import. Source weights, including connectors, are authoritative. Companion license is not the community checkpoint license. Redgraft reference profile; MLX RNG differs from Torch. See source_contract.json.\n")
    if neutral:
        (output / "README.md").write_text("LTX25 community weights; training variant unclassified. "
            "Sampling recipe is selected by the workflow. The legacy transformer-distilled filename is a runtime slot, "
            "not proof of distillation. Source weights/connectors are authoritative; companions are independently copied.\n")
    after = source.path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise ValueError("Source changed during import.")
    # Independently reread packed output and require exact learned geometry.
    support("ltx25_source").CommunitySource(source.path).validate_against(output)
    manifest = dict(package_format=community.FORMAT, profile=profile, recipe=community.RECIPE,
                    runtime_commit=lab.RUNTIME_COMMIT, companions=dict(repo_id=lab.SOURCE_REPO, revision=lab.SOURCE_REVISION),
                    upscaler_sha256=community.UPSCALER_SHA256, source_identity=request["source_identity"], source_sha256=source_hash,
                    files={p.name: {"size": p.stat().st_size, "sha256": community.digest(p)} for p in output.iterdir()})
    if neutral:
        manifest["source_variant"] = "unclassified"
        manifest["upscaler_sha256"] = manifest["files"][community.NATIVE_UPSCALER]["sha256"]
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    community.inspect_package(output)
    print(f"Validated {len(source.plan)} learned targets, {quantized} Q8 matrices; source SHA256 {source_hash}", flush=True)


if __name__ == "__main__":
    convert(json.loads(Path(sys.argv[1]).read_text()))
