"""Optional Qwen3.5/Gemma3 prompt generation; isolated MLX, never MPS fallback."""
from pathlib import Path
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading

from comfy_api.latest import io
import comfy.model_management
import folder_paths

from .qwen21_assets import _download, roots

PE_MODELS = {
    "Qwen Image 2.1 / Prompt Enhancer T2I (auto-download)": (
        "Qwen/Qwen-Image-2.1-PE-T2I", "f3ed7985c788ad75b3ab7223e0c4c51e2a43545b", "qwen21_pe_t2i"),
    "Qwen Image 2.1 / Prompt Enhancer I2I (auto-download)": (
        "Qwen/Qwen-Image-2.1-PE-I2I", "72927bc08afc99b7888ceb7d7d51a12db3700bbd", "qwen21_pe_i2i"),
}
_LOCK = threading.RLock()
VLM_WHEEL = ("https://files.pythonhosted.org/packages/2a/7a/"
    "b94b11f2c738ac9890c1cdbd9ca2c3396755efefc6af683f54b6a861b71a/"
    "mlx_vlm-0.7.4-py3-none-any.whl#sha256=7a3e8e288b21115630c4eab75e9ffc38e4b1770f9d2ce4992d29ecffe75a628c")


def pe_clip(selection, clip_type):
    if clip_type not in {spec[2] for spec in PE_MODELS.values()}:
        raise ValueError("Select a Qwen Image 2.1 prompt-enhancer loader type")
    if selection not in PE_MODELS:
        from .qwen35_local import local_options, inspect_model
        path = local_options().get(selection)
        if path is None:
            raise ValueError("Select an official enhancer or a supported Qwen3.5 PE model folder from text_encoders")
        return {"type": "qwen21-pe", "pe_type": clip_type, "local_model": inspect_model(path)}
    if selection not in PE_MODELS or PE_MODELS[selection][2] != clip_type:
        raise ValueError("Select the matching Qwen Image 2.1 Prompt Enhancer entry and loader type")
    repo, revision, _ = PE_MODELS[selection]
    # A deferred descriptor: downloads and initialization happen only when text
    # generation is evaluated, not just when a workflow is opened.
    return {"type": "qwen21-pe", "pe_type": clip_type, "repo": repo, "revision": revision}


def valid_pe_model(root, clip):
    marker = root / "sdmlx-pe-source.json"
    try:
        manifest = json.loads(marker.read_text())
        if manifest.get("repo") == clip["repo"] and manifest.get("revision") == clip["revision"] and all(
                Path(name).name == name and (root / name).is_file() and (root / name).stat().st_size == size
                for name, size in manifest.get("files", {}).items()) and manifest.get("files"):
            return True
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return False


def ensure_pe_model(clip):
    if "local_model" in clip:
        from .qwen35_local import inspect_model
        if clip.get("pe_type") not in {spec[2] for spec in PE_MODELS.values()}:
            raise ValueError("Invalid local prompt-enhancer role")
        current = inspect_model(clip["local_model"]["path"])
        if current != clip["local_model"]:
            raise ValueError("Qwen3.5 PE model files changed; reload the CLIP Loader and run again")
        return Path(current["path"])
    if not any((clip.get("repo"), clip.get("revision"), clip.get("pe_type")) == spec
               for spec in PE_MODELS.values()):
        raise ValueError("Unrecognized Qwen21 prompt-enhancer contract")
    libraries = roots("text_encoders")
    if not libraries:
        raise ValueError("Qwen21 requires a registered text encoder library")
    name = clip["repo"].split("/")[-1] + "-" + clip["revision"][:12]
    # Comfy may put its legacy clip alias before text_encoders. Existing assets
    # in any registered library, including symlinked internal storage, win.
    for library in libraries:
        if valid_pe_model(library / name, clip):
            return library / name
    root = libraries[0] / name
    marker = root / "sdmlx-pe-source.json"
    _download(["*.json", "*.jinja", "*.txt", "*.safetensors", "LICENSE"], root,
              repo=clip["repo"], revision=clip["revision"])
    config = json.loads((root / "config.json").read_text())
    if config.get("model_type") != "qwen3_5" or config["text_config"]["num_hidden_layers"] != 32:
        raise ValueError("Unexpected PE architecture")
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    files = {"config.json", "tokenizer.json", "tokenizer_config.json", "processor_config.json", *index.values()}
    if any(Path(name).name != name for name in files):
        raise ValueError("PE index contains a non-local shard path")
    marker.write_text(json.dumps({"repo": clip["repo"], "revision": clip["revision"],
                                 "files": {name: (root / name).stat().st_size for name in files}}, indent=2))
    return root


def run_process(command, log_path):
    """Only the child process group created here is terminated on cancellation."""
    with Path(log_path).open("a") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                comfy.model_management.throw_exception_if_processing_interrupted()
                try:
                    code = process.wait(timeout=.25)
                    break
                except subprocess.TimeoutExpired:
                    pass
            if code:
                raise RuntimeError(f"SDMLX prompt runtime failed (exit {code}). See {log_path}")
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)


def ensure_python():
    root = Path(folder_paths.get_user_directory()) / "SDMLX/runtimes/qwen21-pe-0.7.4"
    python = root / "bin/python3"
    root.parent.mkdir(parents=True, exist_ok=True)
    log = root.parent / "qwen21-pe-install.log"
    marker = root / "sdmlx-runtime.json"
    if marker.is_file() and python.is_file():
        return python
    print(f"SDMLX Qwen21: installing isolated prompt runtime at {root}; log: {log}", flush=True)
    if not python.is_file():
        run_process([sys.executable, "-m", "venv", str(root)], log)
    run_process([str(python), "-m", "pip", "install", "--disable-pip-version-check",
                 VLM_WHEEL, "mlx==0.32.2", "transformers==5.14.0"], log)
    run_process([str(python), "-c", "from mlx_vlm import load; from mlx_vlm.models.qwen3_5 import Model"], log)
    marker.write_text(json.dumps({"mlx_vlm": "0.7.4", "mlx": "0.32.2", "transformers": "5.14.0"}))
    return python


def format_prompt(prompt, system_prompt, thinking, image_count, use_default_template=True):
    # Match Comfy Qwen35ImageTokenizer (including raw-template precedence).
    if prompt.startswith("<|im_start|>"):
        return prompt
    prefix = f"<|im_start|>system\n{system_prompt}<|im_end|>\n" if system_prompt and use_default_template else ""
    media = "<|vision_start|><|image_pad|><|vision_end|>" * image_count
    return (prefix + f"<|im_start|>user\n{media}{prompt}<|im_end|>\n<|im_start|>assistant\n" +
            ("" if thinking else "<think>\n</think>\n"))


def split_thinking(generated, prompt):
    reasoning, _, text = generated.partition("</think>")
    if not reasoning.lstrip().startswith("<think>") and not prompt.rstrip().endswith("<think>"):
        reasoning, text = "", generated
    return text.strip(), reasoning.replace("<think>", "", 1).strip()


def prepare_reference_images(image):
    """Exact Comfy Qwen35 CPU preprocessing, without an 8-bit/PIL round trip."""
    import numpy as np
    from comfy.text_encoders.qwen_vl import process_qwen2vl_images
    patches, grids = [], []
    for frame in image:
        pixels, grid = process_qwen2vl_images(frame.detach().cpu()[None], patch_size=16,
            image_mean=[.5, .5, .5], image_std=[.5, .5, .5])
        patches.append(pixels.float().numpy())
        grids.append(grid.numpy())
    if not patches:
        raise ValueError("Prompt enhancer reference image batch is empty")
    return np.concatenate(patches), np.concatenate(grids)


class SDMLXTextGenerateQwen21(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        modes = [io.DynamicCombo.Option(key="on", inputs=[
            io.Float.Input("temperature", default=.7, min=.01, max=2., step=.000001),
            io.Int.Input("top_k", default=64, min=0, max=1000),
            io.Float.Input("top_p", default=.95, min=0., max=1., step=.01),
            io.Float.Input("min_p", default=.05, min=0., max=1., step=.01),
            io.Float.Input("repetition_penalty", default=1.05, min=0., max=5., step=.01),
            io.Int.Input("seed", default=0, min=0, max=0xffffffffffffffff),
            io.Float.Input("presence_penalty", optional=True, default=0., min=0., max=5., step=.01)]),
            io.DynamicCombo.Option(key="off", inputs=[])]
        return io.Schema(node_id="SDMLXTextGenerateQwen21",
            display_name="🍏 SDMLX Generate Prompt", category="SDMLX/Conditioning",
            search_aliases=["Generate Qwen 2.1 Prompt", "MOSS Prompt Enhancer", "Gemma3", "image analysis", "prompt enhancer"],
            inputs=[io.Custom("mlx_clip").Input("clip", tooltip="MOSS Image CLIP, Qwen 2.1 Prompt Enhancer or LTX-2.3 Gemma3 CLIP. MOSS accepts text and reference images."),
                io.String.Input("prompt", multiline=True, dynamic_prompts=True, default=""),
                io.Image.Input("image", optional=True), io.Image.Input("video", optional=True),
                io.Audio.Input("audio", optional=True),
                io.Int.Input("max_length", default=512, min=1, max=32768),
                io.DynamicCombo.Input("sampling_mode", options=modes, display_name="Sampling Mode"),
                io.Boolean.Input("thinking", optional=True, default=False),
                io.Boolean.Input("use_default_template", optional=True, default=True, advanced=True),
                io.Combo.Input("mtp", options=["auto", "off", "2", "3", "4", "5"], default="auto", optional=True),
                io.String.Input("system_prompt", force_input=True, optional=True),
                io.Boolean.Input("keep_model_loaded", optional=True, default=True, advanced=True,
                    tooltip="Keep the Qwen 2.1 enhancer loaded between runs (10 minute idle timeout). MOSS and Gemma release their worker after each request.")],
            outputs=[io.String.Output(display_name="generated_text"), io.String.Output(display_name="thinking")])

    @classmethod
    def execute(cls, clip, prompt, max_length, sampling_mode, image=None, thinking=False,
                use_default_template=True, video=None, audio=None, mtp="auto", system_prompt="", keep_model_loaded=True):
        if clip.get("type") == "moss-image":
            if audio is not None or video is not None:
                raise ValueError("MOSS prompt enhancement supports text and reference images.")
            if mtp not in ("auto", "off"):
                raise ValueError("MOSS on MLX uses ordinary autoregressive decoding. Select MTP auto or off.")
            from .moss_prompt import enhance
            return io.NodeOutput(*enhance(clip, prompt, max_length, sampling_mode, image,
                                          thinking, use_default_template, system_prompt))
        if clip.get("type") == "ltx2":
            if audio is not None or video is not None:
                raise ValueError("Gemma3 prompt generation accepts text and images, not audio/video")
            from .gemma3_prompt import execute
            return io.NodeOutput(*execute(clip, prompt, max_length, sampling_mode, image,
                                          use_default_template, system_prompt))
        if clip.get("type") != "qwen21-pe":
            raise ValueError("Connect a Qwen 2.1 Prompt Enhancer or LTX-2.3 Gemma3 CLIP, not the base Qwen3-VL encoder")
        if audio is not None or video is not None:
            raise ValueError("Qwen21 prompt enhancement accepts text and reference images, not audio/video")
        if image is not None and clip.get("pe_type") != "qwen21_pe_i2i":
            raise ValueError("Reference images require the I2I prompt enhancer")
        with _LOCK:
            from . import qwen21_prompt_session as session
            try:
                model_path = ensure_pe_model(clip)
                python = ensure_python()
            except BaseException:
                session.release()
                raise
            policy = getattr(sys.modules.get(__package__ + '.nodes'), 'MEMORY_CACHE_POLICY', {})
            keep_model_loaded = keep_model_loaded and policy.get('mode') != 'low_memory'
            if keep_model_loaded:
                session.install_unload_hook(comfy.model_management)
                session.unload_for_generation(comfy.model_management)
            else:
                session.release()
                comfy.model_management.unload_all_models()
            logs = Path(folder_paths.get_user_directory()) / "SDMLX/logs"
            logs.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="sdmlx-qwen21-pe-") as tmp:
                root = Path(tmp)
                image_count = 0
                image_data = None
                if image is not None:
                    import numpy as np
                    pixels, grids = prepare_reference_images(image)
                    image_count = len(grids)
                    image_data = str(root / "reference.npz")
                    np.savez(image_data, pixel_values=pixels, image_grid_thw=grids)
                formatted = format_prompt(prompt, system_prompt, thinking, image_count, use_default_template)
                request = {"model_path": str(model_path), "prompt": formatted, "image_data": image_data,
                           "max_tokens": max_length, "sampling": sampling_mode}
                (root / "request.json").write_text(json.dumps(request))
                if keep_model_loaded:
                    key = session.session_key(model_path, python, clip['pe_type'])
                    result = session.SESSION.run(python, root, key, logs/'qwen21-prompt.log',
                        comfy.model_management.throw_exception_if_processing_interrupted)
                else:
                    run_process([str(python), str(Path(__file__).with_name("qwen21_prompt_worker.py")), str(root)],
                                logs / "qwen21-prompt.log")
                    result = json.loads((root / "result.json").read_text())
                return io.NodeOutput(*split_thinking(result["text"], prompt))
