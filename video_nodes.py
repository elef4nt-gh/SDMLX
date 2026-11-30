"""Family-independent video composition using the installed Comfy contracts."""

from copy import deepcopy
from pathlib import Path

_UNCONNECTED = object()


class SDMLXCreateVideo:
    CATEGORY = "SDMLX/Image"
    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("VIDEO",)
    FUNCTION = "create"
    DESCRIPTION = (
        "Comfy Create Video with optional audio and spatial upscaling. "
        "Select an installed upscale model under Advanced; None uses upscale_by. "
        "Model upscaling uses Comfy/PyTorch, not MLX. Connect VIDEO to Save Video."
    )

    @classmethod
    def INPUT_TYPES(cls):
        from comfy_extras.nodes_video import CreateVideo
        from nodes import ImageScaleBy
        import folder_paths

        # Keep all native inputs/defaults (including newer HDR/codec options).
        inputs = deepcopy(CreateVideo.INPUT_TYPES())
        # Native sockets stay sockets; only the three everyday widgets stay open.
        for group in ("required", "optional"):
            for name, spec in inputs.get(group, {}).items():
                if name not in ("images", "audio", "fps"):
                    inputs[group][name] = (spec[0], {**spec[1], "advanced": True})
        inputs.setdefault("required", {}).update({
            "audio_enabled": ("BOOLEAN", {"default": True, "label_on": "on", "label_off": "off",
                "tooltip": "Include connected audio. Off omits the track; it does not disable audio generation inside a sampler."}),
            "upscale_enabled": ("BOOLEAN", {"default": False, "label_on": "on", "label_off": "off"}),
            "upscale_by": ("FLOAT", {"default": 2.0, "min": 0.01, "max": 8.0, "step": 0.01, "advanced": True,
                "tooltip": "Used only when Upscale is on and upscale model is None."}),
            "upscale_method": (list(ImageScaleBy.upscale_methods), {"default": "lanczos", "advanced": True,
                "tooltip": "Used only without an upscale model."}),
        })
        optional = inputs.setdefault("optional", {})
        audio_type, audio_options = optional["audio"]
        optional["audio"] = (audio_type, {**audio_options, "lazy": True})
        # Append the new widget after existing native widgets for saved-value order.
        optional["upscale_model_name"] = (["None", *folder_paths.get_filename_list("upscale_models")],
            {"default": "None", "advanced": True,
             "tooltip": "Installed Comfy upscale models. None uses upscale_by; a model uses its native scale. Not loaded when Upscale is off."})
        return inputs

    def check_lazy_status(self, audio_enabled=True, audio=_UNCONNECTED, **kwargs):
        needed = []
        # None means connected but not evaluated; omitted inputs use the sentinel.
        if audio_enabled and audio is None:
            needed.append("audio")
        return needed

    def _load_upscaler(self, name):
        import folder_paths
        from comfy_extras.nodes_upscale_model import UpscaleModelLoader

        path = Path(folder_paths.get_full_path_or_raise("upscale_models", name))
        stat = path.stat()
        key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if getattr(self, "_upscaler_key", None) != key:
            # One entry per node, never a global resident-model collection.
            # Comfy still owns its patcher/device/offload policy.
            self._upscaler = None
            self._upscaler_key = None
            model = UpscaleModelLoader.execute(name)[0]
            self._upscaler = model
            self._upscaler_key = key
        return self._upscaler

    def create(self, images, fps, audio_enabled=True, upscale_enabled=False,
               upscale_by=2.0, upscale_method="lanczos", audio=None,
               upscale_model_name="None", **video_options):
        from comfy_extras.nodes_video import CreateVideo

        if upscale_enabled:
            if upscale_model_name != "None":
                from comfy_extras.nodes_upscale_model import ImageUpscaleWithModel
                upscale_model = self._load_upscaler(upscale_model_name)
                images = ImageUpscaleWithModel.execute(upscale_model, images)[0]
            else:
                from nodes import ImageScaleBy
                images = ImageScaleBy().upscale(images, upscale_method, upscale_by)[0]
        return (CreateVideo.execute(images=images, fps=fps,
                    audio=audio if audio_enabled else None, **video_options)[0],)


NODE_CLASS_MAPPINGS = {"SDMLXCreateVideo": SDMLXCreateVideo}
NODE_DISPLAY_NAME_MAPPINGS = {"SDMLXCreateVideo": "🍏 SDMLX Create Video"}
