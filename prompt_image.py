"""Read saved text from Comfy image metadata. Never load or execute the graph."""
import json
import re

from PIL import Image

from .png_prompt import POSITIVE_PROMPT_KEY


SLOTS = {"SDMLX_LoadPrompt": ("prompt", 10), "SDMLX_PromptSlotSwitcher": ("slot", 5)}
ENCODERS = {
    "CLIPTextEncode": ("text",), "SDMLX_CLIPTextEncode": ("text",),
    "CLIPTextEncodeSDXL": ("width", "height", "crop_w", "crop_h", "target_width", "target_height", "text_g", "text_l"),
    "CLIPTextEncodeSDXLRefiner": ("ascore", "width", "height", "text"),
    "SDMLX_CLIPTextEncodeFlux": ("clip_l", "t5xxl", "guidance"),
    "SDMLXMSRPrompt": ("global_prompt", "local_prompt"),
    "CLIPTextEncodeFlux": ("clip_l", "t5xxl", "guidance"),
    "CLIPTextEncodeSD3": ("clip_l", "clip_g", "t5xxl", "empty_padding"),
}
TEXT_FIELDS = ("text", "text_g", "text_l", "clip_l", "clip_g", "t5xxl")
PROMPT_FIELDS = ("positive", "negative", "positive_prompt", "negative_prompt", "global_prompt", "local_prompt", "prompt")
PRIMITIVES = {"PrimitiveNode", "PrimitiveString", "PrimitiveStringMultiline", "String Literal"}


SWITCH_FIELDS = {"ComfySwitchNode": "switch", "Switch any [Crystools]": "boolean",
                 "Switch string [Crystools]": "boolean", "Switch conditioning [Crystools]": "boolean"}
PAIRED_CONDITIONING = {"ControlNetApplyAdvanced", "InpaintModelConditioning"}


def _workflow_graph(workflow):
    """Map saved widget values and connected inputs, including older LiteGraph workflows."""
    links = {}
    for link in workflow.get("links", []) or []:
        if isinstance(link, list) and len(link) >= 3:
            links[link[0]] = [str(link[1]), link[2]]
        elif isinstance(link, dict) and "id" in link and "origin_id" in link:
            links[link["id"]] = [str(link["origin_id"]), link.get("origin_slot", 0)]
    graph = {}
    for node in workflow.get("nodes", []) or []:
        if not isinstance(node, dict) or node.get("mode") in (2, 4):
            continue
        kind = node.get("type", "")
        pins = [p for p in node.get("inputs", []) or [] if isinstance(p, dict)]
        names = [p["name"] for p in pins if p.get("widget") and "name" in p]
        if kind in SLOTS:
            selector, count = SLOTS[kind]
            names = [selector, *(f"prompt_{i}" for i in range(1, count+1))]
        elif kind in ENCODERS:
            names = ENCODERS[kind]
        elif kind in PRIMITIVES:
            names = ("value",)
        elif kind in SWITCH_FIELDS:
            names = (SWITCH_FIELDS[kind],)
        elif kind == "SaveText":
            names = ("filename_prefix", "format")
        values = node.get("widgets_values", [])
        inputs = dict(zip(names, values)) if isinstance(values, list) else dict(values or {})
        named = node.get("widgets_values_named")
        if isinstance(named, dict):
            inputs.update(named)
        for pin in pins:
            if pin.get("link") is not None:
                inputs[pin["name"]] = links.get(pin["link"])  # An unresolved wire supersedes stale widget text.
        graph[str(node.get("id"))] = {"class_type":kind, "inputs":inputs, "_meta":{"title":node.get("title") or kind}}
    return graph


def _link(value):
    if (isinstance(value, list) and len(value) == 2 and
            isinstance(value[0], (str, int)) and isinstance(value[1], int)):
        return str(value[0]), value[1]
    return None


def _selected_slot(node):
    selector, count = SLOTS[node["class_type"]]
    slot = str(node["inputs"].get(selector, ""))
    return node["inputs"].get("prompt_"+slot) if slot in map(str,range(1,count+1)) else None


def _switch_input(node, nodes):
    flag = node["inputs"].get(SWITCH_FIELDS[node["class_type"]])
    visited = set()
    while (edge := _link(flag)) and edge not in visited and edge[1] == 0:
        visited.add(edge)
        source = nodes.get(edge[0], {})
        if source.get("class_type") in ("PrimitiveBoolean", "PrimitiveNode"):
            flag = source["inputs"].get("value")
        elif source.get("class_type") == "Reroute":
            flag = next(iter(source["inputs"].values()), None)
        else:
            break
    if isinstance(flag, bool):
        return node["inputs"].get("on_true" if flag else "on_false")
    return None


def _writer_files(nodes, saved):
    # Only associate a dynamic SaveText result with its writer when the job
    # has one matching file and the graph has one writer for that file.
    writer_files = {}
    for file in saved:
        writers = []
        for key, node in nodes.items():
            inputs = node["inputs"]
            if node.get("class_type") != "SaveText" or inputs.get("format") != "txt":
                continue
            prefix = inputs.get("filename_prefix")
            if isinstance(prefix, str) and re.fullmatch(re.escape(prefix) + r"_[0-9]+\.txt", file["path"]):
                writers.append(key)
        if len(writers) == 1:
            writer_files.setdefault(writers[0], []).append(file)
    return writer_files


def matches_saved_image(node, image_path):
    prefix = node.get("inputs", {}).get("filename_prefix")
    return (node.get("class_type") == "SaveImage" and isinstance(prefix, str)
            and re.fullmatch(re.escape(prefix) + r"_[0-9]+_\.png", image_path) is not None)


def matches_embedded_output(stream, image_path):
    """Comfy's executed SaveImage node records the prefix used before a rename."""
    try:
        with Image.open(stream, formats=("PNG",)) as image:
            graph = json.loads(image.info.get("prompt", "{}"))
        return isinstance(graph, dict) and any(matches_saved_image(node, image_path)
                                               for node in graph.values() if isinstance(node, dict))
    except (ValueError, TypeError, AttributeError, OSError, RecursionError):
        return False
    finally:
        stream.seek(0)


def _conditioning_roles(nodes, image_path):
    # Exclude disconnected sampler branches if a saved image output is present.
    sinks = [k for k,n in nodes.items() if n.get("class_type") == "SaveImage"]
    if image_path and len(sinks) > 1:
        matching = [key for key in sinks if matches_saved_image(nodes[key], image_path)]
        sinks = matching or sinks

    def ancestors(sink):
        visited = set()
        todo = [sink]
        while todo:
            key = todo.pop()
            if key in visited or key not in nodes:
                continue
            visited.add(key)
            node = nodes[key]
            values = [_switch_input(node, nodes)] if node.get("class_type") in SWITCH_FIELDS else node["inputs"].values()
            todo.extend(edge[0] for v in values if (edge := _link(v)))
        return visited

    # When no unique image output can be identified, only promote shared paths.
    active = set.intersection(*(ancestors(key) for key in sinks)) if sinks else set(nodes)
    samplers = {key for key in active if any(name in nodes[key].get("class_type", "").lower()
                                              for name in ("sampler", "guider"))}
    if not samplers:
        samplers = {key for key in active if "positive" in nodes[key]["inputs"]
                    and nodes[key].get("class_type") not in PAIRED_CONDITIONING}
    roles = {}
    for key, node in nodes.items():
        kind = node.get("class_type", "")
        if key not in samplers:
            continue
        for field in ("positive", "negative"):
            pin = "conditioning" if kind == "BasicGuider" and field == "positive" else field
            todo = [_link(node["inputs"].get(pin))]
            visited = set()
            while todo:
                edge = todo.pop()
                if not edge or edge in visited or edge[0] not in nodes:
                    continue
                visited.add(edge)
                source, port = edge
                upstream = nodes[source]
                inputs, cls = upstream["inputs"], upstream.get("class_type", "")
                if cls in PAIRED_CONDITIONING:
                    if port in (0, 1):
                        todo.append(_link(inputs.get(("positive", "negative")[port])))
                elif cls in SWITCH_FIELDS:
                    todo.append(_link(_switch_input(upstream, nodes)))
                elif cls == "Reroute":
                    todo.extend(_link(v) for v in inputs.values())
                elif cls != "ConditioningZeroOut":
                    if field not in roles.setdefault(source, []):
                        roles[source].append(field)
                    todo.extend(_link(v) for k,v in inputs.items() if k.startswith("conditioning"))
    return samplers, roles


def _choices(graph, saved, image_path):
    nodes = {str(k):v for k,v in graph.items() if isinstance(v,dict) and isinstance(v.get("inputs"),dict)}

    writer_files = _writer_files(nodes, saved)
    saved_edges = {}
    for key, files in writer_files.items():
        edge = _link(nodes[key]["inputs"].get("text"))
        if edge and len(files) == 1:
            saved_edges.setdefault(edge, set()).add(files[0]["text"])

    def literal(value):
        seen = set()
        while (edge := _link(value)) and edge not in seen:
            seen.add(edge)
            captured = saved_edges.get(edge)
            if captured and len(captured) == 1:
                return next(iter(captured))
            key, port = edge
            node = nodes.get(key, {})
            kind = node.get("class_type")
            if port != 0:
                return None
            if kind in SLOTS:
                value = _selected_slot(node)
            elif kind in PRIMITIVES:
                value = node["inputs"].get("value", node["inputs"].get("text"))
            elif kind == "Reroute":
                value = next(iter(node["inputs"].values()), None)
            elif kind in SWITCH_FIELDS:
                value = _switch_input(node, nodes)
            elif kind == "SaveText":
                files = writer_files.get(key, [])
                value = files[0]["text"] if len(files) == 1 else node["inputs"].get("text")
            else:
                return None
        return value if isinstance(value, str) and value.strip() else None

    samplers, roles = _conditioning_roles(nodes, image_path)
    choices = []
    positive = []
    def add(key, field, value):
        text = literal(value)
        if text is None:
            return
        node = nodes[key]
        title = (node.get("_meta") or {}).get("title") or node.get("class_type") or key
        labels = list(roles.get(key, []))
        if not labels or field not in ("text", "prompt", *labels):
            labels.append(field)
        label = " / ".join(labels)
        is_positive = ("positive" in roles.get(key, ()) and field not in ("negative", "negative_prompt"))
        if key in samplers and field in ("positive", "positive_prompt"):
            is_positive = True
        if is_positive:
            sidecar = next((f for f in saved if f["text"] == text), None)
            if sidecar:
                label = "Positive · " + sidecar["label"]
            else:
                polarity = " / ".join(["Positive", *(part for part in labels if part != "positive")])
                label = f"{polarity} · {title} (#{key})"
            positive.append({"label":label, "text":text})
        else:
            choices.append({"label":f"{label} · {title} (#{key})", "text":text})

    for key,node in nodes.items():
        kind = node.get("class_type","")
        if kind in SLOTS or kind in PRIMITIVES:
            continue
        inputs = node["inputs"]
        fields = (*TEXT_FIELDS, *PROMPT_FIELDS) if kind in ENCODERS or "textencode" in kind.lower() else PROMPT_FIELDS
        for field in fields:
            if field in inputs:
                add(key, field, inputs[field])
    for key,node in nodes.items():
        if node.get("class_type") in SLOTS:
            add(key, "selected slot", _selected_slot(node))
    return positive, choices


def _ranked(positive, saved, others):
    seen = set()
    choices = []
    for choice in [*positive, *saved, *others]:
        if choice["text"] not in seen:
            choices.append({"label": choice["label"], "text": choice["text"]})
            seen.add(choice["text"])
    return {"choices": choices}


def image_prompts(stream, saved=(), image_path=None):
    embedded = []
    with Image.open(stream, formats=("PNG", "WEBP", "JPEG")) as image:
        metadata = {k:image.info.get(k) for k in ("prompt","workflow")}
        if image.format == "PNG" and POSITIVE_PROMPT_KEY in image.info:
            try:
                text = json.loads(image.info[POSITIVE_PROMPT_KEY])
            except (TypeError, ValueError, RecursionError):
                text = None
            if isinstance(text, str):
                embedded.append({"label": "Positive · Embedded in PNG", "text": text})
        if image.format in ("WEBP","JPEG"):
            for value in image.getexif().values():
                if isinstance(value, bytes):
                    value = value.decode("utf-8",errors="replace")
                if isinstance(value, str):
                    key, _, data = value.partition(":")
                    if key in metadata:
                        metadata[key] = data
    for key in ("prompt","workflow"):
        try:
            graph = json.loads(metadata[key]) if metadata[key] else {}
            if not isinstance(graph, dict):
                continue
            positive, others = _choices(graph if key=="prompt" else _workflow_graph(graph), saved, image_path)
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
            continue
        if positive or others:
            return _ranked([*embedded, *positive], saved, others)
    return _ranked(embedded, saved, [])
