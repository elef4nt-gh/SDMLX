import { app } from "../../../scripts/app.js";

const NODE_NAMES = new Set(["SDMLX_KSampler", "SDMLX_InpaintDetailer", "SDMLX_HiresFix"]);
const SPEED_PRESET_NODES = new Set(["SDMLX_KSampler", "SDMLX_InpaintDetailer"]);
const hasSpeedPresets = node => SPEED_PRESET_NODES.has(node?.comfyClass || node?.type);
const QWEN21_SPEED_STEPS = {
  "Qwen Image 2.1 / Pruna v0.2 / 6-step": 6,
  "Qwen Image 2.1 / Pruna v0.2 upsampled / 6-step": 6,
  "Qwen Image 2.1 / Qwen Turbo r128 / 8-step": 8,
};
const MOSS_DISTILL = "MOSS Image SFT / Lvladikov Distill (4-step)";

function selectSpeedPatch(node, selection) {
  const steps = QWEN21_SPEED_STEPS[selection];
  node.properties = node.properties || {};
  const key = "sdmlx_qwen21_before_speed_patch";
  if (node.properties[key]) {
    for (const [name, value] of Object.entries(node.properties[key])) {
      const widget = widgetByName(node, name);
      if (widget && value !== undefined) widget.value = value;
    }
    delete node.properties[key];
  }
  const preset = selection === MOSS_DISTILL
    ? { steps: 4, cfg: 1, sampler_name: "euler", scheduler: "MOSSImageScheduler", patch_strength: 1 }
    : steps && { steps, cfg: 1, denoise: 1, patch_strength: 1 };
  if (preset) {
    node.properties[key] = Object.fromEntries(Object.keys(preset).map(name =>
      [name, widgetByName(node, name)?.value]));
    for (const [name, value] of Object.entries(preset)) {
      const widget = widgetByName(node, name);
      if (widget) widget.value = value;
    }
  }
  updateKSamplerWidgets(node);
}

function widgetByName(node, name) {
  if (node.sdmlxWidgetByName) return node.sdmlxWidgetByName(name);
  return node.widgets?.find((widget) => widget.name === name);
}

function inputByName(node, name) {
  if (node.sdmlxInputByName) return node.sdmlxInputByName(name);
  return node.inputs?.find((input) => input.name === name);
}

function inputConnected(input) {
  return Boolean(input && (input.link != null || input.links?.length));
}

function setWidgetDisabled(widget, disabled, tooltip = "Disabled") {
  if (!widget) return;
  if (widget.sdmlxOriginalDisabled === undefined) {
    widget.sdmlxOriginalDisabled = Boolean(widget.disabled);
    widget.sdmlxOriginalOptionsDisabled = Boolean(widget.options?.disabled);
    widget.sdmlxOriginalTooltip = widget.tooltip;
  }
  widget.disabled = disabled || widget.sdmlxOriginalDisabled;
  // Promoted inputs expose getter-only options backed by Comfy's widget store.
  if (!widget.options) widget.options = {};
  widget.options.disabled = disabled || widget.sdmlxOriginalOptionsDisabled;
  widget.tooltip = disabled ? tooltip : widget.sdmlxOriginalTooltip;
  if (widget.inputEl) {
    widget.inputEl.disabled = disabled;
    widget.inputEl.readOnly = disabled;
  }
}

// Comfy 1.53 promoted inputs own their values and callbacks (they no longer
// forward edits to the interior widget). Resolve actual boundary links, not
// labels: names may be renamed and several samplers may share one subgraph.
function promotedTargets(host, input, path = [], seen = new Set()) {
  if (!host.subgraph || seen.has(input)) return [];
  const visited = new Set(seen).add(input);
  return [...(input._subgraphSlot?.linkIds || [])].flatMap((id) => {
    const resolved = host.subgraph.getLink(id)?.resolve(host.subgraph);
    const node = resolved?.inputNode;
    const slot = resolved?.input;
    if (!node || !slot) return [];
    const nextPath = [...path, String(node.id)];
    if (node.isSubgraphNode?.()) return promotedTargets(node, slot, nextPath, visited);
    const widget = node.getWidgetFromSlot?.(slot);
    return [{ node, name: widget?.name || slot.widget?.name || slot.name, path: nextPath }];
  });
}

function promotedBindings(host, widgets) {
  return (host.inputs || []).flatMap((input) => {
    const widget = widgets.find((w) => input.widgetId
      ? w.widgetId === input.widgetId : w === input._widget);
    return promotedTargets(host, input).map((target) => ({ ...target, input, widget }));
  });
}

function samePath(left, right) {
  return left.length === right.length && left.every((id, i) => id === right[i]);
}

function effectiveField(host, widgets, path, name) {
  const binding = promotedBindings(host, widgets).find((entry) =>
    entry.name === name && samePath(entry.path, path));
  if (binding) return binding;
  const node = host.subgraph.getNodeById(path[0]);
  if (node?.isSubgraphNode?.() && path.length > 1) {
    return effectiveField(node, node.widgets || [], path.slice(1), name);
  }
  return { widget: node?.widgets?.find((w) => w.name === name),
    input: node?.inputs?.find((slot) => (slot.widget?.name || slot.name) === name) };
}

function promotedSamplerContext(host, widgets, target) {
  const key = JSON.stringify(target.path);
  // Keep restore snapshots on the owning instance, not the shared definition.
  // Do not create serialized properties merely by rendering/loading a graph.
  return {
    comfyClass: "SDMLX_KSampler",
    get properties() {
      const owned = host.properties?.sdmlx_qwen21_subgraph_presets?.[key];
      if (owned) return owned;
      // Promotion may occur after the user selected a fixed preset inside.
      // Inherit its restore snapshot by value on the first edit, never share it
      // across instances or create new saved properties just by reading.
      let current = host;
      for (let i = 0; i < target.path.length; i++) {
        current = current.subgraph?.getNodeById(target.path[i]);
        if (!current) break;
        const properties = current.isSubgraphNode?.()
          ? current.properties?.sdmlx_qwen21_subgraph_presets?.[JSON.stringify(target.path.slice(i + 1))]
          : current.properties;
        const saved = properties?.sdmlx_qwen21_before_speed_patch;
        if (saved) return { sdmlx_qwen21_before_speed_patch: { ...saved } };
      }
      return undefined;
    },
    set properties(value) {
      host.properties ||= {};
      host.properties.sdmlx_qwen21_subgraph_presets ||= {};
      host.properties.sdmlx_qwen21_subgraph_presets[key] = value;
    },
    sdmlxWidgetByName: (name) => effectiveField(host, widgets, target.path, name).widget,
    sdmlxInputByName: (name) => effectiveField(host, widgets, target.path, name).input,
    setDirtyCanvas: (...args) => host.setDirtyCanvas?.(...args),
  };
}

const promotedCallbacks = new WeakMap();

function stabilizePromotedSamplers(host, widgets) {
  const bindings = promotedBindings(host, widgets);
  for (const widget of widgets) {
    const hook = promotedCallbacks.get(widget);
    if (hook) hook.contexts = [];
  }
  for (const binding of bindings) {
    // Older promoted views already forward callbacks and share source values.
    // Only the new widgetId-owned boundary needs its own preset callback.
    if (!binding.input.widgetId || binding.name !== "speed_patch" || !binding.widget
      || !hasSpeedPresets(binding.node)) continue;
    const context = promotedSamplerContext(host, widgets, binding);
    const widget = binding.widget;
    const steps = widgetByName(context, "steps");
    const sourceSteps = widgetByName(binding.node, "steps");
    if (steps && steps !== sourceSteps && steps.sdmlxOriginalDisabled === undefined) {
      // A newly promoted row may have copied the current fixed-profile lock.
      // That is our temporary lock, not a pre-existing permanent disability.
      steps.sdmlxOriginalDisabled = sourceSteps?.sdmlxOriginalDisabled ?? false;
      steps.sdmlxOriginalOptionsDisabled = sourceSteps?.sdmlxOriginalOptionsDisabled ?? false;
      steps.sdmlxOriginalTooltip = sourceSteps?.sdmlxOriginalTooltip;
    }
    let hook = promotedCallbacks.get(widget);
    if (!hook) {
      const originalCallback = widget.callback;
      hook = { contexts: [] };
      widget.callback = function (value, ...args) {
        const result = originalCallback?.call(this, value, ...args);
        for (const target of hook.contexts) selectSpeedPatch(target, value);
        return result;
      };
      promotedCallbacks.set(widget, hook);
    }
    // A promoted field may feed more than one sampler. Refresh against live
    // links on every projection read; never keep removed/rewired targets.
    hook.contexts = bindings.filter((entry) => entry.widget === widget
      && entry.name === "speed_patch"
      && hasSpeedPresets(entry.node))
      .map((entry) => promotedSamplerContext(host, widgets, entry));
    updateKSamplerWidgets(context, false);
  }
}

function hookSubgraph(host) {
  if (!host.isSubgraphNode?.() || host.sdmlxSpeedSubgraphHooked) return;
  // Both Canvas and Nodes 2.0 obtain live promoted widgets via this getter.
  // Wrapping it also covers projections rebuilt on promotion/undo/reload;
  // setter interception or polling would wrongly treat restoration as an edit.
  let owner = host;
  let descriptor;
  while (owner && !(descriptor = Object.getOwnPropertyDescriptor(owner, "widgets"))) {
    owner = Object.getPrototypeOf(owner);
  }
  if (!descriptor?.get || descriptor.configurable === false) return;
  let reading = false;
  Object.defineProperty(host, "widgets", {
    ...descriptor,
    get() {
      const widgets = descriptor.get.call(this) || [];
      if (!reading) {
        reading = true;
        try { stabilizePromotedSamplers(this, widgets); }
        finally { reading = false; }
      }
      return widgets;
    },
  });
  host.sdmlxSpeedSubgraphHooked = true;
}

function updateKSamplerWidgets(node, redraw = true) {
  if (hasSpeedPresets(node)) {
    const selection = widgetByName(node, "speed_patch")?.value;
    const fixedProfile = Object.hasOwn(QWEN21_SPEED_STEPS, selection);
    const externalPatch = inputConnected(inputByName(node, "speed_patch_input"))
      || inputConnected(inputByName(node, "speed_patch"));
    setWidgetDisabled(widgetByName(node, "steps"), fixedProfile && !externalPatch,
      "Fixed Qwen Image 2.1 preset. Select None to restore editable steps.");
  }
  const advancedConnected = inputConnected(inputByName(node, "spectrum_acceleration_advanced"));
  setWidgetDisabled(
    widgetByName(node, "spectrum_acceleration"),
    advancedConnected,
    "Controlled by Spectrum Advanced input"
  );
  if (redraw) node.setDirtyCanvas?.(true, true);
}

function stabilize(node) {
  // Only react to user selection, not workflow loading: saved/API contracts
  // are validated by the backend and never silently rewritten on configure.
  const speedWidget = hasSpeedPresets(node) ? widgetByName(node, "speed_patch") : null;
  if (speedWidget && !speedWidget.sdmlxQwen21Hooked) {
    const originalCallback = speedWidget.callback;
    speedWidget.callback = function (value, ...args) {
      const result = originalCallback?.call(this, value, ...args);
      selectSpeedPatch(node, value);
      return result;
    };
    speedWidget.sdmlxQwen21Hooked = true;
    speedWidget.tooltip = "Qwen Image 2.1 presets use 8 steps for Qwen Turbo r128 and 6 steps for either Pruna v0.2 variant. Use CFG 1, an empty negative prompt and patch strength 1. Select None to restore your settings. Weights are loaded on first use.";
    speedWidget.tooltip += " MOSS SFT Distill starts at 4 steps, Euler/MOSSImageScheduler, CFG 1 and strength 1. Steps stay editable.";
  }
  const spectrumWidget = widgetByName(node, "spectrum_acceleration");
  if (spectrumWidget && !spectrumWidget.sdmlxSpectrumSamplerHooked) {
    const originalCallback = spectrumWidget.callback;
    spectrumWidget.callback = function (...args) {
      const result = originalCallback?.apply(this, args);
      setTimeout(() => updateKSamplerWidgets(node), 0);
      return result;
    };
    spectrumWidget.sdmlxSpectrumSamplerHooked = true;
  }
  updateKSamplerWidgets(node);
}

app.registerExtension({
  name: "sdmlx.SpectrumSwitch",
  nodeCreated(node) { hookSubgraph(node); },
  loadedGraphNode(node) { hookSubgraph(node); },
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!NODE_NAMES.has(nodeData.name)) return;

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = onNodeCreated?.apply(this, arguments);
      this.serialize_widgets = true;
      setTimeout(() => stabilize(this), 0);
      return result;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const result = onConfigure?.apply(this, arguments);
      this.serialize_widgets = true;
      setTimeout(() => stabilize(this), 50);
      return result;
    };

    const onConnectionsChange = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function () {
      const result = onConnectionsChange?.apply(this, arguments);
      setTimeout(() => updateKSamplerWidgets(this), 0);
      return result;
    };
  },
});
