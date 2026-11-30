import { app } from "../../../scripts/app.js";

const NODE_NAME = "SDMLXLTX2Sampler";
const MODEL_STANDARD = "model standard";
const DEV_CUSTOM = "dev custom";
const DISTILLED_CUSTOM = "distilled custom";
const DISTILLED_COMFY = "distilled comfy";
const MODES = ["distilled", "dev", "custom distilled", "custom dev"];
const LEGACY_MODES = [MODEL_STANDARD, DEV_CUSTOM, DISTILLED_CUSTOM, "standard", "custom"];
const PROFILE_LABELS = {
  "portrait conditioning (experimental)": "Portrait (SDMLX Sampler)",
  "character sheet": "Character Sheet (experimental)",
};
const DISTILLED_FIELDS = ["stage1_steps", "stage2_steps", "stage1_sampler", "stage2_sampler", "sigma_schedule", "stage1_distill_strength", "stage2_distill_strength"];
const DEV_DEFAULTS = {
  steps: 30,
  cfg_scale: 3.0,
  stg_scale: 1.0,
};

function widgetByName(node, name) {
  return node.widgets?.find((widget) => widget.name === name);
}

function stageWidgetVisibility(node, widget, row = false) {
  if (![...DISTILLED_FIELDS, ...Object.keys(DEV_DEFAULTS), "resolution_mode"].includes(widget?.name)) return undefined;
  // Match Nodes 2's options-first metadata and native visibility exceptions.
  const advanced = widget.options?.advanced ?? widget.advanced;
  if (!advanced) return undefined;
  const suppression = widget.visibility?.suppression;
  if (node.collapsed || suppression?.byExtension || widget.options?.hidden
    || (widget.hidden && !(row && suppression?.byConnection))) return false;
  // Nodes 2 hides a connected control, but its socket still occupies a row.
  if (row && suppression?.byConnection) return true;
  const slot = node.getSlotFromWidget?.(widget)
    ?? node.inputs?.find(input => input.widget?.name === widget.name);
  const linked = slot && typeof node.isInputConnected === "function"
    ? node.isInputConnected(node.inputs.indexOf(slot))
    : slot?.link != null || (slot?.links?.length ?? 0) > 0;
  const promoted = slot?.widgetId !== undefined;
  return !!(node.showAdvanced || linked || promoted
    || app.ui?.settings?.getSettingValue?.("Comfy.Node.AlwaysShowAdvancedWidgets"));
}

function installSamplerLayout(nodeType) {
  const proto = nodeType.prototype;
  if (proto.sdmlxLTX2LayoutHooked) return;
  const isWidgetVisible = proto.isWidgetVisible;
  const isWidgetRowVisible = proto.isWidgetRowVisible;
  const getLayoutWidgets = proto.getLayoutWidgets;
  const hasAdvancedWidgets = proto.hasAdvancedWidgets;
  // Canvas uses widget.advanced / surfaces.canvas, unlike options.advanced
  // on Nodes2. Our visibility bridge needs matching toggle admission too.
  proto.hasAdvancedWidgets = function () {
    return !!hasAdvancedWidgets?.call(this) || !!this.widgets?.some(widget =>
      stageWidgetVisibility(this, widget) !== undefined && !widget.sdmlxRecipeHidden
      && !widget.options?.hidden && !widget.visibility?.suppression?.byExtension);
  };
  // New frontends size rows separately from controls. Cover both APIs without
  // overwriting saved node.size or changing unrelated node prototypes.
  if (isWidgetVisible) proto.isWidgetVisible = function (widget) {
    return stageWidgetVisibility(this, widget) ?? isWidgetVisible.call(this, widget);
  };
  if (isWidgetRowVisible) proto.isWidgetRowVisible = function (widget) {
    return stageWidgetVisibility(this, widget, true) ?? isWidgetRowVisible.call(this, widget);
  };
  if (getLayoutWidgets) proto.getLayoutWidgets = function (...args) {
    const widgets = getLayoutWidgets.apply(this, args);
    if (this.collapsed) return widgets;
    return widgets.filter(widget => stageWidgetVisibility(this, widget, true) !== false);
  };
  proto.sdmlxLTX2LayoutHooked = true;
}

function setWidgetDisabled(widget, disabled, tooltip = "Disabled") {
  if (!widget) return;
  if (widget.sdmlxOriginalDisabled === undefined) {
    widget.sdmlxOriginalDisabled = Boolean(widget.disabled);
    widget.sdmlxOriginalOptionsDisabled = Boolean(widget.options?.disabled);
    widget.sdmlxOriginalTooltip = widget.tooltip;
  }
  widget.disabled = disabled || widget.sdmlxOriginalDisabled;
  widget.options = widget.options || {};
  widget.options.disabled = disabled || widget.sdmlxOriginalOptionsDisabled;
  widget.tooltip = disabled ? tooltip : widget.sdmlxOriginalTooltip;
  if (widget.inputEl) {
    widget.inputEl.disabled = disabled;
    widget.inputEl.readOnly = disabled;
  }
}

function updateSamplerWidgets(node) {
  // Keep the serialized slot/API value for old workflows; never shift later
  // strengths/resolution fields or silently replace a saved linear schedule.
  hideRecipeWidget(widgetByName(node, "sigma_schedule"), true);
  const modeWidget = widgetByName(node, "sampling_mode");
  const custom = ["custom dev", "custom", DEV_CUSTOM].includes(modeWidget?.value);
  const stageCustom = ["custom distilled", "custom", DISTILLED_CUSTOM].includes(modeWidget?.value);
  const connected = name => node.inputs?.some(slot => slot.name === name && (slot.link != null || slot.links?.length));
  setWidgetDisabled(widgetByName(node, "resolution_mode"), ["dev", "custom dev", DEV_CUSTOM].includes(modeWidget?.value),
    "Pure Dev uses its full-resolution one-stage pipeline. Resolution applies to shared LTX2.3 Distilled sampling.");
  const tooltip =
    "custom dev uses steps/CFG/STG in the pure Dev one-stage pipeline. distilled and dev use fixed presets; custom distilled uses the stage controls at CFG1. A connected sigmas curve determines its own step count. Saved values are preserved.";

  for (const [name, standardValue] of Object.entries(DEV_DEFAULTS)) {
    const widget = widgetByName(node, name);
    setWidgetDisabled(widget, !custom || (name === "steps" && connected("sigmas")), tooltip);
  }
  for (const name of DISTILLED_FIELDS) {
    const inactiveStage2 = ["stage2_sampler", "stage2_distill_strength"].includes(name)
      && !connected("refine_sigmas") && Number(widgetByName(node, "stage2_steps")?.value) === 0;
    const externalSteps = (name === "stage1_steps" && connected("sigmas"))
      || (name === "stage2_steps" && connected("refine_sigmas"));
    setWidgetDisabled(widgetByName(node, name), !stageCustom || inactiveStage2 || externalSteps,
      "custom distilled uses these stage controls at CFG1. Unconnected curves use Comfy anchors; a connected SIGMAS input determines that stage's steps. Stage2=0 disables refinement. CFG++ uses negative conditioning; MSR retains NAG. -1 Distill strength uses the Loader. Saved legacy distilled custom preserves its old curves/preparation.");
  }
  node.setDirtyCanvas?.(true, true);
}

function stabilize(node) {
  const stage2 = widgetByName(node, "stage2_steps");
  if (stage2 && !stage2.sdmlxStage2Hooked) {
    const callback = stage2.callback;
    stage2.callback = function (...args) {
      const result = callback?.apply(this, args);
      updateSamplerWidgets(node);
      return result;
    };
    stage2.sdmlxStage2Hooked = true;
  }
  const modeWidget = widgetByName(node, "sampling_mode");
  const resolution = widgetByName(node, "resolution_mode");
  if (modeWidget) {
    const shortMode = ["standard", "custom"].includes(modeWidget.value);
    // Old short modes selected the unified Half path even with legacy stored.
    if (shortMode && resolution?.value === "legacy") resolution.value = "Half → Full";
    modeWidget.value = {standard: MODEL_STANDARD, [DISTILLED_COMFY]: "distilled"}[modeWidget.value] ?? modeWidget.value;
    modeWidget.options ??= {};
    // Old recipes remain available only while loaded. Selecting a new mode
    // leaves exactly the four public choices without rewriting old math.
    modeWidget.options.values = LEGACY_MODES.includes(modeWidget.value)
      ? [...MODES, modeWidget.value] : [...MODES];
    modeWidget.tooltip = LEGACY_MODES.includes(modeWidget.value)
      ? "Saved legacy mode: its original curves and routing are preserved. Choose distilled, dev, custom distilled or custom dev to adopt explicit controls. Legacy custom still selects its route from the loaded model."
      : "distilled: Comfy 8+3. dev: pure Dev defaults. custom distilled: free stage controls at CFG1. custom dev: free steps/CFG/STG. Dev plus a Distill adapter uses distilled/custom distilled.";
  }
  if (resolution) {
    resolution.options ??= {};
    resolution.options.values = resolution.value === "legacy"
      ? ["Half → Full", "Full", "legacy"] : ["Half → Full", "Full"];
  }
  if (resolution && !resolution.sdmlxResolutionHooked) {
    const callback = resolution.callback;
    resolution.callback = function (...args) {
      const result = callback?.apply(this, args);
      stabilize(node);
      return result;
    };
    resolution.sdmlxResolutionHooked = true;
  }
  if (modeWidget && !modeWidget.sdmlxLTX2SamplerHooked) {
    const originalCallback = modeWidget.callback;
    modeWidget.callback = function (...args) {
      const result = originalCallback?.apply(this, args);
      node.properties ??= {};
      node.properties.sdmlxLTXSamplerVersion = 3;
      setTimeout(() => stabilize(node), 0);
      return result;
    };
    modeWidget.sdmlxLTX2SamplerHooked = true;
  }
  if (modeWidget && ![...MODES, ...LEGACY_MODES].includes(modeWidget.value)) {
    modeWidget.value = "distilled";
  }
  updateSamplerWidgets(node);
}

function stabilizeReference(node, msr = false) {
  const profile = widgetByName(node, "profile");
  if (!msr && profile) {
    profile.value = PROFILE_LABELS[profile.value] ?? profile.value;
    profile.options = profile.options || {};
    profile.options.values = Object.values(PROFILE_LABELS);
  }
  const update = () => {
    const referenceOnly = ["portrait conditioning (experimental)", "Portrait (SDMLX Sampler)"].includes(profile?.value);
    for (const name of ["distillation_lora", "refine_seed", "spatial_upscaler"]) {
      const widget = widgetByName(node, name);
      if (!msr) {
        const sheet = ["character sheet", "Character Sheet (experimental)"].includes(profile?.value);
        hideRecipeWidget(widget, !sheet);
        for (const linked of widget?.linkedWidgets ?? []) hideRecipeWidget(linked, !sheet);
        if (name === "refine_seed") hideRecipeWidget(widgetByName(node, "control_after_generate"), !sheet);
      }
      setWidgetDisabled(widget, referenceOnly,
        "Reference-only mode: load the official Distill adapter in LoRA Loader; the LTX Sampler owns both stages.");
    }
    const projector = widgetByName(node, "identity_projector");
    const sheet = msr ? profile?.value !== "MSR + FaceID single person (experimental)" : ["character sheet", "Character Sheet (experimental)"].includes(profile?.value);
    const off = sheet || !projector?.value || projector.value === "None";
    setWidgetDisabled(widgetByName(node, "arcface_mode"), off, "Select an ArcFace projector for Portrait first.");
    setWidgetDisabled(widgetByName(node, "id_strength"), off || widgetByName(node, "arcface_mode")?.value === "disable",
      "ArcFace is disabled. None/disable preserves the original overlap-only conditioning.");
    node.setDirtyCanvas?.(true, true);
  };
  for (const widget of [profile, widgetByName(node, "identity_projector"), widgetByName(node, "arcface_mode")]) {
    if (!widget || widget.sdmlxFaceIDHooked) continue;
    const callback = widget.callback;
    widget.callback = function (...args) {
      const result = callback?.apply(this, args);
      if (!msr) update();
      setTimeout(update, 0);
      return result;
    };
    widget.sdmlxFaceIDHooked = true;
  }
  update();
}

function hideRecipeWidget(widget, hidden) {
  if (!widget) return;
  widget.sdmlxRecipeOriginal ??= {type: widget.type, hidden: widget.hidden,
    optionsHidden: widget.options?.hidden, computeSize: widget.computeSize};
  const original = widget.sdmlxRecipeOriginal;
  widget.options ??= {};
  widget.type = hidden ? "hidden" : original.type;
  widget.hidden = hidden ? true : original.hidden;
  widget.options.hidden = hidden ? true : original.optionsHidden;
  widget.computeSize = hidden ? () => [0, -4] : original.computeSize;
  if (widget.element) widget.element.hidden = hidden;
  widget.sdmlxRecipeHidden = hidden;
}

function installReferenceLayout(nodeType) {
  const proto = nodeType.prototype;
  if (proto.sdmlxFaceIDLayoutHooked) return;
  const visible = proto.isWidgetVisible, rowVisible = proto.isWidgetRowVisible,
    layout = proto.getLayoutWidgets;
  if (visible) proto.isWidgetVisible = function(widget) {
    return widget.sdmlxRecipeHidden ? false : visible.call(this, widget);
  };
  // Frontend 1.55 sizes rows separately; an existing visibility object can
  // still describe a hidden recipe field as shown. Match our control predicate.
  if (rowVisible) proto.isWidgetRowVisible = function(widget) {
    return widget.sdmlxRecipeHidden ? false : rowVisible.call(this, widget);
  };
  if (layout) proto.getLayoutWidgets = function(...args) {
    return layout.apply(this, args).filter(widget => !widget.sdmlxRecipeHidden);
  };
  proto.sdmlxFaceIDLayoutHooked = true;
}

app.registerExtension({
  name: "sdmlx.LTX2SamplerMode",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    const msr = nodeData.name === "SDMLXLTX2MSRReferenceLab";
    const reference = ["SDMLXLTX2BestFaceIDReferenceLab", "SDMLXLTX2FaceIDConditioning"].includes(nodeData.name) || msr;
    if (nodeData.name !== NODE_NAME && !reference) return;
    if (!reference) installSamplerLayout(nodeType);
    else if (!msr) installReferenceLayout(nodeType);
    const refresh = reference ? (node) => stabilizeReference(node, msr) : stabilize;

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = onNodeCreated?.apply(this, arguments);
      if (!reference && widgetByName(this, "resolution_mode")) {
        widgetByName(this, "resolution_mode").value = "Half → Full";
        widgetByName(this, "sampling_mode").value = "distilled";
      }
      if (!reference) {
        this.properties ??= {};
        this.properties.sdmlxLTXSamplerVersion = 3;
      }
      this.serialize_widgets = true;
      // The load postpass computes max(saved size, minimum) before timers run.
      // Establish reference visibility now; keep the deferred DOM refresh too.
      if (reference && !msr) refresh(this);
      setTimeout(() => refresh(this), 0);
      return result;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function (info) {
      const result = onConfigure?.apply(this, arguments);
      if (reference && !msr && Array.isArray(info?.widgets_values)) {
        const profile = widgetByName(this, "profile");
        const previous = info.widgets_values[this.widgets?.indexOf(profile)];
        // Never replace a retired saved recipe with the new default silently.
        if (profile && ["portrait", "portrait two-stage (experimental)", "Legacy: Full Resolution", "Legacy: Half → Full"].includes(previous)) {
          profile.value = previous;
          profile.tooltip = "Removed Legacy FaceID recipe. Select Portrait (SDMLX Sampler) and choose the resolution in the sampler.";
        }
      }
      if (!reference && Array.isArray(info?.widgets_values)) {
        const mode = widgetByName(this, "sampling_mode");
        if (!info.properties?.sdmlxLTXSamplerVersion && mode?.value === "custom") {
          mode.value = DISTILLED_CUSTOM;
        }
        const resolution = widgetByName(this, "resolution_mode");
        // Appended field: old serialized graphs have no value here. Restore
        // legacy routing after onNodeCreated's new-node defaults, never infer
        // a new recipe merely from loading an old workflow.
        const index = this.widgets?.indexOf(resolution);
        if (resolution && info.widgets_values.length <= index) resolution.value = "legacy";
      }
      this.serialize_widgets = true;
      if (!reference || !msr) refresh(this);
      setTimeout(() => refresh(this), 50);
      return result;
    };
    if (!reference) {
      const onConnectionsChange = nodeType.prototype.onConnectionsChange;
      nodeType.prototype.onConnectionsChange = function (...args) {
        const result = onConnectionsChange?.apply(this, args);
        setTimeout(() => updateSamplerWidgets(this), 0);
        return result;
      };
    }
  },
});
