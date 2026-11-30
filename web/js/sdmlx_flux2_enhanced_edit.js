import { app } from "../../../scripts/app.js";

const NODE_NAME = "SDMLXFlux2KleinEnhancedEditSampler";
const MAX_REFERENCE_SLOTS = 8;

function referenceImageName(index) {
  return `reference_image_${index}`;
}

function subjectMaskName(index) {
  return `subject_mask_${index}`;
}

function imageLabel(index) {
  return `image ${index}`;
}

function maskLabel(index) {
  return `mask ${index}`;
}

function dynamicKind(name) {
  if (/^reference_image_[1-8]$/.test(String(name))) return "image";
  if (/^subject_mask_[1-8]$/.test(String(name))) return "mask";
  return null;
}

function dynamicIndex(name) {
  const match = String(name ?? "").match(/_(\d+)$/);
  return match ? Number.parseInt(match[1], 10) : 0;
}

function inputByName(node, name) {
  return node.inputs?.find((input) => input.name === name);
}

function widgetByName(node, name) {
  return node.widgets?.find((widget) => widget.name === name);
}

function inputIndexByName(node, name) {
  return node.inputs?.findIndex((input) => input.name === name) ?? -1;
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
  widget.options = widget.options || {};
  widget.options.disabled = disabled || widget.sdmlxOriginalOptionsDisabled;
  widget.tooltip = disabled ? tooltip : widget.sdmlxOriginalTooltip;
  if (widget.inputEl) {
    widget.inputEl.disabled = disabled;
    widget.inputEl.readOnly = disabled;
  }
}

function updatePresetWidget(node) {
  const advancedConnected = inputConnected(inputByName(node, "enhancer_advanced"));
  setWidgetDisabled(
    widgetByName(node, "enhance_preset"),
    advancedConnected,
    "Controlled by FLUX.2 Klein Enhancer Advanced input"
  );
}

function labelInput(input, label) {
  if (!input) return;
  input.label = label;
  input.localized_name = label;
}

function labelDynamicInputs(node) {
  for (const input of node.inputs ?? []) {
    const index = dynamicIndex(input.name);
    if (!index) continue;
    if (dynamicKind(input.name) === "image") labelInput(input, imageLabel(index));
    if (dynamicKind(input.name) === "mask") labelInput(input, maskLabel(index));
  }
}

function pairConnected(node, index) {
  return (
    inputConnected(inputByName(node, referenceImageName(index))) ||
    inputConnected(inputByName(node, subjectMaskName(index)))
  );
}

function highestConnectedPair(node) {
  let highest = 0;
  for (let index = 1; index <= MAX_REFERENCE_SLOTS; index++) {
    if (pairConnected(node, index)) highest = index;
  }
  return highest;
}

function desiredPairCount(node) {
  const highest = highestConnectedPair(node);
  return Math.min(MAX_REFERENCE_SLOTS, Math.max(1, highest + 1));
}

function ensureInput(node, name, type, label) {
  let input = inputByName(node, name);
  if (!input) {
    node.addInput(name, type, { label });
    input = inputByName(node, name);
  }
  if (input) {
    input.type = type;
    labelInput(input, label);
  }
  return input;
}

function removeInputIfSafe(node, name) {
  const index = inputIndexByName(node, name);
  if (index < 0) return;
  const input = node.inputs[index];
  if (inputConnected(input)) return;
  node.removeInput(index);
}

function replaceInputOrder(node, nextInputs) {
  const previous = [...node.inputs];
  if (previous.every((input, index) => input === nextInputs[index])) return;
  if (!node.graph) {
    node.inputs = nextInputs;
    return;
  }

  // Capture BEFORE touching inputs: Nodes2 input.link is a store-backed getter
  // indexed by the slot's current position, not a link owned by the slot object.
  const links = node.graph?.links;
  const moves = previous.flatMap((input, oldSlot) => {
    const newSlot = nextInputs.indexOf(input);
    const link = node.getInputLink
      ? node.getInputLink(oldSlot)
      : links?.get?.(input.link) ?? links?.[input.link];
    return link && oldSlot !== newSlot ? [{ link, oldSlot, newSlot }] : [];
  });
  const floating = [...(node.graph?.floatingLinks?.values?.() ?? [])]
    .filter(link => link.target_id === node.id && link.target_slot >= 0)
    .map(link => ({ link, oldSlot: link.target_slot,
      newSlot: nextInputs.indexOf(previous[link.target_slot]) }))
    .filter(move => move.newSlot >= 0 && move.newSlot !== move.oldSlot);
  const detach = () => {
    for (const { link } of moves) {
      if (links.delete) links.delete(link.id);
      else delete links[link.id];
    }
  };
  const attach = () => {
    for (const { link } of moves) {
      if (links.set) links.set(link.id, link);
      else links[link.id] = link;
      if ((links.get?.(link.id) ?? links[link.id]) !== link) {
        throw new Error("SDMLX Enhanced Edit: input link reindex failed");
      }
    }
  };
  // The public graph link map unregisters/registers topology. Vacate all moving
  // endpoints first: sequential target_slot assignments collide on permutations.
  // Keep the SAME links, IDs, subgraph origins and reroute parents. No disconnect
  // callbacks, new connections, temporary slots or private frontend-store API.
  try {
    detach();
    node.inputs = nextInputs;
    for (const { link, newSlot } of moves) link.target_slot = newSlot;
    attach();
    for (const { link, newSlot } of floating) link.target_slot = newSlot;
  } catch (error) {
    detach();
    node.inputs = previous;
    for (const { link, oldSlot } of moves) link.target_slot = oldSlot;
    attach();
    for (const { link, oldSlot } of floating) link.target_slot = oldSlot;
    throw error;
  }
}

function reorderReferenceInputs(node) {
  if (!node.inputs?.length) return;
  const base = [];
  const images = [];
  const masks = [];

  for (const input of node.inputs) {
    const kind = dynamicKind(input.name);
    if (kind === "image") images.push(input);
    else if (kind === "mask") masks.push(input);
    else base.push(input);
  }

  images.sort((a, b) => dynamicIndex(a.name) - dynamicIndex(b.name));
  masks.sort((a, b) => dynamicIndex(a.name) - dynamicIndex(b.name));
  replaceInputOrder(node, [...base, ...images, ...masks]);
}

function resizeForInputs(node) {
  if (typeof node.computeSize !== "function") return;
  const computed = node.computeSize();
  if (!computed || !node.size) return;
  const width = Math.max(node.size[0] ?? 0, computed[0] ?? 0);
  const height = computed[1] ?? node.size[1] ?? 0;
  if (typeof node.setSize === "function") {
    node.setSize([width, height]);
  } else {
    node.size = [width, height];
  }
}

function stabilizeReferenceInputs(node) {
  if (!node.inputs || node.sdmlxFlux2EnhancedStabilizing) return;
  node.sdmlxFlux2EnhancedStabilizing = true;
  try {
    const desired = desiredPairCount(node);

    for (let index = 1; index <= desired; index++) {
      ensureInput(node, referenceImageName(index), "IMAGE", imageLabel(index));
      ensureInput(node, subjectMaskName(index), "MASK", maskLabel(index));
    }

    for (let index = MAX_REFERENCE_SLOTS; index > desired; index--) {
      removeInputIfSafe(node, referenceImageName(index));
      removeInputIfSafe(node, subjectMaskName(index));
    }

    labelDynamicInputs(node);
    reorderReferenceInputs(node);
    updatePresetWidget(node);
    resizeForInputs(node);
    node.setDirtyCanvas?.(true, true);
  } finally {
    node.sdmlxFlux2EnhancedStabilizing = false;
  }
}

app.registerExtension({
  name: "sdmlx.Flux2EnhancedEditInputs",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE_NAME) return;

    const configure = nodeType.prototype.configure;
    nodeType.prototype.configure = function (info, ...args) {
      if (Array.isArray(info?.inputs)) {
        // ComfyNode.configure merges serialized slots into constructor order.
        // multiClone serializes that clone synchronously, BEFORE our deferred
        // stabilization, then reuses the original boundary-link slot numbers.
        // Seed the merge with the saved order; don't resurrect omitted dynamic
        // pairs. New fixed/widget inputs may append without shifting saved slots.
        // During hydration graph links already refer to the SAVED indices, so
        // this is not a live permutation and must not reindex those links.
        const declared = new Map((this.inputs ?? []).map(input => [input.name, input]));
        const savedNames = new Set(info.inputs.map(input => input.name));
        this.inputs = [
          ...info.inputs.map(input => declared.get(input.name) ?? { ...input }),
          ...(this.inputs ?? []).filter(input =>
            !savedNames.has(input.name) && !dynamicKind(input.name)),
        ];
      }
      return configure?.call(this, info, ...args);
    };

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = onNodeCreated?.apply(this, arguments);
      setTimeout(() => stabilizeReferenceInputs(this), 0);
      return result;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const result = onConfigure?.apply(this, arguments);
      setTimeout(() => stabilizeReferenceInputs(this), 0);
      setTimeout(() => stabilizeReferenceInputs(this), 50);
      return result;
    };

    const onConnectionsChange = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function () {
      const result = onConnectionsChange?.apply(this, arguments);
      setTimeout(() => stabilizeReferenceInputs(this), 0);
      return result;
    };
  },
});
