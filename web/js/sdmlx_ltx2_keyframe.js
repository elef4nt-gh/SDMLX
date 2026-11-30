import { app } from "../../../scripts/app.js";

const NODE_NAME = "SDMLXLTX2KeyframeConditioning";
const MAX_MIDDLE_SLOTS = 6;

function imageName(index) {
  return `image_${index}`;
}

function widgetByName(node, name) {
  return node.widgets?.find((widget) => widget.name === name);
}

function inputByName(node, name) {
  return node.inputs?.find((input) => input.name === name);
}

function inputIndexByName(node, name) {
  return node.inputs?.findIndex((input) => input.name === name) ?? -1;
}

function inputConnected(input) {
  return Boolean(input && (input.link != null || input.links?.length));
}

function dynamicIndex(name) {
  const match = String(name ?? "").match(/^image_([1-6])$/);
  return match ? Number.parseInt(match[1], 10) : 0;
}

function setWidgetVisible(widget, visible) {
  if (!widget) return;
  if (!widget.sdmlxKeyframeOriginal) {
    widget.sdmlxKeyframeOriginal = {
      type: widget.type,
      computeSize: widget.computeSize,
      disabled: widget.disabled,
      hidden: widget.hidden,
      optionsHidden: widget.options?.hidden,
    };
  }
  widget.options = widget.options || {};
  if (visible) {
    widget.type = widget.sdmlxKeyframeOriginal.type;
    widget.computeSize = widget.sdmlxKeyframeOriginal.computeSize;
    widget.disabled = widget.sdmlxKeyframeOriginal.disabled;
    widget.hidden = widget.sdmlxKeyframeOriginal.hidden;
    widget.options.hidden = widget.sdmlxKeyframeOriginal.optionsHidden;
  } else {
    widget.type = "hidden";
    widget.computeSize = () => [0, -4];
    widget.disabled = true;
    widget.hidden = true;
    widget.options.hidden = true;
    widget.serialize = true;
  }
}

function highestConnectedSlot(node) {
  let highest = 0;
  for (let index = 1; index <= MAX_MIDDLE_SLOTS; index++) {
    if (inputConnected(inputByName(node, imageName(index)))) highest = index;
  }
  return highest;
}

function desiredSlotCount(node) {
  return Math.min(MAX_MIDDLE_SLOTS, Math.max(1, highestConnectedSlot(node) + 1));
}

function ensureInput(node, index) {
  const name = imageName(index);
  let input = inputByName(node, name);
  if (!input) {
    node.addInput(name, "IMAGE", { label: `image ${index}` });
    input = inputByName(node, name);
  }
  if (input) {
    input.type = "IMAGE";
    input.label = `image ${index}`;
    input.localized_name = `image ${index}`;
  }
}

function removeInputIfSafe(node, index) {
  const inputIndex = inputIndexByName(node, imageName(index));
  if (inputIndex < 0) return;
  if (inputConnected(node.inputs[inputIndex])) return;
  node.removeInput(inputIndex);
}

function updateInputLinkSlots(node) {
  if (!node.graph?.links) return;
  for (let index = 0; index < (node.inputs?.length ?? 0); index++) {
    const linkId = node.inputs[index]?.link;
    if (linkId == null) continue;
    const link = node.graph.links[linkId];
    if (link) link.target_slot = index;
  }
}

function reorderInputs(node) {
  if (!node.inputs?.length) return;
  const fixed = [];
  const middle = [];
  for (const input of node.inputs) {
    if (dynamicIndex(input.name)) middle.push(input);
    else fixed.push(input);
  }
  middle.sort((a, b) => dynamicIndex(a.name) - dynamicIndex(b.name));
  node.inputs = [...fixed, ...middle];
  updateInputLinkSlots(node);
}

function resizeNode(node) {
  const computed = node.computeSize?.();
  if (!computed) return;
  const width = Math.max(node.size?.[0] ?? 0, computed[0] ?? 0, 250);
  const height = Math.max(computed[1] ?? 0, 88);
  node.setSize?.([width, height]);
  node.setDirtyCanvas?.(true, true);
}

function stabilize(node) {
  if (!node.inputs || node.sdmlxKeyframeStabilizing) return;
  node.sdmlxKeyframeStabilizing = true;
  try {
    const desired = desiredSlotCount(node);
    for (let index = 1; index <= desired; index++) ensureInput(node, index);
    for (let index = MAX_MIDDLE_SLOTS; index > desired; index--) {
      removeInputIfSafe(node, index);
    }
    for (let index = 1; index <= MAX_MIDDLE_SLOTS; index++) {
      const visible = inputConnected(inputByName(node, imageName(index)));
      setWidgetVisible(widgetByName(node, `frame_index_${index}`), visible);
      setWidgetVisible(widgetByName(node, `strength_${index}`), visible);
    }
    reorderInputs(node);
    resizeNode(node);
  } finally {
    node.sdmlxKeyframeStabilizing = false;
  }
}

app.registerExtension({
  name: "sdmlx.LTX2KeyframeInputs",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE_NAME) return;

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
      setTimeout(() => stabilize(this), 0);
      setTimeout(() => stabilize(this), 50);
      return result;
    };

    const onConnectionsChange = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function () {
      const result = onConnectionsChange?.apply(this, arguments);
      setTimeout(() => stabilize(this), 0);
      return result;
    };
  },
});
