import { app } from "../../../scripts/app.js";

// Keep the third serialized value for older workflows/API clients, but it is
// not a control in the automatic loader (including Advanced and the panel).
function hideLegacySelector(node) {
  for (const widget of node.widgets ?? []) {
    if (widget.name !== "source_contract") continue;
    widget.options ??= {};
    widget.options.hidden = true;
    widget.options.advanced = false;
    widget.options.surfaces = { canvas: "never", vueNode: "never", panel: "never" };
    widget.advanced = false;
    widget.hidden = true;
    if (widget.visibility) {
      Object.assign(widget.visibility.surfaces, widget.options.surfaces);
      widget.visibility.suppression.byExtension = true;
    }
  }
  const checkpoint = node.widgets?.find(widget => widget.name === "ckpt_name");
  const source = node.widgets?.find(widget => widget.name === "source_contract");
  if (!checkpoint || !source) return;
  // A saved legacy override belongs to its saved checkpoint, not every future
  // selection. Loading the graph keeps it; choosing another checkpoint uses
  // auto, so an invisible Raw/Dev override cannot misclassify the new model.
  if (checkpoint.sdmlxAutoSourceBinding) {
    checkpoint.sdmlxAutoSourceBinding.selected = checkpoint.value;
    return;
  }
  const binding = { selected: checkpoint.value };
  checkpoint.sdmlxAutoSourceBinding = binding;
  const callback = checkpoint.callback;
  checkpoint.callback = function (value, ...args) {
    if (value !== binding.selected) {
      source.value = "auto";
      binding.selected = value;
    }
    return callback?.call(this, value, ...args);
  };
}

app.registerExtension({
  name: "sdmlx.LoaderAuto",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "SDMLX_CheckpointLoader") return;
    const proto = nodeType.prototype;
    if (proto.sdmlxLoaderAutoHooked) return;
    for (const hook of ["onNodeCreated", "onConfigure"]) {
      const original = proto[hook];
      proto[hook] = function (...args) {
        const result = original?.apply(this, args);
        hideLegacySelector(this);
        return result;
      };
    }
    proto.sdmlxLoaderAutoHooked = true;
  },
});
