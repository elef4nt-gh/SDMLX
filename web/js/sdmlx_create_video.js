import { app } from "../../../scripts/app.js";

function advancedVisibility(node, widget, row = false) {
  if (!(widget.options?.advanced ?? widget.advanced)) return undefined;
  const suppression = widget.visibility?.suppression;
  if (node.collapsed || suppression?.byExtension || widget.options?.hidden
    || (widget.hidden && !(row && suppression?.byConnection))) return false;
  if (row && suppression?.byConnection) return true;
  const slot = node.getSlotFromWidget?.(widget)
    ?? node.inputs?.find(input => input.widget?.name === widget.name);
  const linked = slot && typeof node.isInputConnected === "function"
    ? node.isInputConnected(node.inputs.indexOf(slot))
    : slot?.link != null || (slot?.links?.length ?? 0) > 0;
  return !!(node.showAdvanced || linked || slot?.widgetId !== undefined
    || app.ui?.settings?.getSettingValue?.("Comfy.Node.AlwaysShowAdvancedWidgets"));
}

function installLayout(nodeType) {
  const proto = nodeType.prototype;
  if (proto.sdmlxVideoLayoutHooked) return;
  const visibility = proto.isWidgetVisible, layout = proto.getLayoutWidgets;
  const rowVisibility = proto.isWidgetRowVisible;
  const hasAdvancedWidgets = proto.hasAdvancedWidgets;
  proto.hasAdvancedWidgets = function () {
    return !!hasAdvancedWidgets?.call(this) || !!this.widgets?.some(widget =>
      (widget.options?.advanced ?? widget.advanced) && !widget.options?.hidden
      && !widget.visibility?.suppression?.byExtension);
  };
  if (visibility) proto.isWidgetVisible = function (widget) {
    return advancedVisibility(this, widget) ?? visibility.call(this, widget);
  };
  if (rowVisibility) proto.isWidgetRowVisible = function (widget) {
    return advancedVisibility(this, widget, true) ?? rowVisibility.call(this, widget);
  };
  if (layout) proto.getLayoutWidgets = function (...args) {
    const widgets = layout.apply(this, args);
    return this.collapsed ? widgets : widgets.filter(w => advancedVisibility(this, w, true) !== false);
  };
  proto.sdmlxVideoLayoutHooked = true;
}

function update(node) {
  const active = node.widgets?.find(w => w.name === "upscale_enabled")?.value === true;
  const model = node.widgets?.find(w => w.name === "upscale_model_name")?.value;
  const selected = model != null && model !== "None";
  for (const name of ["upscale_by", "upscale_method"]) {
    const widget = node.widgets?.find(w => w.name === name);
    if (!widget) continue;
    widget.disabled = !active || selected;
    widget.options ??= {};
    widget.options.disabled = widget.disabled;
    if (widget.inputEl) widget.inputEl.disabled = widget.disabled;
  }
  node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "sdmlx.CreateVideo",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "SDMLXCreateVideo") return;
    installLayout(nodeType);
    for (const hook of ["onNodeCreated", "onConfigure", "onConnectionsChange"]) {
      const original = nodeType.prototype[hook];
      nodeType.prototype[hook] = function (...args) {
        const result = original?.apply(this, args);
        for (const name of ["upscale_enabled", "upscale_model_name"]) {
          const toggle = this.widgets?.find(w => w.name === name);
          if (toggle && !toggle.sdmlxVideoHooked) {
            const callback = toggle.callback;
            toggle.callback = (...values) => {
              const value = callback?.apply(toggle, values);
              update(this);
              return value;
            };
            toggle.sdmlxVideoHooked = true;
          }
        }
        setTimeout(() => update(this), 0);
        return result;
      };
    }
  },
});
