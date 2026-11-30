import { withFileMenu, markCanvasFileMenu } from "./lib/selected_file.js";
import { fitWidgetText } from "./lib/path_label.js";
import { app } from "../../../scripts/app.js";

// Nodes 2 uses a Vue combobox, bypassing LiteGraph.ContextMenu (and rgthree).
// Retain the native widget/layout; bridge only Suite model-file selections.
const MARKER = "sdmlxModelMenu";
const FILE = /\.(?:safetensors|ckpt|pt|pth|bin|gguf|sdmlx|onnx)(?:$|\s|\])/i;
const NAMES = /^(?:ckpt_name|checkpoint|model_name|vae_name|clip_name\d*|text_encoder_name|control_net_name|lora_name|upscale_model|sdmlx_package)$/;

function valuesFor(widget, node) {
  try {
    const source = widget.options?.values;
    const values = typeof source === "function" ? source(widget, node) : source;
    return Array.isArray(values) && values.every(v => typeof v === "string") ? values : [];
  } catch { return []; }
}

// The image browser owns the image menu. Only its closed label shares this UI.
const PATH_FIELDS = /^(?:image|package_name|ipadapter_name|clip_vision_name|t5xxl_name|speed_lora)$/;
const canvasLabels = new WeakSet();

function usesPathLabel(node, widget) {
  return widget.options?.[MARKER] || (/^SDMLX/i.test(node.comfyClass ?? node.type ?? "")
    && (NAMES.test(widget.name) || PATH_FIELDS.test(widget.name) || FILE.test(widget.value)));
}

function prepareCanvasLabel(widget) {
  if (canvasLabels.has(widget) || typeof widget.drawTruncatingText !== "function") return;
  canvasLabels.add(widget);
  const nativeDraw = widget.drawTruncatingText;
  let lastTip, baseTip;
  widget.drawTruncatingText = function (options) {
    const { ctx, width, leftPadding = 5, rightPadding = 20 } = options;
    const value = this._displayValue;
    if (this.tooltip !== lastTip) baseTip = this.tooltip;
    const tip = [this.value, baseTip].filter(Boolean).join("\n");
    if (this.tooltip !== tip) this.tooltip = tip;
    lastTip = tip;
    if (!value || typeof value !== "string") return nativeDraw.call(this, options);

    // Respect LiteGraph's three label/value width policies. Give its normal
    // painter a display-only view; the real widget still owns the full value.
    const available = width - 4 * this.constructor.margin - leftPadding - rightPadding;
    const gap = this.constructor.labelValueGap;
    const label = this.displayName;
    const lw = ctx.measureText(label).width, vw = ctx.measureText(value).width;
    if (!(lw + gap + vw > available)) return nativeDraw.call(this, options);
    let budget = available;
    if (LiteGraph.truncateWidgetTextEvenly) budget = (available - gap) * vw / (lw + vw);
    else if (LiteGraph.truncateWidgetValuesFirst) budget -= lw + gap;
    const tail = fitWidgetText(ctx, value, budget);
    const name = fitWidgetText(ctx, label, available - gap - ctx.measureText(tail).width, false);
    const display = Object.create(this, {
      displayName: { value: name }, _displayValue: { value: tail },
    });
    nativeDraw.call(display, options);
  };
}

const REKA = '[data-testid="widget-select-default-trigger"]';
const PRIME = '[role="combobox"][data-pc-section="label"]';
// Image/asset pickers use FormDropdownInput, with an upload button beside it.
const ASSET = 'button:has(> span.truncate):has(> i[class*="chevron-down"])';
const TRIGGERS = [REKA, PRIME, ASSET].join(",");

// Some frontend versions keep custom combo metadata on the node definition.
const definitions = new Map();
function metadata(node, widget, key) {
  const type = node.comfyClass ?? node.type;
  const inputs = definitions.get(type)?.input;
  return widget.options?.[key] ?? inputs?.required?.[widget.name]?.[1]?.[key]
    ?? inputs?.optional?.[widget.name]?.[1]?.[key];
}

function linkedWidget(node, widget) {
  const slot = node.getSlotFromWidget?.(widget)
    ?? node.inputs?.find(input => input.widget?.name === widget.name);
  return slot && (slot.link != null || slot.links?.length);
}

function connectedFamily(start) {
  const visited = new Set();
  for (let node = start; node && !visited.has(node);) {
    visited.add(node);
    for (const widget of node.widgets ?? []) {
      const families = metadata(node, widget, "sdmlxPackageFamilies");
      if (families) return linkedWidget(node, widget) ? undefined : families[widget.value];
    }
    const inputs = node.inputs ?? [];
    const isReroute = node.type === "Reroute" && inputs.length === 1;
    const candidates = inputs.filter(input => input.type === "sdmlx_model");
    if (!isReroute && candidates.length !== 1) return;
    const index = isReroute ? 0 : inputs.indexOf(candidates[0]);
    node = node.getInputNode?.(index);
  }
}

const familyNames = {
  sdxl: "SDXL", qwen: "Qwen Image", qwen21: "Qwen Image 2.1", "moss-image": "MOSS Image",
  flux1: "FLUX.1", "flux2-klein": "FLUX.2 Klein", krea2: "Krea 2", ltx2: "LTX-2.3",
};

function patchMenu(node, widget, values, options, select) {
  const families = metadata(node, widget, "sdmlxPatchFamilies");
  const current = connectedFamily(node);
  const groups = new Map();
  const rows = [];
  for (const value of values) {
    const entry = { title: (widget.value === value ? "✓ " : "") + value, callback: () => select(value) };
    if (value === "None") rows.push(entry);
    else {
      const family = families[value] ?? "Other";
      if (!groups.has(family)) groups.set(family, []);
      groups.get(family).push(entry);
    }
  }
  if (current && groups.has(current)) {
    rows.push({ title: familyNames[current] ?? current, disabled: true }, ...groups.get(current));
    groups.delete(current);
  }
  for (const [family, entries] of groups) {
    rows.push({ title: familyNames[family] ?? family, has_submenu: true, submenu: { options: entries } });
  }
  return new LiteGraph.ContextMenu(rows, { ...options, autoopen: true });
}

const canvasPatches = new WeakSet();
function prepareCanvasPatch(widget) {
  if (canvasPatches.has(widget) || typeof widget.onClick !== "function") return;
  const original = widget.onClick;
  canvasPatches.add(widget);
  widget.onClick = function (context, ...args) {
    const { e, node } = context;
    const x = e.canvasX - node.pos[0];
    if (x < 40 || x > (this.width || node.size[0]) - 40 || !globalThis.LiteGraph?.ContextMenu) {
      return original.call(this, context, ...args);
    }
    openMenu({ node, widget: this, values: valuesFor(this, node) }, e);
  };
}

function decoratePathLabel(button) {
  const host = button.closest(".lg-node[data-node-id]");
  if (!host || host.closest('[data-ghost="true"]')) return;
  const id = host.getAttribute("data-node-id").split(":").pop();
  const node = app.canvas?.graph?.getNodeById?.(id);
  const field = button.matches(PRIME) ? button : button.querySelector(":scope > span");
  if (!field) return;
  const row = button.closest('[data-testid="node-widget"]');
  const label = button.getAttribute("aria-label")
    || row?.querySelector('[data-testid="widget-layout-field-label"]')?.textContent.trim();
  const matches = (node?.widgets ?? []).filter(w => label
    ? (w.label || w.name) === label || w.name === label
    : w.type === "combo" && w.value === field.textContent.trim());
  const widget = matches.length === 1 && matches[0];
  if (widget && usesPathLabel(node, widget) && typeof widget.value === "string") {
    field.classList.add("sdmlx-file-label");
    if (field.title !== widget.value) field.title = widget.value;
  } else if (field.classList.contains("sdmlx-file-label")) {
    field.classList.remove("sdmlx-file-label");
    field.removeAttribute("title");
  }
}

function installPathLabels() {
  const style = document.createElement("style");
  // Isolate the path's LTR spelling inside the RTL overflow box. This also
  // preserves leading dots, digits and slashes in the unabridged display.
  style.textContent = `
    .litecontextmenu .sdmlx-selected-file::before,
    .litecontextmenu .sdmlx-selected-folder::before { content:"✓"; margin-inline-end:.45em; font-weight:bold; }
    .lg-node .sdmlx-file-label { direction:rtl; text-align:left; overflow:hidden;
      white-space:nowrap; text-overflow:ellipsis; }
    .lg-node .sdmlx-file-label::before { content:"\\2066"; }
    .lg-node .sdmlx-file-label::after { content:"\\2069"; }
  `;
  document.head.append(style);
  document.querySelectorAll(TRIGGERS).forEach(decoratePathLabel);
  // Vue replaces controls when restoring a workflow and patches individual
  // text nodes when the selection changes. Inspect just the changed subtrees.
  new MutationObserver(records => {
    const dirty = new Set();
    for (const record of records) {
      const element = record.target.nodeType === 1 ? record.target : record.target.parentElement;
      const trigger = element?.closest(TRIGGERS);
      if (trigger) dirty.add(trigger);
      for (const added of record.addedNodes) {
        if (added.nodeType !== 1) continue;
        if (added.matches(TRIGGERS)) dirty.add(added);
        added.querySelectorAll(TRIGGERS).forEach(el => dirty.add(el));
      }
    }
    dirty.forEach(decoratePathLabel);
  }).observe(document.body, { subtree:true, childList:true, characterData:true,
    attributes:true, attributeFilter:["aria-label"] });
  document.addEventListener("pointerover", event => {
    const trigger = event.target.closest?.(TRIGGERS);
    if (trigger) decoratePathLabel(trigger);
  }, true);
}

function markNode(node) {
  if (!/^SDMLX/i.test(node.comfyClass ?? node.type ?? "")) return;
  for (const widget of node.widgets ?? []) {
    if (widget.type !== "combo") continue;
    if (metadata(node, widget, "sdmlxPatchFamilies")) {
      prepareCanvasPatch(widget);
      continue;
    }
    if (NAMES.test(widget.name) || valuesFor(widget, node).some(v => FILE.test(v))) {
      widget.options ??= {};
      widget.options[MARKER] = true;
      markCanvasFileMenu(widget);
    }
    if (usesPathLabel(node, widget)) prepareCanvasLabel(widget);
  }
}

function resolveTarget(target) {
  // Public rendered DOM contract in WidgetSelectDefault/WidgetGrid/LGraphNode.
  // No Vue internals, global renderer patches or copied widget implementations.
  const row = target?.closest?.('[data-testid="node-widget"]');
  const button = row?.querySelector(REKA) ?? target?.closest?.(TRIGGERS);
  if (!row) return;
  if (!button || !(target === button || button.contains(target)
    || target.closest("button")?.parentElement === button.parentElement)) return;
  if (button.disabled || button.getAttribute("aria-disabled") === "true") return;
  const host = row.closest(".lg-node[data-node-id]");
  if (!host || host.closest('[data-ghost="true"]')) return;
  const id = host.getAttribute("data-node-id").replace(/^(.*:)+/, "");
  const graph = app.canvas?.graph;
  const node = graph?.getNodeById?.(id);
  if (!node) return;
  markNode(node); // also cover restored nodes and refreshed option lists
  const label = button.getAttribute("aria-label") || row.querySelector('[data-testid="widget-layout-field-label"]')?.textContent.trim();
  const matches = (node.widgets ?? []).filter(w => (w.label || w.name) === label);
  if (matches.length !== 1) return; // never guess between identical custom labels
  const widget = matches[0];
  if (!widget.options?.[MARKER] && !metadata(node, widget, "sdmlxPatchFamilies")) return;
  if (widget.disabled || widget.options?.disabled || linkedWidget(node, widget)) return;
  const values = valuesFor(widget, node);
  if (!values.length || !globalThis.LiteGraph?.ContextMenu) return;
  return { node, widget, values, button };
}

function openMenu({ node, widget, values, button }, event) {
  const rect = button?.getBoundingClientRect();
  const menuEvent = rect && event.type === "keydown"
    ? new MouseEvent("click", { clientX: rect.left, clientY: rect.bottom, view: window }) : event;
  const options = {
    event: menuEvent, className: "dark", title: widget.label || widget.name,
    scale: Math.max(1, app.canvas?.ds?.scale ?? 1),
  };
  function select(value) {
    // rgthree returns the original full path, not the leaf label.
    if (typeof value !== "string" || !valuesFor(widget, node).includes(value)) return;
    if (widget.disabled || widget.options?.disabled || linkedWidget(node, widget) || node.graph !== app.canvas?.graph) return;
    if (typeof widget.setValue === "function") {
      widget.setValue(value, { e: menuEvent, node, canvas: app.canvas });
    } else {
      // Promoted subgraph widgets expose value/callback, not BaseWidget.setValue.
      const previous = widget.value;
      if (previous === value) return;
      widget.value = value;
      widget.callback?.(value, app.canvas, node, app.canvas?.graph_mouse, menuEvent);
      node.onWidgetChanged?.(widget.name, value, previous, widget);
      node.graph?.incrementVersion?.();
    }
    node.widgets?.forEach(w => w.triggerDraw?.());
    node.setDirtyCanvas?.(true, true);
  }
  if (metadata(node, widget, "sdmlxPatchFamilies")) return patchMenu(node, widget, values, options, select);
  return withFileMenu(document, widget.value, () =>
    new LiteGraph.ContextMenu(values, { ...options, callback: select }));
}

app.registerExtension({
  name: "SDMLX.ModelMenus",
  beforeRegisterNodeDef(type, data) {
    if (/^SDMLX/i.test(data.name)) definitions.set(data.name, data);
  },
  nodeCreated: markNode,
  loadedGraphNode: markNode,
  setup() {
    installPathLabels();
    // Capture before Reka/PrimeVue opens its separate dropdown. Pointerdown is
    // suppressed, but opening on click keeps touch scrolling and focus intact.
    for (const type of ["pointerdown", "click", "keydown"]) {
      document.addEventListener(type, event => {
        if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
        if (type === "keydown" && !["Enter", " ", "ArrowDown"].includes(event.key)) return;
        if (type !== "keydown" && event.button !== 0) return;
        const resolved = resolveTarget(event.target);
        if (!resolved) return;
        event.preventDefault();
        event.stopImmediatePropagation();
        if (type !== "pointerdown") openMenu(resolved, event);
      }, true);
    }
  },
});
