import { withFileMenu } from "./lib/selected_file.js";
import { fitWidgetText } from "./lib/path_label.js";
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const NODE_NAME = "SDMLX_MultiLoraLoader";
const LORA_SLOT_COUNT = 12;
// Must match nodes.py MULTI_LORA_NONE: "None" is a label/legacy alias, not a file.
const EMPTY_LORA_VALUE = "";
const NONE_VALUES = new Set(["none", "None", "", null, undefined]);
const ROW_PREFIX = "sdmlx_lora_row_";
const STRENGTH_MIN = -4;
const STRENGTH_MAX = 4;
const STRENGTH_STEP = 0.05;
const MIN_NODE_WIDTH = 300;
const DOM_ROW_HEIGHT = 32;

function hasDomWidgets(node) {
  return typeof document !== "undefined" && typeof node.addDOMWidget === "function";
}

function customRowHeight() {
  return (globalThis.LiteGraph?.NODE_WIDGET_HEIGHT || 20) + 4;
}

function widgetRadius(height) {
  return height * 0.5;
}

function widgetByName(node, name) {
  return node.widgets?.find((widget) => widget.name === name);
}

function redrawRack(node) {
  // Nodes 2.0 gives each legacy row its own canvas. Invalidating the graph
  // canvas alone does not repaint it when a hidden backing widget changes.
  for (const row of node.sdmlxSlotRowWidgets ?? []) {
    row?.sdmlxSync?.();
    row?.triggerDraw?.();
  }
  node.sdmlxAddLoraWidget?.sdmlxSync?.();
  node.sdmlxAddLoraWidget?.triggerDraw?.();
  node.setDirtyCanvas?.(true, true);
}

function isInternalWidgetInput(name) {
  return name === "slot_count" || /^(enabled|lora|strength)_\d+$/.test(String(name ?? ""));
}

function removeWidgetInputSockets(node) {
  if (!node.inputs?.length) return;
  for (let index = node.inputs.length - 1; index >= 0; index--) {
    const input = node.inputs[index];
    const name = input.widget?.name ?? input.name;
    if (!isInternalWidgetInput(name)) continue;
    if (typeof node.removeInput === "function") {
      node.removeInput(index);
    } else {
      node.inputs.splice(index, 1);
    }
  }
}

function isLoraSelected(node, index) {
  const widget = widgetByName(node, `lora_${index}`);
  return !NONE_VALUES.has(widget?.value);
}

function slotCount(node) {
  const widget = widgetByName(node, "slot_count");
  const value = Number.parseInt(widget?.value ?? 1, 10);
  return Math.min(LORA_SLOT_COUNT, Math.max(1, Number.isFinite(value) ? value : 1));
}

function setSlotCount(node, value) {
  const widget = widgetByName(node, "slot_count");
  if (!widget) return;
  widget.value = Math.min(LORA_SLOT_COUNT, Math.max(1, value));
}

function setWidgetVisible(widget, visible) {
  if (!widget) return;
  if (!widget.sdmlxOriginal) {
    widget.sdmlxOriginal = {
      type: widget.type,
      computeSize: widget.computeSize,
      hidden: widget.hidden,
      optionsHidden: widget.options?.hidden,
    };
  }
  widget.options = widget.options || {};
  if (widget.element) widget.element.hidden = !visible;
  if (visible) {
    widget.type = widget.sdmlxOriginal.type;
    widget.computeSize = widget.sdmlxOriginal.computeSize;
    widget.hidden = widget.sdmlxOriginal.hidden;
    widget.options.hidden = widget.sdmlxOriginal.optionsHidden;
  } else {
    widget.type = "hidden";
    widget.computeSize = () => [0, -4];
    widget.hidden = true;
    widget.options.hidden = true;
  }
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function roundStrength(value) {
  return Math.round(value * 100) / 100;
}

function formatStrength(value) {
  return roundStrength(value).toFixed(2).replace(/\.?0+$/, "");
}

function widgetValues(widget) {
  const values = widget?.options?.values;
  if (Array.isArray(values)) return values;
  if (typeof values === "function") return values(widget) ?? [];
  return [];
}

function setWidgetValues(widget, values) {
  if (!widget || !values?.length) return;
  widget.options = widget.options || {};
  const current = NONE_VALUES.has(widget.value) ? EMPTY_LORA_VALUE : widget.value;
  widget.value = current;
  const resolved = current && !values.includes(current) ? [...values, current] : values;
  widget.options.values = resolved;
  widget.values = resolved;
}

async function fetchLatestLoraValues() {
  try {
    const response = await api.fetchApi(`/object_info/${NODE_NAME}`);
    const data = await response.json();
    return data?.[NODE_NAME]?.input?.required?.lora_1?.[0] || [];
  } catch (error) {
    console.warn("SDMLX: Could not refresh Multi LoRA list", error);
    return [];
  }
}

async function refreshLoraValues(node) {
  const values = await fetchLatestLoraValues();
  if (!values.length) return;
  for (let index = 1; index <= LORA_SLOT_COUNT; index++) {
    setWidgetValues(widgetByName(node, `lora_${index}`), values);
  }
  redrawRack(node);
}

// Use Comfy's public DOM-widget mounting/lifecycle in both renderers. Nodes 2
// mounts these elements directly instead of resampling a private legacy canvas.
function installRackStyles() {
  if (document.getElementById("sdmlx-lora-dom-style")) return;
  const style = document.createElement("style");
  style.id = "sdmlx-lora-dom-style";
  style.textContent = `
    /* Nodes 2 WidgetGrid gives DOM widgets auto tracks in a growing grid.
       Pack only this rack's tracks at the top; excess node height stays below Add. */
    .lg-node-widgets:has(.sdmlx-lora-dom) { align-content:start; }
    .sdmlx-lora-dom { box-sizing:border-box; width:100%; min-width:0;
      height:32px; min-height:32px; max-height:32px; padding:2px 0;
      display:flex; align-items:center; gap:6px; font:12px var(--font-inter,Arial,sans-serif);
      color:var(--component-node-foreground,var(--input-text,#ddd)); }
    .sdmlx-lora-dom[hidden] { display:none!important; }
    .sdmlx-lora-dom * { box-sizing:border-box; }
    .sdmlx-lora-dom button, .sdmlx-lora-dom select, .sdmlx-lora-dom input {
      font:inherit; color:inherit; border:0; border-radius:6px; height:28px; margin:0;
      background:var(--component-node-widget-background,var(--comfy-input-bg,#29292c)); }
    .sdmlx-lora-dom :focus-visible { outline:2px solid var(--p-primary-color,#7998dd); outline-offset:1px; }
    .sdmlx-lora-dom button { cursor:pointer; padding:0; }
    .sdmlx-lora-dom :disabled { cursor:default; opacity:.45; }
    .sdmlx-lora-choice { position:relative; flex:1 1 0; min-width:0; }
    .sdmlx-lora-choice select { width:100%; color:transparent; }
    .sdmlx-lora-choice option { color:var(--component-node-foreground,var(--input-text,#ddd)); }
    .sdmlx-lora-choice .sdmlx-path-tail { position:absolute; inset:0 22px 0 6px;
      pointer-events:none; line-height:28px; direction:rtl; text-align:left;
      overflow:hidden; white-space:nowrap; text-overflow:ellipsis; }
    .sdmlx-lora-choice:has(select:disabled) .sdmlx-path-tail,
    .sdmlx-lora-dom[data-enabled="false"] .sdmlx-path-tail { opacity:.55; }
    .sdmlx-lora-dom .sdmlx-lora-toggle { flex:0 0 28px; width:28px; height:16px;
      border-radius:9px; background:var(--border-color,#555); position:relative; }
    .sdmlx-lora-toggle::after { content:""; position:absolute; width:12px; height:12px;
      top:2px; left:2px; border-radius:50%; background:#fff; }
    .sdmlx-lora-toggle[aria-checked="true"] { background:var(--p-primary-color,#5b83c4); }
    .sdmlx-lora-toggle[aria-checked="true"]::after { left:14px; }
    .sdmlx-lora-dom .sdmlx-lora-strength { display:flex; flex:0 0 90px; min-width:0; gap:0; }
    .sdmlx-lora-strength button { flex:0 0 22px; border-radius:6px 0 0 6px; }
    .sdmlx-lora-strength button:last-child { border-radius:0 6px 6px 0; }
    .sdmlx-lora-strength input { border-radius:0; min-width:0; width:46px; text-align:center; padding:0 2px; }
    .sdmlx-lora-dom[data-enabled="false"] select { opacity:.55; }
    .sdmlx-lora-dom .sdmlx-lora-add { width:100%; text-align:left; padding:0 10px; }
  `;
  document.head.append(style);
}

function isGraphEnter(event) {
  return event.key === "Enter" && (event.ctrlKey || event.metaKey) && !event.isComposing;
}

function domRoot() {
  installRackStyles();
  const root = document.createElement("div");
  root.className = "sdmlx-lora-dom";
  for (const event of ["pointerdown", "pointermove", "pointerup", "dblclick"]) {
    root.addEventListener(event, (e) => e.stopPropagation());
  }
  root.addEventListener("keydown", event => {
    if (!isGraphEnter(event)) event.stopPropagation();
  });
  return root;
}

function domButton(label, title) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = label;
  button.title = title;
  button.setAttribute("aria-label", title);
  return button;
}

function addRackDomWidget(node, name, root, sync) {
  const widget = node.addDOMWidget(name, "sdmlx_lora_dom", root, {
    serialize: false, hideOnZoom: false,
    getMinHeight: () => DOM_ROW_HEIGHT, getMaxHeight: () => DOM_ROW_HEIGHT,
    getHeight: () => DOM_ROW_HEIGHT,
  });
  widget.serialize = false;
  widget.serializeValue = () => undefined;
  widget.sdmlxSync = sync;
  widget.computeSize = (width) => [width, DOM_ROW_HEIGHT];
  sync();
  return widget;
}

function makeDomSlotRow(node, index) {
  const root = domRoot();
  root.title = "Right-click to remove this LoRA from the node";
  root.addEventListener("contextmenu", event => {
    event.preventDefault();
    event.stopPropagation();
    showRemoveLoraMenu(event, node, index);
  });
  const toggle = domButton("", `Enable LoRA ${index}`);
  toggle.className = "sdmlx-lora-toggle";
  toggle.setAttribute("role", "switch");
  const select = document.createElement("select");
  select.setAttribute("aria-label", `LoRA ${index}`);
  const strength = document.createElement("div");
  strength.className = "sdmlx-lora-strength";
  const minus = domButton("−", `Decrease LoRA ${index} strength by 0.05`);
  const plus = domButton("+", `Increase LoRA ${index} strength by 0.05`);
  const input = document.createElement("input");
  input.type = "text";
  input.inputMode = "decimal";
  input.setAttribute("aria-label", `LoRA ${index} strength`);
  input.title = "Strength (−4 to 4); arrows: 0.05";
  strength.append(minus, input, plus);
  const choice = document.createElement("div");
  choice.className = "sdmlx-lora-choice";
  const label = document.createElement("span");
  label.className = "sdmlx-path-tail";
  label.setAttribute("aria-hidden", "true");
  const path = document.createElement("bdi");
  path.dir = "ltr";
  label.append(path);
  choice.append(select, label);
  root.append(toggle, choice, strength);
  let optionsKey;
  const sync = () => {
    const backing = widgetByName(node, `lora_${index}`);
    const values = [...new Set([...widgetValues(backing), backing?.value].filter(v => v != null))];
    const key = JSON.stringify(values);
    if (key !== optionsKey) {
      select.replaceChildren(...values.map(value => {
        const option = document.createElement("option");
        option.value = String(value);
        option.textContent = String(value);
        return option;
      }));
      optionsKey = key;
    }
    select.value = String(backing?.value ?? EMPTY_LORA_VALUE);
    if (path.textContent !== select.value) path.textContent = select.value;
    select.title = `${select.value}\nRight-click to remove this LoRA from the node`;
    const enabled = widgetByName(node, `enabled_${index}`)?.value !== false;
    toggle.setAttribute("aria-checked", String(enabled));
    root.dataset.enabled = String(enabled);
    if (document.activeElement !== input) input.value = formatStrength(Number(widgetByName(node, `strength_${index}`)?.value ?? 1));
    for (const control of [toggle, select, input, minus, plus]) control.disabled = !globalLorasEnabled(node);
  };
  const step = (delta, event) => {
    if (!globalLorasEnabled(node)) return;
    const value = Number(widgetByName(node, `strength_${index}`)?.value ?? 1);
    setStrengthValue(node, index, value + delta, event);
    input.value = formatStrength(widgetByName(node, `strength_${index}`).value);
  };
  const commit = (event) => {
    const value = input.value.trim().replace(",", ".");
    if (globalLorasEnabled(node) && value !== "") setStrengthValue(node, index, value, event);
    input.value = formatStrength(widgetByName(node, `strength_${index}`).value);
  };
  toggle.addEventListener("click", event => {
    if (globalLorasEnabled(node)) setEnabledValue(node, index, widgetByName(node, `enabled_${index}`)?.value === false, event);
  });
  select.addEventListener("focus", () => refreshLoraValues(node));
  // Native <select> popups bypass LiteGraph and therefore rgthree. Keep the
  // control/layout, but use the same current ContextMenu as Add LoRA.
  for (const type of ["pointerdown", "mousedown", "click", "keydown"]) {
    select.addEventListener(type, event => {
      if (!globalThis.LiteGraph?.ContextMenu || !globalLorasEnabled(node)) return;
      if (type === "keydown") {
        if (isGraphEnter(event) || event.isComposing) return;
        if (!["Enter", " ", "ArrowDown", "ArrowUp"].includes(event.key)) return;
      } else if (event.button !== 0 || event.ctrlKey) return;
      event.preventDefault();
      event.stopPropagation();
      if (type === "pointerdown" || type === "mousedown" || event.repeat) return;
      select.focus();
      const rect = select.getBoundingClientRect();
      const menuEvent = type === "keydown" || event.detail === 0
        ? new MouseEvent("click", { clientX: rect.left, clientY: rect.bottom, view: window })
        : event;
      void showLoraChooser(menuEvent, node, index, select);
    });
  }
  select.addEventListener("change", event => {
    if (globalLorasEnabled(node)) setLoraValue(node, index, select.value, event);
  });
  minus.addEventListener("click", event => step(-STRENGTH_STEP, event));
  plus.addEventListener("click", event => step(STRENGTH_STEP, event));
  input.addEventListener("change", commit);
  input.addEventListener("blur", commit);
  input.addEventListener("keydown", event => {
    if (event.isComposing) return;
    if (isGraphEnter(event)) {
      // The queue serializes the backing widget before the normal blur event.
      commit(event);
    } else if (event.key === "ArrowUp" || event.key === "ArrowDown") {
      event.preventDefault();
      commit(event);
      step(event.key === "ArrowUp" ? STRENGTH_STEP : -STRENGTH_STEP, event);
    } else if (event.key === "Enter") {
      event.preventDefault();
      input.blur();
    } else if (event.key === "Escape") {
      input.value = formatStrength(widgetByName(node, `strength_${index}`).value);
      input.blur();
    }
  });
  return addRackDomWidget(node, `${ROW_PREFIX}${index}`, root, sync);
}

function roundedRect(ctx, x, y, width, height, radius) {
  if (ctx.roundRect) {
    ctx.beginPath();
    ctx.roundRect(x, y, width, height, radius);
    return;
  }
  const r = Math.min(radius, width / 2, height / 2);
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + width - r, y);
  ctx.quadraticCurveTo(x + width, y, x + width, y + r);
  ctx.lineTo(x + width, y + height - r);
  ctx.quadraticCurveTo(x + width, y + height, x + width - r, y + height);
  ctx.lineTo(x + r, y + height);
  ctx.quadraticCurveTo(x, y + height, x, y + height - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
}

function drawSlotToggle(ctx, x, y, width, height, enabled) {
  const radius = height / 2;
  roundedRect(ctx, x, y, width, height, radius);
  ctx.fillStyle = enabled ? "#22c55e" : LiteGraph.WIDGET_BGCOLOR;
  ctx.fill();
  ctx.strokeStyle = enabled ? "#22c55e" : LiteGraph.WIDGET_OUTLINE_COLOR;
  ctx.stroke();

  const knobSize = Math.max(8, height - 4);
  const knobX = enabled ? x + width - knobSize - 2 : x + 2;
  const knobY = y + (height - knobSize) / 2;
  ctx.beginPath();
  ctx.arc(knobX + knobSize / 2, knobY + knobSize / 2, knobSize / 2, 0, Math.PI * 2);
  ctx.fillStyle = "#ffffff";
  ctx.fill();
}

function drawStepperArrow(ctx, tipX, y, height, direction, disabled = false) {
  const arrowWidth = 10;
  const top = y + 5;
  const middle = y + height * 0.5;
  const bottom = y + height - 5;
  ctx.beginPath();
  if (direction < 0) {
    ctx.moveTo(tipX + arrowWidth, top);
    ctx.lineTo(tipX, middle);
    ctx.lineTo(tipX + arrowWidth, bottom);
  } else {
    ctx.moveTo(tipX - arrowWidth, top);
    ctx.lineTo(tipX, middle);
    ctx.lineTo(tipX - arrowWidth, bottom);
  }
  ctx.fillStyle = disabled ? LiteGraph.WIDGET_SECONDARY_TEXT_COLOR : LiteGraph.WIDGET_TEXT_COLOR || "#ffffff";
  ctx.fill();
}

function setLoraValue(node, index, value, event) {
  const widget = widgetByName(node, `lora_${index}`);
  if (!widget) return;
  widget.value = NONE_VALUES.has(value) ? EMPTY_LORA_VALUE : value;
  widget.callback?.(widget.value, app.canvas, node, undefined, event);
  updateMultiLoraNode(node, true);
}

function showRemoveLoraMenu(event, node, index) {
  if (!globalThis.LiteGraph?.ContextMenu || !isLoraSelected(node, index)) return;
  new LiteGraph.ContextMenu([{
    content: "Remove LoRA",
    disabled: !globalLorasEnabled(node),
    callback: () => {
      if (globalLorasEnabled(node)) setLoraValue(node, index, EMPTY_LORA_VALUE, event);
    },
  }], {
    event,
    title: "LoRA",
    className: "dark",
    scale: Math.max(1, app.canvas?.ds?.scale ?? 1),
  });
}

function setEnabledValue(node, index, value, event) {
  const widget = widgetByName(node, `enabled_${index}`);
  if (!widget) return;
  widget.value = !!value;
  widget.callback?.(widget.value, app.canvas, node, undefined, event);
  redrawRack(node);
}

function setStrengthValue(node, index, value, event) {
  const widget = widgetByName(node, `strength_${index}`);
  if (!widget) return;
  const next = roundStrength(clamp(Number(value), STRENGTH_MIN, STRENGTH_MAX));
  if (!Number.isFinite(next)) return;
  widget.value = next;
  widget.callback?.(next, app.canvas, node, undefined, event);
  redrawRack(node);
}

async function showLoraChooser(event, node, index, anchor) {
  const graph = node.graph;
  const activeGraph = app.canvas?.graph;
  const available = () => globalLorasEnabled(node) && node.graph === graph
    && app.canvas?.graph === activeGraph && (!anchor || anchor.isConnected);
  if (!available()) return;
  await refreshLoraValues(node);
  if (!available()) return;
  const widget = widgetByName(node, `lora_${index}`);
  const values = widgetValues(widget);
  if (!widget || !values.length || !globalThis.LiteGraph?.ContextMenu) return;
  const scale = Math.max(1, app.canvas?.ds?.scale ?? 1);
  withFileMenu(document, widget.value, () => new LiteGraph.ContextMenu(values, {
    event,
    title: "Choose LoRA",
    className: "dark",
    scale,
    callback: (value) => {
      if (value == null || !available()) return;
      const next = typeof value === "object" ? (value.value ?? value.content) : value;
      if (next == null || !widgetValues(widget).includes(String(next))) return;
      setLoraValue(node, index, String(next), event);
    },
  }));
}

function nextAvailableSlot(node) {
  const visibleSlots = slotCount(node);
  for (let index = 1; index <= visibleSlots; index++) {
    if (!isLoraSelected(node, index)) return index;
  }
  return visibleSlots < LORA_SLOT_COUNT ? visibleSlots + 1 : null;
}

function addLoraAndChoose(event, node) {
  if (!globalLorasEnabled(node)) return;
  const targetSlot = nextAvailableSlot(node);
  if (!targetSlot) return;
  if (targetSlot > slotCount(node)) {
    setSlotCount(node, targetSlot);
  }
  updateMultiLoraNode(node, true);
  setTimeout(() => showLoraChooser(event, node, targetSlot), 0);
}

function globalLorasEnabled(node) {
  return widgetByName(node, "enabled")?.value !== false;
}

function drawSlotRow(ctx, node, index, width, posY, height, rowWidget) {
  rowWidget.sdmlxLastY = posY;
  // Nodes2 draws in a private HiDPI canvas, with a zoom-dependent width.
  // Remember the actual draw transform so hit testing uses that same space.
  rowWidget.sdmlxPointerSurface = ctx.canvas && ctx.getTransform
    ? { canvas: ctx.canvas, transform: ctx.getTransform() } : null;
  const loraWidget = widgetByName(node, `lora_${index}`);
  const enabledWidget = widgetByName(node, `enabled_${index}`);
  const strengthWidget = widgetByName(node, `strength_${index}`);
  const selected = !NONE_VALUES.has(loraWidget?.value);
  const globalEnabled = globalLorasEnabled(node);
  const enabled = globalEnabled && enabledWidget?.value !== false;
  const strength = Number.parseFloat(strengthWidget?.value ?? 1);
  const margin = 15;
  const inner = 6;
  const rowX = margin;
  const rowY = posY + 2;
  const rowH = Math.max(20, height - 4);
  const rowW = Math.max(0, width - margin * 2);
  const toggleW = 26;
  const toggleH = 14;
  const toggleX = rowX + 7;
  const toggleY = rowY + (rowH - toggleH) / 2;
  const strengthW = selected ? 72 : 0;
  const strengthX = rowX + rowW - strengthW - inner;
  const loraX = toggleX + toggleW + inner + 2;
  const loraW = Math.max(40, (selected ? strengthX - inner : rowX + rowW - inner) - loraX);
  const alpha = app.canvas?.editor_alpha ?? 1;
  const rowAlpha = globalEnabled ? alpha : alpha * 0.45;

  ctx.save();
  ctx.globalAlpha = rowAlpha;
  roundedRect(ctx, rowX, rowY, rowW, rowH, widgetRadius(rowH));
  ctx.fillStyle = LiteGraph.WIDGET_BGCOLOR;
  ctx.fill();
  ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR;
  ctx.stroke();

  drawSlotToggle(ctx, toggleX, toggleY, toggleW, toggleH, selected && enabled);

  if (selected && !enabled) ctx.globalAlpha = alpha * 0.45;
  ctx.fillStyle = selected ? LiteGraph.WIDGET_TEXT_COLOR : LiteGraph.WIDGET_SECONDARY_TEXT_COLOR;
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  const label = selected ? loraWidget.value : "choose lora";
  rowWidget.tooltip = selected ? label : undefined;
  ctx.fillText(fitWidgetText(ctx, label, loraW), loraX, rowY + rowH / 2);

  rowWidget.sdmlxBounds = {
    toggle: [toggleX, rowY, toggleW, rowH],
    lora: [loraX, rowY, loraW, rowH],
    strengthDec: null,
    strengthValue: null,
    strengthInc: null,
  };

  if (selected) {
    ctx.globalAlpha = enabled ? alpha : alpha * 0.45;
    const arrowButtonW = 20;
    const valueX = strengthX + arrowButtonW;
    const valueW = strengthW - arrowButtonW * 2;
    const leftTipX = strengthX + 6;
    const rightTipX = strengthX + strengthW - 6;
    ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    drawStepperArrow(ctx, leftTipX, rowY, rowH, -1, !enabled);
    ctx.fillText(formatStrength(strength), valueX + valueW / 2, rowY + rowH / 2);
    drawStepperArrow(ctx, rightTipX, rowY, rowH, 1, !enabled);
    rowWidget.sdmlxBounds.strengthDec = [strengthX, rowY, arrowButtonW, rowH];
    rowWidget.sdmlxBounds.strengthValue = [valueX, rowY, valueW, rowH];
    rowWidget.sdmlxBounds.strengthInc = [valueX + valueW, rowY, arrowButtonW, rowH];
  }
  ctx.restore();
}

function pointInBounds(pos, bounds) {
  if (!bounds) return false;
  const [x, y, width, height] = bounds;
  return pos[0] >= x && pos[0] <= x + width && pos[1] >= y && pos[1] <= y + height;
}

function handleSlotRowMouse(event, pos, node, index, rowWidget) {
  if (event.type !== "pointerdown") return false;
  pos = rowPointerPosition(event, pos, rowWidget);
  const bounds = rowWidget.sdmlxBounds ?? {};
  if (!globalLorasEnabled(node)) {
    return pointInBounds(pos, bounds.toggle)
      || pointInBounds(pos, bounds.lora)
      || pointInBounds(pos, bounds.strengthDec)
      || pointInBounds(pos, bounds.strengthValue)
      || pointInBounds(pos, bounds.strengthInc);
  }
  if (pointInBounds(pos, bounds.toggle)) {
    if (isLoraSelected(node, index)) {
      const widget = widgetByName(node, `enabled_${index}`);
      setEnabledValue(node, index, widget?.value === false, event);
    }
    return true;
  }
  if (pointInBounds(pos, bounds.strengthDec)) {
    const widget = widgetByName(node, `strength_${index}`);
    setStrengthValue(node, index, Number.parseFloat(widget?.value ?? 1) - STRENGTH_STEP, event);
    return true;
  }
  if (pointInBounds(pos, bounds.strengthInc)) {
    const widget = widgetByName(node, `strength_${index}`);
    setStrengthValue(node, index, Number.parseFloat(widget?.value ?? 1) + STRENGTH_STEP, event);
    return true;
  }
  if (pointInBounds(pos, bounds.strengthValue)) {
    const widget = widgetByName(node, `strength_${index}`);
    const current = widget?.value ?? 1;
    if (app.canvas?.prompt) {
      app.canvas.prompt("LoRA strength", current, (value) => {
        setStrengthValue(node, index, Number.parseFloat(value), event);
      }, event);
    } else {
      const value = globalThis.prompt?.("LoRA strength", current);
      if (value != null) setStrengthValue(node, index, Number.parseFloat(value), event);
    }
    return true;
  }
  if (pointInBounds(pos, bounds.lora)) {
    showLoraChooser(event, node, index);
    return true;
  }
  return false;
}

function rowPointerPosition(event, fallback, rowWidget) {
  const surface = rowWidget.sdmlxPointerSurface;
  const canvas = surface?.canvas;
  // Classic LiteGraph already supplies correct node-relative coordinates.
  if (!canvas || canvas === app.canvas?.canvas || event.target !== canvas
      || !Number.isFinite(event.clientX) || !Number.isFinite(event.clientY)) return fallback;
  const rect = canvas.getBoundingClientRect?.();
  const m = surface.transform;
  const determinant = m.a * m.d - m.b * m.c;
  if (!rect?.width || !rect.height || !Number.isFinite(determinant) || !determinant) return fallback;
  const x = (event.clientX - rect.left) * canvas.width / rect.width - m.e;
  const y = (event.clientY - rect.top) * canvas.height / rect.height - m.f;
  return [(m.d * x - m.c * y) / determinant, (m.a * y - m.b * x) / determinant];
}

function makeSlotRowWidget(index) {
  return {
    name: `${ROW_PREFIX}${index}`,
    type: "custom",
    value: "",
    options: { serialize: false },
    serialize: false,
    computeSize(width) {
      return [width, customRowHeight()];
    },
    draw(ctx, node, width, posY, height) {
      drawSlotRow(ctx, node, index, width, posY, height, this);
    },
    mouse(event, pos, node) {
      return handleSlotRowMouse(event, pos, node, index, this);
    },
    serializeValue() {
      return undefined;
    },
  };
}

function ensureSlotRows(node) {
  if (!node.addCustomWidget && !hasDomWidgets(node)) return false;
  node.sdmlxSlotRowWidgets ??= [];
  for (let index = 1; index <= LORA_SLOT_COUNT; index++) {
    if (node.sdmlxSlotRowWidgets[index]) continue;
    const rowWidget = hasDomWidgets(node) ? makeDomSlotRow(node, index) : makeSlotRowWidget(index);
    if (!hasDomWidgets(node)) node.addCustomWidget(rowWidget);
    node.sdmlxSlotRowWidgets[index] = rowWidget;
  }
  return true;
}

function orderCustomWidgets(node) {
  const rows = (node.sdmlxSlotRowWidgets ?? []).filter(Boolean);
  const tail = [...rows, node.sdmlxAddLoraWidget].filter(Boolean);
  if (!tail.length) return;
  node.widgets = node.widgets.filter((widget) => !tail.includes(widget));
  node.widgets.push(...tail);
}

function slotWidgetNames(index) {
  return [
    `enabled_${index}`,
    `lora_${index}`,
    `strength_${index}`,
  ];
}

function rackRowCount(node) {
  const visibleSlots = slotCount(node);
  let rows = 0;
  for (let index = 1; index <= visibleSlots; index++) {
    if (isLoraSelected(node, index)) rows += 1;
  }
  if (nextAvailableSlot(node) !== null) rows += 1;
  return Math.max(1, rows);
}

function compactHeight(node) {
  const rowHeight = hasDomWidgets(node) ? DOM_ROW_HEIGHT : customRowHeight();
  return Math.max(70, 46 + rackRowCount(node) * (rowHeight + 4));
}

function minimumSize(node) {
  return [MIN_NODE_WIDTH, compactHeight(node)];
}

function maximumUsefulHeight(node) {
  const rowHeight = hasDomWidgets(node) ? DOM_ROW_HEIGHT : customRowHeight();
  return Math.max(70, 46 + LORA_SLOT_COUNT * (rowHeight + 4));
}

function configuredSize(config) {
  const size = config?.size;
  if (!size) return null;
  const width = Number(size[0]);
  const height = Number(size[1]);
  if (!Number.isFinite(width) || !Number.isFinite(height)) return null;
  return [Math.max(MIN_NODE_WIDTH, width), Math.max(1, height)];
}

function restoreConfiguredSize(node, size) {
  const contentSize = minimumSize(node);
  const width = Math.max(MIN_NODE_WIDTH, size?.[0] ?? node.size?.[0] ?? contentSize[0]);
  const configuredHeight = Number(size?.[1]);
  const maxReasonableHeight = maximumUsefulHeight(node) + 160;
  const height = Number.isFinite(configuredHeight) && configuredHeight <= maxReasonableHeight
    ? Math.max(contentSize[1], configuredHeight)
    : contentSize[1];
  node.size = [width, height];
  node.setDirtyCanvas?.(true, true);
}

function compactNodeSize(node, forceMinimumWidth = false) {
  const width = forceMinimumWidth ? MIN_NODE_WIDTH : Math.max(MIN_NODE_WIDTH, node.size?.[0] ?? MIN_NODE_WIDTH);
  const height = compactHeight(node);
  node.size = node.size || [width, compactHeight(node)];
  node.size[0] = width;
  node.size[1] = forceMinimumWidth ? height : Math.max(node.size[1] ?? height, height);
  node.setDirtyCanvas?.(true, true);
}

function ensureAddButton(node) {
  if (node.sdmlxAddLoraWidget) return;
  const onClick = (event) => addLoraAndChoose(event, node);
  if (hasDomWidgets(node)) {
    const root = domRoot();
    const button = domButton("+  add lora", "Add LoRA");
    button.className = "sdmlx-lora-add";
    button.addEventListener("click", onClick);
    root.append(button);
    node.sdmlxAddLoraWidget = addRackDomWidget(node, "sdmlx_add_lora", root, () => {
      button.disabled = !globalLorasEnabled(node);
    });
    return;
  }
  if (node.addCustomWidget) {
    const button = {
      name: "sdmlx_add_lora",
      type: "custom",
      value: "",
      options: { serialize: false },
      serialize: false,
      computeSize(width) {
        return [width, customRowHeight()];
      },
      draw(ctx, node, width, posY, height) {
        const globalEnabled = globalLorasEnabled(node);
        const margin = 15;
        const rowX = margin;
        const rowY = posY + 2;
        const rowW = width - margin * 2;
        const rowH = Math.max(20, height - 4);
        const midY = rowY + rowH / 2;
        const plusX = rowX + 12;
        ctx.save();
        ctx.globalAlpha = globalEnabled ? (app.canvas?.editor_alpha ?? 1) : (app.canvas?.editor_alpha ?? 1) * 0.45;
        roundedRect(ctx, rowX, rowY, rowW, rowH, widgetRadius(rowH));
        ctx.fillStyle = LiteGraph.WIDGET_BGCOLOR;
        ctx.fill();
        ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR;
        ctx.stroke();
        ctx.strokeStyle = "#62bd5b";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(plusX - 4, midY);
        ctx.lineTo(plusX + 4, midY);
        ctx.moveTo(plusX, midY - 4);
        ctx.lineTo(plusX, midY + 4);
        ctx.stroke();
        ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText("add lora", plusX + 12, midY);
        ctx.restore();
      },
      mouse(event) {
        if (event.type !== "pointerdown") return false;
        if (!globalLorasEnabled(node)) return true;
        onClick(event);
        return true;
      },
      serializeValue() {
        return undefined;
      },
    };
    node.addCustomWidget(button);
    node.sdmlxAddLoraWidget = button;
    return;
  }
  if (!node.addWidget) return;
  const button = node.addWidget("button", "✚ add lora", null, (_value, _canvas, _node, _pos, event) => onClick(event));
  button.serialize = false;
  node.sdmlxAddLoraWidget = button;
}

function updateLoraWidgets(node) {
  const visibleSlots = slotCount(node);
  setWidgetVisible(widgetByName(node, "slot_count"), false);
  const hasCustomRows = ensureSlotRows(node);

  for (let index = 1; index <= LORA_SLOT_COUNT; index++) {
    if (hasCustomRows) {
      for (const name of slotWidgetNames(index)) {
        setWidgetVisible(widgetByName(node, name), false);
      }
      setWidgetVisible(node.sdmlxSlotRowWidgets[index], index <= visibleSlots && isLoraSelected(node, index));
    } else {
      const showSelector = index <= visibleSlots;
      const showControls = showSelector && isLoraSelected(node, index);
      setWidgetVisible(widgetByName(node, `lora_${index}`), showSelector);
      for (const name of slotWidgetNames(index)) {
        if (name === `lora_${index}`) continue;
        setWidgetVisible(widgetByName(node, name), showControls);
      }
    }
  }

  ensureAddButton(node);
  orderCustomWidgets(node);
  setWidgetVisible(node.sdmlxAddLoraWidget, nextAvailableSlot(node) !== null);
}

function hookLoraWidgetCallbacks(node) {
  for (let index = 1; index <= LORA_SLOT_COUNT; index++) {
    const widget = widgetByName(node, `lora_${index}`);
    if (!widget || widget.sdmlxHooked) continue;
    const originalCallback = widget.callback;
    widget.callback = function (...args) {
      const result = originalCallback?.apply(this, args);
      setTimeout(() => updateMultiLoraNode(node, true), 0);
      return result;
    };
    widget.sdmlxHooked = true;
  }
  const globalEnabled = widgetByName(node, "enabled");
  if (globalEnabled && !globalEnabled.sdmlxHooked) {
    const originalCallback = globalEnabled.callback;
    globalEnabled.callback = function (...args) {
      const result = originalCallback?.apply(this, args);
      setTimeout(() => updateMultiLoraNode(node, true), 0);
      return result;
    };
    globalEnabled.sdmlxHooked = true;
  }
}

function updateMultiLoraNode(node, resize = false, forceMinimumWidth = false) {
  // Repair saved values synchronously, including hidden slots. Comfy validates
  // every combo before execution, even if its row is hidden or disabled.
  for (let index = 1; index <= LORA_SLOT_COUNT; index++) {
    const widget = widgetByName(node, `lora_${index}`);
    if (widget && NONE_VALUES.has(widget.value)) widget.value = EMPTY_LORA_VALUE;
  }
  removeWidgetInputSockets(node);
  updateLoraWidgets(node);
  if (resize) {
    compactNodeSize(node, forceMinimumWidth);
  }
  redrawRack(node);
}

function stabilize(node, resize = false, forceMinimumWidth = false) {
  hookLoraWidgetCallbacks(node);
  updateMultiLoraNode(node, resize, forceMinimumWidth);
  refreshLoraValues(node);
}

app.registerExtension({
  name: "sdmlx.MultiLoraLoader",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE_NAME) return;

    nodeType.prototype.computeSize = function () {
      return minimumSize(this);
    };

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const result = onNodeCreated?.apply(this, arguments);
      this.serialize_widgets = true;
      this.sdmlxConfiguredFromWorkflow = false;
      setTimeout(() => {
        if (!this.sdmlxConfiguredFromWorkflow) stabilize(this, true, true);
      }, 0);
      return result;
    };

    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function (config) {
      const size = configuredSize(config);
      const result = onConfigure?.apply(this, arguments);
      this.serialize_widgets = true;
      this.sdmlxConfiguredFromWorkflow = true;
      stabilize(this, false);
      restoreConfiguredSize(this, size);
      setTimeout(() => {
        stabilize(this, false);
        restoreConfiguredSize(this, size);
      }, 0);
      setTimeout(() => {
        stabilize(this, false);
        restoreConfiguredSize(this, size);
      }, 50);
      return result;
    };

    const onConnectionsChange = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function () {
      const result = onConnectionsChange?.apply(this, arguments);
      setTimeout(() => updateMultiLoraNode(this, false), 0);
      return result;
    };
  },
});
