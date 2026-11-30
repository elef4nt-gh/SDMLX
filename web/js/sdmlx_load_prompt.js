import { app } from "../../../scripts/app.js";

import { openPromptBrowser } from "./sdmlx_prompt_browser.js";

const TYPE = 'SDMLX_LoadPrompt';
const originals = new WeakMap();
const comboSelector = '[role="combobox"][aria-label="prompt"]';

function promptNode(combo) {
  const host = combo.closest('.lg-node[data-node-id]');
  if (!host || host.closest('[data-ghost="true"]')) return;
  const node = app.canvas?.graph?.getNodeById?.(host.dataset.nodeId.split(':').pop());
  if ((node?.comfyClass || node?.type) === TYPE) return node;
}

function addSlotButtons(combo) {
  if (!promptNode(combo)) return;
  const field = combo.closest('[data-capture-wheel]');
  const row = field?.parentElement;
  if (!row || row.querySelector(':scope > .sdmlx-prompt-action')) return;
  row.classList.add('sdmlx-prompt-slot');
  for (const [icon, label, pickFile] of [
    ['folder-search', 'Browse prompts', false], ['plus', 'Open prompt file', true],
  ]) {
    const button = document.createElement('button');
    button.type = 'button';
    button.title = label;
    button.setAttribute('aria-label', label);
    button.className = 'sdmlx-prompt-action';
    const glyph = document.createElement('i');
    glyph.className = `icon-[lucide--${icon}] size-4`;
    glyph.setAttribute('aria-hidden', 'true');
    button.append(glyph);
    button.onpointerdown = event => event.stopPropagation();
    button.onclick = event => {
      event.stopPropagation();
      const node = promptNode(combo);
      if (node && combo.getAttribute('aria-disabled') !== 'true') openPromptBrowser(node, pickFile);
    };
    row.append(button);
  }
}

function installSlotButtons() {
  const style = document.createElement('style');
  style.textContent = `
    .sdmlx-prompt-slot {display:flex;align-items:center;gap:2px}
    .sdmlx-prompt-slot > [data-capture-wheel] {min-width:0;flex:1}
    .sdmlx-prompt-action {align-self:stretch;flex:0 0 2rem;display:grid;place-items:center;
      border:0;border-radius:6px;cursor:pointer;color:inherit;
      background:var(--color-input,var(--comfy-input-bg,#333))}
    .sdmlx-prompt-action:hover {background:var(--color-muted,var(--comfy-menu-bg,#444))}
  `;
  document.head.append(style);
  document.querySelectorAll(comboSelector).forEach(addSlotButtons);
  new MutationObserver(records => {
    for (const record of records) for (const el of record.addedNodes) {
      if (el.nodeType !== 1) continue;
      if (el.matches(comboSelector)) addSlotButtons(el);
      else el.querySelectorAll(comboSelector).forEach(addSlotButtons);
    }
  }).observe(document.body, {subtree:true, childList:true});
}

function installCanvasButtons(node, picker) {
  const click = picker.onClick;
  const draw = picker.drawWidget;
  if (!draw || !click) return;
  const cell = 24;
  picker.drawWidget = function(ctx, options) {
    const {width} = options;
    draw.call(this, ctx, {...options, width:width - 2 * cell});
    ctx.save();
    ctx.strokeStyle = this.text_color;
    ctx.lineWidth = 1.5;
    const start = width - 15 - 2 * cell;
    const mid = this.y + this.height / 2;
    ctx.translate(start + cell / 2, mid);
    ctx.beginPath();
    ctx.moveTo(-7, -5); ctx.lineTo(-2, -5); ctx.lineTo(0, -3);
    ctx.lineTo(7, -3); ctx.lineTo(7, 5); ctx.lineTo(-7, 5); ctx.closePath();
    ctx.moveTo(cell - 5, 0); ctx.lineTo(cell + 5, 0);
    ctx.moveTo(cell, -5); ctx.lineTo(cell, 5);
    ctx.stroke();
    ctx.restore();
  };
  picker.onClick = function(options) {
    const x = options.e.canvasX - node.pos[0];
    const comboWidth = (this.width || node.size[0]) - 2 * cell;
    const start = comboWidth - 15;
    if (x >= start) return openPromptBrowser(node, x >= start + cell);
    if (x > comboWidth - 40) return this.incrementValue(options);
    return click.call(this, options);
  };
}

export function refreshPrompt(node) {
  const selected = String(node.widgets?.find(w => w.name === 'prompt')?.value ?? '1');
  for (const widget of node.widgets ?? []) {
    if (!/^prompt_(?:[1-9]|10)$/.test(widget.name)) continue;
    if (!originals.has(widget)) originals.set(widget, {
      type: widget.type, computeSize: widget.computeSize,
      hidden: widget.hidden, optionsHidden: widget.options?.hidden,
    });
    const original = originals.get(widget);
    const hidden = widget.name !== `prompt_${selected}`;
    widget.options ??= {};
    widget.type = hidden ? 'hidden' : original.type;
    widget.hidden = hidden ? true : original.hidden;
    widget.options.hidden = hidden ? true : original.optionsHidden;
    widget.computeSize = hidden ? () => [0, -4] : original.computeSize;
    widget.serialize = true; // hidden slots are still part of workflow and API
    if (widget.element) widget.element.hidden = hidden;
    widget.sdmlxPromptHidden = hidden;
  }
  node.setDirtyCanvas?.(true, true);
}

function install(node) {
  const picker = node.widgets?.find(w => w.name === 'prompt');
  if (!picker) return;
  if (!picker.sdmlxPromptHooked) {
    const callback = picker.callback;
    picker.callback = function(...args) {
      const result = callback?.apply(this, args);
      refreshPrompt(node);
      return result;
    };
    picker.sdmlxPromptHooked = true;
    installCanvasButtons(node, picker);
    const importFile = files => {
      const file = Array.from(files || []).find(file => /\.(txt|png|webp|jpe?g)$/i.test(file.name) ||
        ['text/plain', 'image/png', 'image/webp', 'image/jpeg'].includes(file.type));
      if (!file) return false;
      openPromptBrowser(node, false, file);
      return true;
    };
    node.pasteFiles = importFile;
    node.onDragOver = event => Array.from(event.dataTransfer?.types || []).some(
      type => type === 'Files' || type === 'text/uri-list');
    node.onDragDrop = async event => {
      const transfer = event.dataTransfer;
      if (importFile(transfer?.files)) return true;
      const uri = transfer?.getData('text/uri-list')?.split(/\r?\n/).find(s => s && !s.startsWith('#'));
      if (!uri) return false;
      const url = new URL(uri, location.href);
      const name = url.searchParams.get('filename');
      if (url.origin !== location.origin || !url.pathname.endsWith('/view') ||
          !name || !/\.(png|webp|jpe?g)$/i.test(name)) return false;
      const response = await fetch(url);
      if (!response.ok) return false;
      return importFile([new File([await response.blob()], name)]);
    };
  }
  refreshPrompt(node);
}

app.registerExtension({
  name: 'SDMLX.LoadPrompt',
  setup: installSlotButtons,
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== TYPE) return;
    const proto = nodeType.prototype;
    const visible = proto.isWidgetVisible, layout = proto.getLayoutWidgets;
    if (visible) proto.isWidgetVisible = function(widget) {
      return widget.sdmlxPromptHidden ? false : visible.call(this, widget);
    };
    if (layout) proto.getLayoutWidgets = function(...args) {
      return layout.apply(this, args).filter(w => !w.sdmlxPromptHidden);
    };
    const created = proto.onNodeCreated, configured = proto.onConfigure;
    proto.onNodeCreated = function(...args) {
      const result = created?.apply(this, args);
      install(this);
      this.size = [Math.max(this.size?.[0] ?? 0, 360), 260];
      return result;
    };
    proto.onConfigure = function(...args) {
      const result = configured?.apply(this, args);
      install(this); // no resize on restore, no copies or overwritten values
      return result;
    };
    const changed = proto.onWidgetChanged;
    proto.onWidgetChanged = function(name, ...args) {
      const result = changed?.call(this, name, ...args);
      if (name === 'prompt') refreshPrompt(this);
      return result;
    };
  },
});
