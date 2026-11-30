import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const TARGETS = new Set(["SDMLX_LoadImageScale", "SDMLX_LoadImageAdvanced"]);
const INSTALLED = Symbol.for("sdmlx.imageBrowser");
const FOLDER_OPTIONS = Symbol.for("sdmlx.imageFolderOptions");
const LOCATION = "sdmlx_image_browser_folder";
let activeDialog;

export function referenceLocation(value) {
  if (typeof value !== 'string' || !value || value.endsWith(' [temp]')) return;
  const type = value.endsWith(' [output]') ? 'output' : 'input';
  const path = type === 'output' ? value.slice(0, -9) : value;
  const split = path.lastIndexOf('/');
  const item = {type, filename: path.slice(split + 1), subfolder: split < 0 ? '' : path.slice(0, split)};
  try { imageReference(item); return {type, subfolder: item.subfolder}; } catch { return; }
}

function validFolder(type, subfolder) {
  if (typeof subfolder !== 'string') return false;
  try { imageReference({type, subfolder, filename: 'folder-check.png'}); return true; } catch { return false; }
}

export function imageFolder(node) {
  const saved = node.properties?.[LOCATION];
  if (saved && ['input', 'output'].includes(saved.type) && validFolder(saved.type, saved[saved.type])) {
    return {type: saved.type, subfolder: saved[saved.type]};
  }
  return referenceLocation(node.widgets?.find(w => w.name === 'image')?.value)
    || {type: 'input', subfolder: ''};
}

export function rememberImageFolder(node, location) {
  if (!location || !validFolder(location.type, location.subfolder)) return;
  node.properties ??= {};
  const old = node.properties[LOCATION];
  const saved = {type: location.type};
  for (const kind of ['input', 'output']) {
    saved[kind] = validFolder(kind, old?.[kind]) ? old[kind] : '';
  }
  saved[location.type] = location.subfolder;
  if (JSON.stringify(old) === JSON.stringify(saved)) return;
  node.properties[LOCATION] = saved;
  node.graph?.incrementVersion?.();
  node.graph?.change?.();
}

// Classic combo arrows/menu need an array; keep native refresh/upload setters.
// Only options.values is scoped; never replace the reactive widget.value setter.
export function installFolderOptions(node) {
  if (!TARGETS.has(node.comfyClass || node.type)) return;
  const widget = node.widgets?.find(w => w.name === 'image');
  if (!widget || widget[FOLDER_OPTIONS]?.options === widget.options) return;
  const original = widget.options || {};
  let values = original.values;
  const options = {...original};
  const state = {options, add(value) {
    if (Array.isArray(values) && !values.includes(value)) values = [...values, value];
  }};
  Object.defineProperty(options, 'values', {enumerable: true, configurable: true,
    get() {
      const all = typeof values === 'function' ? values(widget, node) : values;
      if (!Array.isArray(all)) return all;
      const folder = imageFolder(node);
      return all.filter(value => {
        const item = referenceLocation(value);
        return item && item.type === folder.type && item.subfolder === folder.subfolder;
      });
    },
    set(value) { values = value; },
  });
  widget.options = options;
  const callback = widget.callback;
  widget.callback = function(value, ...args) {
    state.add(value);
    rememberImageFolder(node, referenceLocation(value));
    return callback?.call(this, value, ...args);
  };
  widget[FOLDER_OPTIONS] = state;
}

export function imageReference(item) {
  if (!item || !["input", "output"].includes(item.type)) throw new Error("Invalid image source.");
  const { filename, subfolder = "" } = item;
  if (typeof filename !== "string" || !filename || /[/\\\0]/.test(filename) ||
      typeof subfolder !== "string" || /[\\\0]/.test(subfolder) ||
      subfolder.startsWith("/") || subfolder.split("/").some(p => p === ".." || p === ".") ||
      /^[^/]*:/.test(subfolder)) throw new Error("Invalid image path.");
  return `${subfolder ? `${subfolder}/` : ""}${filename}${item.type === "output" ? " [output]" : ""}`;
}

export function imageViewURL(item, preview = false) {
  imageReference(item);
  const query = new URLSearchParams({filename: item.filename, subfolder: item.subfolder || "", type: item.type});
  return `${preview ? '/sdmlx/image-browser/thumbnail' : '/view'}?${query}`;
}

function imageIsLinked(node) {
  return node.inputs?.some(input => input.name === "image" &&
    (input.link != null || (input.links?.length ?? 0) > 0));
}

export function selectImage(node, item) {
  if (imageIsLinked(node)) throw new Error("Disconnect the image input before selecting a file.");
  const widget = node.widgets?.find(w => w.name === "image");
  if (!widget) throw new Error("The image field is unavailable.");
  const value = imageReference(item);
  const previous = widget.value;
  if (widget[FOLDER_OPTIONS]) widget[FOLDER_OPTIONS].add(value);
  else if (Array.isArray(widget.options?.values) && !widget.options.values.includes(value)) {
    widget.options.values = [...widget.options.values, value];
  }
  // Use the existing setter: Nodes2 and Mask Editor own its reactive state.
  widget.value = value;
  widget.callback?.(value);
  node.onWidgetChanged?.(widget.name, value, previous, widget);
  if (node.properties?.image === previous) node.properties.image = value;
  const index = node.widgets.indexOf(widget);
  if (Array.isArray(node.widgets_values)) node.widgets_values[index] = value;
  rememberImageFolder(node, {type: item.type, subfolder: item.subfolder || ''});
  node.graph?.setDirtyCanvas?.(true, true);
  return value;
}

export function installImageBrowser(node) {
  if (!TARGETS.has(node.comfyClass || node.type)) return;
  if (!node.widgets?.some(w => w.name === "image")) return;
  installFolderOptions(node);
  if (node[INSTALLED]) return;
  const button = node.addWidget("button", "Browse images", null,
    () => openImageBrowser(node), {serialize: false, canvasOnly: true});
  button.serialize = false;
  node[INSTALLED] = true;
  const configure = node.onConfigure;
  node.onConfigure = function(...args) {
    const result = configure?.apply(this, args);
    installFolderOptions(this);
    return result;
  };
}

// Nodes2's native media dropdown appends the global Generated gallery even
// when combo values are filtered. Bridge ONLY these two image dropdowns to
// Comfy's existing ContextMenu; do not patch Vue, the gallery or core nodes.
export function resolveImageDropdown(target) {
  const row = target?.closest?.('[data-testid="node-widget"]');
  const file = row?.querySelector('input[type="file"]');
  const button = row?.querySelector('button');
  if (!file || !button || target?.closest?.('button') !== button || button.disabled) return;
  const resolved = resolveImageFolder(file);
  if (resolved && globalThis.LiteGraph?.ContextMenu) return {...resolved, button};
}

const MENU_STYLE_ID = "sdmlx-image-menu-style";
const MENU_STYLE = `
  .litecontextmenu .litemenu-entry.sdmlx-menu-entry { display: flex; align-items: center; gap: 8px; }
  .litecontextmenu .sdmlx-menu-thumb { width: 36px; height: 36px; flex: none; object-fit: cover;
    border-radius: 4px; background: #181818; }
`;

// Small previews in the image combo menu (Nodes2 bridge and classic canvas).
// Only entries whose value is an image reference get one; text is unchanged,
// so Comfy's menu filter and keyboard selection keep working.
export function decorateImageMenu(root, values) {
  if (!root?.querySelectorAll) return 0;
  const allowed = values ? new Set(values) : undefined;
  const stamp = Date.now();
  let count = 0;
  for (const entry of root.querySelectorAll(".litemenu-entry")) {
    const value = entry.dataset?.value;
    if (allowed && !allowed.has(value)) continue;
    const location = referenceLocation(value);
    if (!location || entry.querySelector(".sdmlx-menu-thumb")) continue;
    const path = value.endsWith(" [output]") ? value.slice(0, -9) : value;
    const thumb = document.createElement("img");
    thumb.className = "sdmlx-menu-thumb"; thumb.alt = ""; thumb.loading = "lazy"; thumb.decoding = "async";
    thumb.src = api.apiURL(`${imageViewURL({...location, filename: path.slice(path.lastIndexOf("/") + 1)}, true)}&v=${stamp}`);
    entry.prepend(thumb); entry.classList.add("sdmlx-menu-entry");
    count++;
  }
  return count;
}

// The classic canvas opens its combo list itself. Decorate a newly added
// menu only while a Suite image node is current and the menu lists that
// node's image choices, never other menus.
export function decorateClassicImageMenu(menu) {
  const node = app.canvas?.current_node;
  if (!TARGETS.has(node?.comfyClass || node?.type)) return 0;
  const values = node.widgets?.find(w => w.name === "image")?.options?.values;
  if (!Array.isArray(values) || !values.length) return 0;
  return decorateImageMenu(menu, values);
}

export async function openImageDropdown(node, event, button) {
  const location = imageFolder(node), graph = node.graph;
  const widget = node.widgets.find(w => w.name === 'image'), value = widget.value;
  const ticket = Symbol(); node._sdmlxImageMenuTicket = ticket;
  const current = () => node._sdmlxImageMenuTicket === ticket && node.graph === graph
    && (!app.canvas?.graph || app.canvas.graph === graph)
    && widget.value === value && !imageIsLinked(node) && !widget.disabled
    && !widget.options?.disabled && JSON.stringify(imageFolder(node)) === JSON.stringify(location);
  let images = [], offset = 0;
  try {
    while (true) {
      const query = new URLSearchParams({...location, offset: String(offset), limit: '100'});
      const response = await api.fetchApi(`/sdmlx/image-browser?${query}`);
      if (!current()) return;
      if (!response.ok) {
        if (response.status === 404 && location.subfolder) {
          rememberImageFolder(node, {type: location.type, subfolder: ''});
          return openImageDropdown(node, event, button);
        }
        throw new Error(`Cannot list images (${response.status}).`);
      }
      const data = await response.json();
      if (!current()) return;
      images.push(...data.images); offset += data.images.length;
      if (offset >= data.total || !data.images.length) break;
    }
    if (!current()) return;
    const records = new Map(images.map(item => [imageReference(item), item]));
    const rect = button.getBoundingClientRect();
    const menuEvent = event.type === 'keydown'
      ? new MouseEvent('click', {clientX: rect.left, clientY: rect.bottom, view: window}) : event;
    const menu = new LiteGraph.ContextMenu([...records.keys(), null,
      {content: 'Browse images…', callback: () => openImageBrowser(node)}], {
      event: menuEvent, title: `${location.type}/${location.subfolder}`, className: 'dark',
      scale: Math.max(1, app.canvas?.ds?.scale ?? 1),
      async callback(value) {
        const item = records.get(value);
        if (!item || !current()) return;
        try {
          const response = await api.fetchApi(imageViewURL(item), {method: 'HEAD'});
          if (!current()) return;
          if (!response.ok) throw new Error('This image is unavailable. Refresh the folder.');
          selectImage(node, item);
        } catch (error) { console.warn('SDMLX image selection:', error); }
      },
    });
    decorateImageMenu(menu?.root, [...records.keys()]);
  } catch (error) {
    console.warn('SDMLX image folder:', error);
    if (current()) openImageBrowser(node);
  }
}

export function handleImageDropdownEvent(event) {
  if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
  if (event.type === 'keydown' && !['Enter', ' ', 'ArrowDown'].includes(event.key)) return;
  if (event.type !== 'keydown' && event.button !== 0) return;
  const match = resolveImageDropdown(event.target);
  if (!match) return;
  event.preventDefault(); event.stopImmediatePropagation();
  if (event.type !== 'pointerdown') return openImageDropdown(match.node, event, match.button);
}

// Nodes2 FormDropdownInput renders its upload input inside the folder label.
// Resolve only the two Suite image nodes in the currently displayed graph.
export function resolveImageFolder(target) {
  const label = target?.closest?.("label");
  const file = label?.querySelector('input[type="file"]');
  const row = label?.closest('[data-testid="node-widget"]');
  if (!file || !row || !label.querySelector('[class*="lucide--folder-search"]')) return;
  const host = row.closest('.lg-node[data-node-id]');
  if (!host || host.closest('[data-ghost="true"]')) return;
  const id = host.getAttribute('data-node-id').replace(/^(.*:)+/, '');
  const node = app.canvas?.graph?.getNodeById?.(id);
  if (!TARGETS.has(node?.comfyClass || node?.type)) return;
  const widget = node.widgets?.find(w => w.name === 'image');
  if (!widget || file.disabled || widget.disabled || widget.options?.disabled || imageIsLinked(node)) return;
  // Both supported nodes have exactly one image-upload combo. Never intercept
  // unrelated file controls should their UI grow another upload field.
  const files = host.querySelectorAll('[data-testid="node-widget"] input[type="file"]');
  if (files.length !== 1 || files[0] !== file) return;
  return {node, label, file};
}

export function handleImageFolderEvent(event) {
  if (event.type === 'keydown' && !['Enter', ' '].includes(event.key)) return;
  if (event.type !== 'keydown' && event.button !== 0) return;
  const resolved = resolveImageFolder(event.target);
  if (!resolved) return;
  event.preventDefault();
  event.stopImmediatePropagation();
  if (event.type !== 'pointerdown') openImageBrowser(resolved.node);
}

const PAGE = 48;
const SIZE_KEY = "sdmlx.imageBrowser.thumbSize";
const SIZE_MIN = 80, SIZE_MAX = 320, SIZE_DEFAULT = 150;

// A per-browser display preference only; the workflow never stores it.
function storedThumbSize() {
  try {
    const value = Number(globalThis.localStorage?.getItem(SIZE_KEY));
    if (value >= SIZE_MIN && value <= SIZE_MAX) return value;
  } catch {}
  return SIZE_DEFAULT;
}

function storeThumbSize(value) {
  try { globalThis.localStorage?.setItem(SIZE_KEY, String(value)); } catch {}
}

const BROWSER_STYLE = `
  .sdmlx-image-browser { --sdmlx-accent: #9bd37b; --sdmlx-line: var(--border-color, #4a4a4a);
    --sdmlx-field: var(--comfy-input-bg, #2b2b2b); --sdmlx-muted: var(--descrip-text, #9a9a9a);
    color-scheme: dark; color: var(--fg-color, #eee); background: var(--comfy-menu-bg, #202020);
    border: 1px solid var(--sdmlx-line); border-radius: 14px; box-shadow: 0 24px 64px #000a;
    width: min(1120px, 92vw); height: min(820px, 88vh); padding: 0; overflow: hidden;
    font: 14px/1.35 system-ui, -apple-system, sans-serif; }
  .sdmlx-image-browser[open] { display: flex; flex-direction: column; }
  .sdmlx-image-browser::backdrop { background: #000b; backdrop-filter: blur(2px); }
  .sdmlx-image-browser * { box-sizing: border-box; }
  .sdmlx-image-browser button, .sdmlx-image-browser input { font: inherit; color: inherit; }
  .sdmlx-image-browser button { cursor: pointer; }
  .sdmlx-image-browser button:disabled { opacity: .45; cursor: default; }
  .sdmlx-image-browser button:focus-visible, .sdmlx-image-browser input:focus-visible {
    outline: 2px solid var(--sdmlx-accent); outline-offset: 2px; }
  .sdmlx-image-browser header { display: flex; align-items: center; gap: 14px;
    padding: 14px 18px; border-bottom: 1px solid var(--sdmlx-line); }
  .sdmlx-image-browser h2 { margin: 0; font-size: 17px; font-weight: 600; white-space: nowrap; }
  .sdmlx-image-browser .sdmlx-spacer { flex: 1; }
  .sdmlx-image-browser .sdmlx-tabs { display: inline-flex; padding: 3px; gap: 2px;
    background: var(--sdmlx-field); border: 1px solid var(--sdmlx-line); border-radius: 9px; }
  .sdmlx-image-browser .sdmlx-tabs button { border: 0; background: none; border-radius: 6px;
    padding: 6px 16px; color: var(--sdmlx-muted); }
  .sdmlx-image-browser .sdmlx-tabs button:hover { color: inherit; }
  .sdmlx-image-browser .sdmlx-tabs button[aria-pressed="true"] { background: var(--sdmlx-accent);
    color: #111; font-weight: 600; }
  .sdmlx-image-browser .sdmlx-action { background: var(--sdmlx-field); border: 1px solid var(--sdmlx-line);
    border-radius: 8px; padding: 6px 12px; }
  .sdmlx-image-browser .sdmlx-action:hover:not(:disabled) { border-color: var(--sdmlx-accent); }
  .sdmlx-image-browser .sdmlx-close { background: none; border: 0; font-size: 20px; line-height: 1;
    padding: 4px 8px; border-radius: 6px; color: var(--sdmlx-muted); }
  .sdmlx-image-browser .sdmlx-close:hover { color: inherit; background: var(--sdmlx-field); }
  .sdmlx-image-browser .sdmlx-toolbar { display: flex; align-items: center; gap: 12px; flex-wrap: wrap;
    padding: 10px 18px; border-bottom: 1px solid var(--sdmlx-line); }
  .sdmlx-image-browser .sdmlx-crumbs { display: flex; align-items: center; flex-wrap: wrap; gap: 2px;
    flex: 1 1 260px; min-width: 0; }
  .sdmlx-image-browser .sdmlx-crumbs button { background: none; border: 0; border-radius: 6px;
    padding: 4px 7px; color: var(--sdmlx-muted); max-width: 220px; overflow: hidden;
    text-overflow: ellipsis; white-space: nowrap; }
  .sdmlx-image-browser .sdmlx-crumbs button:hover:not(:disabled) { color: inherit; background: var(--sdmlx-field); }
  .sdmlx-image-browser .sdmlx-crumbs button:disabled { opacity: 1; color: inherit; font-weight: 600; }
  .sdmlx-image-browser .sdmlx-crumbs span { color: var(--sdmlx-muted); opacity: .6; }
  .sdmlx-image-browser input[type="search"] { flex: 0 1 240px; min-width: 140px; padding: 6px 10px;
    background: var(--sdmlx-field); border: 1px solid var(--sdmlx-line); border-radius: 8px; }
  .sdmlx-image-browser .sdmlx-size { display: flex; align-items: center; gap: 6px; color: var(--sdmlx-muted); }
  .sdmlx-image-browser .sdmlx-size small { font-size: 11px; }
  .sdmlx-image-browser .sdmlx-size big { font-size: 16px; }
  .sdmlx-image-browser input[type="range"] { width: 110px; accent-color: var(--sdmlx-accent); }
  .sdmlx-image-browser .sdmlx-grid { --sdmlx-thumb: 150px; flex: 1; overflow: auto; padding: 16px 18px;
    display: grid; align-content: start; gap: 14px;
    grid-template-columns: repeat(auto-fill, minmax(var(--sdmlx-thumb), 1fr)); }
  .sdmlx-image-browser .sdmlx-card { display: flex; flex-direction: column; gap: 6px; min-width: 0; padding: 6px;
    background: none; border: 1px solid transparent; border-radius: 10px; text-align: left; }
  .sdmlx-image-browser .sdmlx-card:hover { background: var(--sdmlx-field); border-color: var(--sdmlx-line); }
  .sdmlx-image-browser .sdmlx-tile { position: relative; width: 100%; aspect-ratio: 1; display: grid;
    place-items: center; overflow: hidden; border-radius: 7px; background: #151515; }
  .sdmlx-image-browser .sdmlx-tile img { width: 100%; height: 100%; object-fit: contain; }
  .sdmlx-image-browser .sdmlx-folders { grid-column: 1 / -1; display: flex; flex-wrap: wrap; gap: 8px; padding: 0 6px; }
  .sdmlx-image-browser .sdmlx-folder { display: inline-flex; align-items: center; gap: 8px; max-width: 260px;
    padding: 7px 12px; background: var(--sdmlx-field); border: 1px solid var(--sdmlx-line); border-radius: 8px; }
  .sdmlx-image-browser .sdmlx-folder:hover { border-color: var(--sdmlx-accent); }
  .sdmlx-image-browser .sdmlx-folder span:last-child { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .sdmlx-image-browser .sdmlx-name { font-size: 12px; color: var(--sdmlx-muted); overflow: hidden;
    text-overflow: ellipsis; white-space: nowrap; }
  .sdmlx-image-browser .sdmlx-card.sdmlx-current { border-color: var(--sdmlx-accent);
    background: color-mix(in srgb, var(--sdmlx-accent) 12%, transparent); }
  .sdmlx-image-browser .sdmlx-current .sdmlx-name { color: var(--sdmlx-accent); font-weight: 600; }
  .sdmlx-image-browser .sdmlx-current .sdmlx-tile::after { content: "✓"; position: absolute; top: 6px; right: 6px;
    width: 22px; height: 22px; display: grid; place-items: center; border-radius: 50%;
    background: var(--sdmlx-accent); color: #111; font-weight: 700; font-size: 13px; }
  .sdmlx-image-browser .sdmlx-item { position: relative; min-width: 0; }
  .sdmlx-image-browser .sdmlx-item > .sdmlx-card { width: 100%; }
  .sdmlx-image-browser .sdmlx-trash { position: absolute; top: 11px; right: 11px; width: 24px; height: 24px;
    display: grid; place-items: center; padding: 0; border: 0; border-radius: 50%; background: #000b;
    color: #fff; font-size: 12px; opacity: 0; transition: opacity .12s, background .12s; }
  .sdmlx-image-browser .sdmlx-item:hover .sdmlx-trash, .sdmlx-image-browser .sdmlx-trash:focus-visible { opacity: 1; }
  .sdmlx-image-browser .sdmlx-trash:hover { background: #d9534f; }
  .sdmlx-image-browser .sdmlx-confirm { position: absolute; inset: 6px 6px auto 6px; aspect-ratio: 1;
    display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 8px;
    border-radius: 7px; background: #000d; text-align: center; padding: 8px; font-size: 13px; }
  .sdmlx-image-browser .sdmlx-confirm div { display: flex; gap: 6px; flex-wrap: wrap; justify-content: center; }
  .sdmlx-image-browser .sdmlx-confirm button { border: 1px solid var(--sdmlx-line); border-radius: 6px;
    padding: 4px 10px; background: var(--sdmlx-field); }
  .sdmlx-image-browser .sdmlx-confirm .sdmlx-danger { background: #d9534f; border-color: #d9534f; color: #fff; }
  .sdmlx-image-browser .sdmlx-peek { position: fixed; z-index: 10; pointer-events: none; display: none;
    flex-direction: column; gap: 6px; padding: 8px; border-radius: 10px; background: #111;
    border: 1px solid var(--sdmlx-line); box-shadow: 0 16px 48px #000c; }
  .sdmlx-image-browser .sdmlx-peek.sdmlx-show { display: flex; }
  .sdmlx-image-browser .sdmlx-peek img { display: block; max-width: min(46vw, 640px); max-height: 66vh;
    min-width: 120px; min-height: 120px; object-fit: contain; border-radius: 6px; background: #181818; }
  .sdmlx-image-browser .sdmlx-peek span { order: -1; font-size: 12px; color: var(--sdmlx-muted);
    overflow-wrap: anywhere; }
  .sdmlx-image-browser .sdmlx-peek [hidden] {display:none}
  .sdmlx-image-browser .sdmlx-text-preview, .sdmlx-image-browser .sdmlx-peek-text {
    white-space:pre-wrap;overflow-wrap:anywhere;margin:0;padding:10px;text-align:left;font:inherit}
  .sdmlx-image-browser .sdmlx-text-preview {align-self:start;justify-self:stretch;overflow:hidden;max-height:100%}
  .sdmlx-image-browser .sdmlx-peek-text {max-width:min(46vw,640px);max-height:66vh;overflow:hidden}
  .sdmlx-image-browser .sdmlx-more { grid-column: 1 / -1; justify-self: center; margin: 4px 0 8px; }
  .sdmlx-image-browser footer { display: flex; align-items: center; gap: 10px; padding: 8px 18px;
    border-top: 1px solid var(--sdmlx-line); color: var(--sdmlx-muted); font-size: 12px; }
  .sdmlx-image-browser .sdmlx-status { flex: 1; min-height: 16px; }
  .sdmlx-image-browser.sdmlx-with-prompt-preview[open] { display:grid;
    grid-template: "header header" auto "nav nav" auto "gallery choices" minmax(0,1fr) "footer footer" auto
      / minmax(200px,32%) minmax(0,1fr); }
  .sdmlx-with-prompt-preview > header {grid-area:header}
  .sdmlx-with-prompt-preview > nav {grid-area:nav}
  .sdmlx-with-prompt-preview > .sdmlx-grid {grid-area:gallery;min-width:0}
  .sdmlx-with-prompt-preview > footer {grid-area:footer}
  .sdmlx-with-prompt-preview .sdmlx-peek.sdmlx-show {display:none}
  .sdmlx-with-prompt-preview .sdmlx-current:not([aria-pressed="true"]) .sdmlx-tile::after {display:none}
  .sdmlx-with-prompt-preview .sdmlx-current:not([aria-pressed="true"]) {border-color:transparent;background:none}
  .sdmlx-with-prompt-preview .sdmlx-card[aria-pressed="true"] {border-color:var(--sdmlx-accent)}
  .sdmlx-with-prompt-preview .sdmlx-card[aria-pressed="true"] .sdmlx-tile::after {
    content:"✓";position:absolute;top:6px;right:6px;background:var(--sdmlx-accent);
    color:#111;border-radius:50%;padding:1px 5px}
  .sdmlx-with-prompt-preview .sdmlx-item:has([aria-pressed="true"]) .sdmlx-trash {visibility:hidden}
  .sdmlx-image-browser .sdmlx-prompt-preview {grid-area:choices;min-height:0;display:flex;
    flex-direction:column;border-left:1px solid var(--sdmlx-line)}
  .sdmlx-prompt-preview header strong {flex:1;overflow-wrap:anywhere}
  .sdmlx-prompt-preview .sdmlx-prompt-list {overflow:auto;min-height:0;display:grid;
    grid-template-columns:minmax(0,1fr);align-content:start;gap:10px;padding:12px}
  .sdmlx-prompt-preview .sdmlx-card {padding:12px;border-color:var(--sdmlx-line)}
  .sdmlx-prompt-preview .sdmlx-text-preview {max-height:none;padding:0;overflow:visible;
    white-space:pre-wrap;overflow-wrap:anywhere;font-size:15px;line-height:1.5}
  @media (max-width:720px) {
    .sdmlx-image-browser.sdmlx-with-prompt-preview[open] {grid-template:
      "header" auto "nav" auto "gallery" minmax(80px,1fr) "choices" minmax(120px,2fr) "footer" auto / 1fr}
    .sdmlx-image-browser .sdmlx-prompt-preview {border-left:0;border-top:1px solid var(--sdmlx-line)}
  }
`;

export function openImageBrowser(node) {
  const widget = node.widgets.find(w => w.name === "image");
  const upload = node.widgets.find(w => w.type === 'button' && w.options?.canvasOnly &&
    w.value === 'image' && typeof w.callback === 'function');
  return openFileBrowser({
    title: "Browse images", noun: "image", sources: [["input", "Input"], ["output", "Output"]],
    initial: imageFolder(node),
    folderFor(type) {
      const saved = node.properties?.[LOCATION]?.[type];
      return validFolder(type, saved) ? saved : '';
    },
    remember: (type, subfolder) => rememberImageFolder(node, {type, subfolder}),
    selected: () => widget?.value,
    listURL: query => `/sdmlx/image-browser?${query}`,
    setupHeader({dialog, action}) {
      if (upload) action("Upload image…", () => {
        if (imageIsLinked(node) || node.isUploading) return;
        dialog.close();
        upload.callback.call(upload);
      });
    },
    async select(item, {signal, current}) {
      const oldValue = widget?.value, graph = node.graph;
      const response = await api.fetchApi(imageViewURL(item), {method: "HEAD", signal});
      if (!current()) return false;
      if (!response.ok) throw new Error(response.status === 404 ? "This image no longer exists. Refresh the folder." : `Image unavailable (${response.status}).`);
      if (node.graph !== graph || widget?.value !== oldValue) throw new Error("The node changed. Select the image again.");
      selectImage(node, item);
      return true;
    },
  });
}

// Both loaders use this gallery. The caller supplies its library and import action.
export function openFileBrowser(config) {
  activeDialog?.close();
  const dialog = document.createElement("dialog");
  activeDialog = dialog;
  dialog.className = "sdmlx-image-browser";
  dialog.setAttribute("aria-label", config.title);
  const style = document.createElement("style");
  style.textContent = BROWSER_STYLE;
  dialog.append(style);
  const make = (tag, text, parent = dialog, className) => {
    const el = document.createElement(tag);
    if (text) el.textContent = text;
    if (className) el.className = className;
    parent.append(el);
    return el;
  };
  const button = (label, action, parent, className) => {
    const el = make("button", label, parent, className);
    el.type = "button";
    if (action) el.addEventListener("click", action);
    return el;
  };

  const header = make("header");
  make("h2", config.heading || config.title, header);
  const tabs = make("div", null, header, "sdmlx-tabs");
  tabs.setAttribute("role", "group"); tabs.setAttribute("aria-label", "Source");
  const sources = {};
  for (const [value, label] of config.sources) {
    sources[value] = button(label, () => switchSource(value), tabs);
  }
  make("div", null, header, "sdmlx-spacer");
  const onOpen = config.setupHeader({
    dialog, header, action: (label, callback) => button(label, callback, header, "sdmlx-action"),
    chooseFile: file => choose({file}, view),
  });
  const close = button("✕", () => dialog.close(), header, "sdmlx-close");
  close.setAttribute("aria-label", "Close"); close.title = "Close";

  const toolbar = make("nav", null, dialog, "sdmlx-toolbar");
  const crumbs = make("div", null, toolbar, "sdmlx-crumbs");
  crumbs.setAttribute("aria-label", "Folder");
  const search = make("input", null, toolbar);
  search.type = "search"; search.placeholder = "Search here and in subfolders";
  search.setAttribute("aria-label", `Search ${config.noun}s`); search.maxLength = 256;
  const sizer = make("label", null, toolbar, "sdmlx-size");
  sizer.title = "Preview size";
  make("small", "▣", sizer);
  const size = make("input", null, sizer);
  size.type = "range"; size.min = String(SIZE_MIN); size.max = String(SIZE_MAX); size.step = "10";
  size.setAttribute("aria-label", "Preview size");
  make("big", "▣", sizer);
  const refresh = button("↻", () => load({forceRefresh: true}), toolbar, "sdmlx-action");
  refresh.setAttribute("aria-label", "Refresh"); refresh.title = "Refresh";

  const grid = make("div", null, dialog, "sdmlx-grid");
  // Hover shows the whole image (uncropped, original file) beside its card.
  const peek = make("div", null, dialog, "sdmlx-peek");
  peek.setAttribute("aria-hidden", "true");
  const peekImage = make("img", null, peek), peekLabel = make("span", "", peek);
  const peekText = make("pre", null, peek, "sdmlx-peek-text");
  let peekTimer, peekCard;
  function hidePeek() {
    clearTimeout(peekTimer); peekCard = undefined;
    peek.className = "sdmlx-peek"; peekImage.removeAttribute?.("src");
  }
  function placePeek() {
    if (!peekCard || !peekCard.isConnected) return hidePeek();
    const card = peekCard.getBoundingClientRect(), box = peek.getBoundingClientRect(), gap = 12;
    const room = window.innerWidth - card.right - gap;
    let left = room >= box.width ? card.right + gap : card.left - gap - box.width;
    left = Math.max(8, Math.min(left, window.innerWidth - box.width - 8));
    const top = Math.max(8, Math.min(card.top, window.innerHeight - box.height - 8));
    peek.style.left = `${left}px`; peek.style.top = `${top}px`;
  }
  function showPeek(card, item) {
    hidePeek(); peekCard = card;
    peekTimer = setTimeout(() => {
      if (peekCard !== card) return;
      peekLabel.textContent = item.filename;
      const text = item.error ?? item.preview;
      peekImage.hidden = text !== undefined;
      peekText.hidden = text === undefined;
      if (text !== undefined) {
        peekText.textContent = text || "Empty text file";
        peek.className = "sdmlx-peek sdmlx-show"; placePeek();
        return;
      }
      peekImage.onload = () => {
        if (peekCard !== card) return;
        peekLabel.textContent = `${item.filename} · ${peekImage.naturalWidth} × ${peekImage.naturalHeight}`;
        placePeek();
      };
      peekImage.alt = item.filename;
      peekImage.src = api.apiURL(`${imageViewURL(item)}&v=${listing}`);
      peek.className = "sdmlx-peek sdmlx-show"; placePeek();
    }, 450);
  }
  grid.addEventListener("scroll", hidePeek);
  const footer = make("footer");
  const status = make("div", null, footer, "sdmlx-status"); status.setAttribute("role", "status");
  const page = make("span", "", footer);

  const applySize = value => {
    size.value = String(value);
    grid.style?.setProperty?.("--sdmlx-thumb", `${value}px`);
  };
  applySize(storedThumbSize());
  size.addEventListener("input", () => { applySize(Number(size.value)); storeThumbSize(size.value); });

  const initial = config.initial;
  let source = initial.type, folder = initial.subfolder, offset = 0, total = 0;
  // `view` changes whenever the listed folder/search changes; cards and
  // responses of an older view must never select or render.
  // Comfy reuses output names (ComfyUI_00012_.png) after files are trashed, and
  // the page's image cache keys on the URL alone. A per-listing stamp keeps a
  // reused name from showing the old picture.
  let listing = Date.now();
  let view = 0, controller, timer, selection, more, observer;

  function showSource() {
    for (const [value, el] of Object.entries(sources)) el.setAttribute("aria-pressed", String(value === source));
  }
  function showPath() {
    crumbs.replaceChildren();
    const parts = folder ? folder.split("/") : [];
    const go = target => () => { if (target !== folder) { folder = target; load(); } };
    const rootCrumb = button(sources[source].textContent, go(""), crumbs);
    rootCrumb.disabled = !parts.length;
    parts.forEach((part, index) => {
      make("span", "›", crumbs);
      const crumb = button(part, go(parts.slice(0, index + 1).join("/")), crumbs);
      crumb.title = part; crumb.disabled = index === parts.length - 1;
    });
  }
  function switchSource(value) {
    if (value === source) return;
    source = value; folder = config.folderFor(value);
    load();
  }
  function countLabel() {
    const noun = config.noun;
    return total ? `${offset < total ? `${offset} of ` : ""}${total} ${noun}${total === 1 ? "" : "s"}` : `No ${noun}s here`;
  }

  search.addEventListener("input", () => {
    clearTimeout(timer);
    // Immediately invalidate old requests/cards during the debounce window.
    view++; controller?.abort(); selection?.abort(); observer?.disconnect(); hidePeek(); grid.replaceChildren();
    timer = setTimeout(() => load(), 180);
  });
  // A click on the dimmed backdrop closes the browser. Backdrop clicks target
  // the dialog itself, outside its box; both press and release must be there
  // so a drag that starts inside (search text, slider) never closes it.
  const onBackdrop = event => {
    if (event.target !== dialog) return false;
    const box = dialog.getBoundingClientRect();
    return event.clientX < box.left || event.clientX > box.right ||
      event.clientY < box.top || event.clientY > box.bottom;
  };
  let backdropPress = false;
  dialog.addEventListener("pointerdown", event => { backdropPress = onBackdrop(event); });
  dialog.addEventListener("click", event => {
    if (backdropPress && onBackdrop(event)) dialog.close();
    backdropPress = false;
  });
  dialog.addEventListener("close", () => {
    view++; clearTimeout(timer); controller?.abort(); selection?.abort(); observer?.disconnect(); hidePeek(); dialog.remove();
    if (activeDialog === dialog) activeDialog = undefined;
  }, {once: true});

  async function choose(item, ticket, card) {
    if (ticket !== view || !dialog.open) return;
    selection?.abort();
    const request = new AbortController();
    selection = request;
    const current = () => ticket === view && dialog.open && !request.signal.aborted;
    try {
      status.textContent = `Opening ${config.noun}…`;
      const cancel = () => {
        if (current()) { status.textContent = ""; request.abort(); card?.focus(); }
      };
      const applied = await config.select(item, {dialog, signal:request.signal, source, current, card, cancel, status});
      if (current() && applied) dialog.close();
      else if (current()) status.textContent = "";
    } catch (error) {
      if (current() && error.name !== "AbortError") status.textContent = error.message;
    } finally { if (selection === request) selection = undefined; }
  }

  async function trash(item, wrapper, ticket) {
    if (ticket !== view || !dialog.open) return;
    try {
      status.textContent = "Moving to Trash…";
      const textFile = item.preview !== undefined || item.error !== undefined;
      const endpoint = textFile ? "/sdmlx/prompt-browser/trash" : "/sdmlx/image-browser/trash";
      const body = textFile ? {library:source, path:item.path} : {type:item.type, subfolder:item.subfolder || "", filename:item.filename};
      const response = await api.fetchApi(endpoint, {method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(body)});
      if (ticket !== view || !dialog.open) return;
      if (!response.ok) {
        const text = await response.text?.().catch(() => "");
        throw new Error(text || `Could not move the image to the Trash (${response.status}).`);
      }
      hidePeek(); wrapper.remove();
      total = Math.max(0, total - 1); offset = Math.max(0, offset - 1);
      status.textContent = `Moved ${item.filename} to the Trash.`;
      page.textContent = countLabel();
    } catch (error) {
      if (ticket === view) status.textContent = error.message;
    }
  }

  function askTrash(item, wrapper, ticket) {
    if (wrapper.querySelector?.(".sdmlx-confirm")) return;
    hidePeek();
    const confirm = make("div", null, wrapper, "sdmlx-confirm");
    confirm.setAttribute("role", "alertdialog");
    make("span", "Move to Trash?", confirm);
    const actions = make("div", null, confirm);
    const yes = button("Move to Trash", () => { confirm.remove(); trash(item, wrapper, ticket); }, actions, "sdmlx-danger");
    button("Keep", () => confirm.remove(), actions);
    yes.focus?.();
  }

  function card(parent, label, className) {
    const el = button("", null, parent, `sdmlx-card ${className}`);
    const tile = make("div", null, el, "sdmlx-tile");
    make("div", label, el, "sdmlx-name");
    return {el, tile};
  }

  async function load({append = false, forceRefresh = false} = {}) {
    clearTimeout(timer); controller?.abort(); controller = new AbortController();
    observer?.disconnect(); more?.remove(); more = undefined;
    if (!append) { view++; selection?.abort(); hidePeek(); offset = 0; listing = Date.now(); grid.replaceChildren(); grid.scrollTop = 0; }
    const ticket = view, signal = controller.signal;
    showSource(); showPath();
    status.textContent = `Loading ${config.noun}s…`;
    const query = new URLSearchParams({type: source, subfolder: folder, q: search.value, offset: String(offset), limit: String(PAGE)});
    if (forceRefresh) query.set('refresh', '1');
    try {
      const response = await api.fetchApi(config.listURL(query), {signal});
      if (ticket !== view || signal.aborted || !dialog.open) return;
      if (!response.ok) {
        if (response.status === 404 && folder) { folder = ''; return load(); }
        throw new Error(`Cannot open this folder (${response.status}). Choose another folder or refresh.`);
      }
      const data = await response.json();
      if (ticket !== view || signal.aborted || !dialog.open) return;
      config.remember(source, folder);
      if (offset > 0 && offset >= data.total) return load();
      // Folders stay compact chips in their own row; only image previews scale.
      if (!append && data.directories.length) {
        const row = make("div", null, grid, "sdmlx-folders");
        for (const subfolder of data.directories) {
          const name = subfolder.split("/").pop();
          const el = button("", () => { folder = subfolder; load(); }, row, "sdmlx-folder");
          make("span", "📁", el); make("span", name, el); el.title = name;
        }
      }
      const selected = config.selected();
      for (const item of data.images) {
        const reference = imageReference(item);
        const label = search.value.trim() ? item.path || [item.subfolder, item.filename].filter(Boolean).join("/") : item.filename;
        const wrapper = make("div", null, grid, "sdmlx-item");
        const {el, tile} = card(wrapper, label, reference === selected ? "sdmlx-current" : "sdmlx-image");
        // No title/aria-label: browser and Comfy tooltips would cover the
        // large preview. The card's visible name already labels the button.
        el.sdmlxReference = reference;
        el.addEventListener("click", () => { hidePeek(); choose(item, ticket, el); });
        el.addEventListener("mouseenter", () => showPeek(el, item));
        el.addEventListener("mouseleave", hidePeek);
        if (reference === selected) el.setAttribute("aria-current", "true");
        else {
          // The image the node uses cannot be trashed from here.
          const remove = button("✕", () => askTrash(item, wrapper, ticket), wrapper, "sdmlx-trash");
          remove.title = "Move to Trash"; remove.setAttribute("aria-label", `Move ${item.filename} to Trash`);
        }
        if (item.preview !== undefined || item.error !== undefined) {
          make("span", item.error || item.preview || "Empty text file", tile, "sdmlx-text-preview");
          el.disabled = Boolean(item.error);
          continue;
        }
        const thumbnail = make("img", null, tile); thumbnail.loading = "lazy";
        thumbnail.decoding = "async";
        thumbnail.alt = item.filename;
        thumbnail.src = api.apiURL(`${imageViewURL(item, true)}&v=${listing}`);
        thumbnail.addEventListener("error", () => { thumbnail.alt = `Preview unavailable: ${item.filename}`; }, {once: true});
      }
      total = data.total; offset += data.images.length;
      const folders = data.directories.length;
      status.textContent = data.warnings.length ? "Some folders could not be read." : "";
      page.textContent = !total && folders ? `${folders} folder${folders === 1 ? "" : "s"}` : countLabel();
      if (offset < total && data.images.length) {
        // Scrolling to the end loads the next page; the button stays as a
        // fallback for keyboards and hosts without IntersectionObserver.
        more = button("Load more", () => load({append: true}), grid, "sdmlx-action sdmlx-more");
        if (globalThis.IntersectionObserver) {
          observer = new IntersectionObserver(entries => {
            if (entries.some(entry => entry.isIntersecting)) load({append: true});
          }, {root: grid, rootMargin: "300px"});
          observer.observe(more);
        }
      }
    } catch (error) {
      if (ticket === view && error.name !== "AbortError") { status.textContent = error.message; page.textContent = ""; }
    }
  }
  document.body.append(dialog); dialog.showModal(); search.focus(); load(); onOpen?.();
  return dialog;
}

app.registerExtension({
  name: "SDMLX.ImageBrowser", nodeCreated: installImageBrowser, loadedGraphNode: installImageBrowser,
  setup() {
    for (const type of ['pointerdown', 'click', 'keydown']) {
      document.addEventListener(type, handleImageFolderEvent, true);
      document.addEventListener(type, handleImageDropdownEvent, true);
    }
    const annotate = () => {
      for (const file of document.querySelectorAll('.lg-node input[type="file"]')) {
        const match = resolveImageFolder(file);
        if (!match) continue;
        match.label.title = 'Browse images';
        match.file.setAttribute('aria-label', 'Browse images');
      }
    };
    // Vue replaces widget DOM on workflow/renderer switches. No retained node
    // references, no Vue internals, and no changes to native Comfy nodes.
    new MutationObserver(annotate).observe(document.body, {childList: true, subtree: true});
    annotate();
    if (!document.getElementById(MENU_STYLE_ID)) {
      const style = document.createElement("style");
      style.id = MENU_STYLE_ID; style.textContent = MENU_STYLE;
      document.head.append(style);
    }
    new MutationObserver(records => {
      for (const record of records) for (const added of record.addedNodes) {
        if (added.classList?.contains("litecontextmenu")) decorateClassicImageMenu(added);
      }
    }).observe(document.body, {childList: true});
  },
});
