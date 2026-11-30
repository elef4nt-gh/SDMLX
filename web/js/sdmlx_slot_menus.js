import { app } from "../../../scripts/app.js";

// Nodes2's LGraphNode.vue routes contextmenu straight to showNodeOptions,
// skipping the existing LiteGraph slot menu. Restore only the Suite boundary.
export function resolveSlotTarget(target) {
  const slotElement = target?.closest?.('.lg-slot');
  const dot = slotElement?.querySelector('[data-slot-key]');
  const host = slotElement?.closest('.lg-node[data-node-id]');
  if (!host || host.closest('[data-ghost="true"]') || !dot) return;
  const key = dot.getAttribute('data-slot-key');
  const match = /^(.*)-(in|out)-(\d+)$/.exec(key ?? '');
  if (!match) return;
  const hostId = host.getAttribute('data-node-id');
  if (match[1] !== hostId) return;
  const canvas = app.canvas;
  const node = canvas?.graph?.getNodeById?.(hostId.replace(/^(.*:)+/, ''));
  if (!/^SDMLX/.test(node?.comfyClass || node?.type || '')) return;
  const input = match[2] === 'in', index = Number(match[3]);
  const slot = (input ? node.inputs : node.outputs)?.[index];
  if (!slot || slot.socketless || slot.widget?.socketless) return;
  const position = input ? node.getInputPos?.(index) : node.getOutputPos?.(index);
  if (!position || !position.every(Number.isFinite)) return;
  // Native context-menu hit testing must agree with DOM ownership. Never open
  // an adjacent slot's menu on stale layouts/dynamic sockets/subgraph switches.
  const hit = node.getSlotInPosition?.(...position);
  if (hit?.slot !== index || (input ? hit.input : hit.output) !== slot) return;
  if (typeof canvas.processContextMenu !== 'function') return;
  return {canvas, node, position, key};
}

export function installSlotMenus(document) {
  let lastMenu;
  const handle = event => {
    const ctrlClick = event.ctrlKey && event.button === 0 && !event.altKey && !event.shiftKey;
    if (event.type !== 'contextmenu' && !ctrlClick) return;
    const resolved = resolveSlotTarget(event.target);
    if (!resolved) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    // Do not start Nodes2's link drag for macOS control-click.
    if (event.type === 'pointerdown') return;
    const {canvas, node, position, key} = resolved;
    // macOS may emit both contextmenu and click for the same gesture.
    if (lastMenu?.node === node && lastMenu.key === key &&
        lastMenu.type !== event.type && event.timeStamp - lastMenu.time < 300) return;
    lastMenu = {node, key, type:event.type, time:event.timeStamp};
    canvas.adjustMouseEvent?.(event);
    event.canvasX = position[0];
    event.canvasY = position[1];
    canvas.processContextMenu(node, event);
  };
  for (const type of ['pointerdown', 'click', 'contextmenu']) {
    document.addEventListener(type, handle, true);
  }
}

app.registerExtension({name:'SDMLX.SlotMenus', setup(){installSlotMenus(document);}});
