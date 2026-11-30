import { app } from "../../../scripts/app.js";

const installed = new WeakSet();
const presetLabel = "Video size presets";
const ratios = [[16,9], [9,16], [4,3], [3,4], [1,1], [3,2], [2,3], [21,9], [9,21]];

// Choose the nearest legal two-stage size; a tie uses the smaller canvas.
const snap = value => 64 * Math.ceil(value / 64 - 0.5);

export function videoSizes(shortEdge) {
  return ratios.map(([x, y]) => {
    const scale = shortEdge / Math.min(x, y);
    return { ratio: x + ":" + y, width: snap(scale*x), height: snap(scale*y) };
  });
}

function isDriven(node, widget) {
  const input = node.getSlotFromWidget?.(widget) ?? node.inputs?.find(slot => slot.widget?.name === widget.name);
  return widget.disabled || widget.options?.disabled || input?.link != null || input?.links?.length;
}

function presetMenuEvent(node, event) {
  if (event) return event;
  // Nodes 2 invokes the widget without an event, including on keyboard activation.
  const selector = `[data-node-id="${CSS.escape(String(node.id))}"] [data-widget-name="${presetLabel}"] button`;
  const button = document.querySelector(selector);
  if (!button) return;
  const rect = button.getBoundingClientRect();
  return new MouseEvent("click", { clientX: rect.left + rect.width / 2, clientY: rect.bottom });
}

export function installVideoSizes(node) {
  if ((node.comfyClass ?? node.type) !== "SDMLX_LTX2Conditioning" || installed.has(node)) return;
  const find = name => node.widgets?.find(w => w.name === name);
  const width = find("width"), height = find("height");
  if (!width || !height) return;
  const open = (_value, canvas, _node, _pos, event) => {
    const editable = () => !isDriven(node, width) && !isDriven(node, height);
    const entries = editable() ? [720, 1080, 1440].map(shortEdge => ({
      content: shortEdge + "p", has_submenu:true,
      submenu: { options: videoSizes(shortEdge).map(size => ({
        content: (width.value === size.width && height.value === size.height ? "✓ " : "") +
          size.ratio + "   " + size.width + " × " + size.height,
        callback() {
          if (!editable()) return;
          const changes = [[width, size.width], [height, size.height]].filter(([w,v]) => w.value !== v);
          if (!changes.length) return;
          node.graph?.beforeChange?.();
          try {
            for (const [w, v] of changes) {
              const old = w.value;
              if (typeof w.setValue === "function") w.setValue(v, { node, canvas:canvas ?? app.canvas, e:event });
              else {
                w.value = v;
                w.callback?.(v, canvas ?? app.canvas, node);
                node.onWidgetChanged?.(w.name, v, old, w);
              }
            }
          } finally { node.graph?.afterChange?.(); }
          node.setDirtyCanvas?.(true, true);
        },
      })) },
    })) : [{content:"Width or height is controlled by an input", disabled:true}];
    const anchor = presetMenuEvent(node, event);
    new LiteGraph.ContextMenu(entries, { event:anchor, title:"Video size", className:"dark" });
  };
  const button = node.addWidget("button", presetLabel, null, open,
    { serialize:false });
  button.serialize = false;
  installed.add(node);
}

app.registerExtension({ name:"SDMLX.LTX2VideoSizes", nodeCreated:installVideoSizes, loadedGraphNode:installVideoSizes });
