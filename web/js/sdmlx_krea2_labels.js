import { app } from "../../../scripts/app.js";

const PATCH = "SDMLXKrea2EditModelPatch";
const VERSION = "sdmlx_identity_layout";
const EXTERNAL = "External loader (existing workflows)";
const INPUT_ORDER = ["model", "vae", "source_image", "source_image_b", "target_latent",
  "source_latent", "source_latent_b", "ref_boost_a", "ref_boost", "ref_boost_mask",
  "fit_mode", "lora_name", "boost_by_image", "lora_strength"];
const LABELS = {
  SDMLXKrea2EditGroundedEncode: { image: "image 1", image_b: "image 2" },
  [PATCH]: {
    model: "sdmlx_model", vae: "vae", source_image: "image 1", source_image_b: "image 2",
    target_latent: "target latent", source_latent: "latent image 1", source_latent_b: "latent image 2",
    ref_boost_a: "img_1_boost", ref_boost: "img_2_boost", ref_boost_mask: "image 2 boost mask",
    lora_name: "lora",
  },
};

function update(node, type) {
  const labels = LABELS[type];
  if (!labels) return;
  if (type === PATCH) {
    node.inputs?.sort((a, b) => {
      const rank = name => INPUT_ORDER.includes(name) ? INPUT_ORDER.indexOf(name) : 100;
      return rank(a.name) - rank(b.name);
    });
    for (const [slot, input] of (node.inputs ?? []).entries()) {
      const link = node.graph?.links?.[input.link];
      if (link) link.target_slot = slot;
    }
    node.properties ??= {};
    node.properties[VERSION] = 1;
    const marker = node.widgets?.find(w => w.name === "boost_by_image");
    if (marker) {
      marker.hidden = true;
      marker.options ??= {};
      marker.options.hidden = true;
      marker.computeSize = () => [0, -4];
      marker.type = "hidden";
    }
  }
  for (const item of [...(node.inputs ?? []), ...(node.widgets ?? [])]) {
    const label = labels[item.name];
    if (label) { item.label = label; item.localized_name = label; }
  }
}

// Remap serialized values BEFORE LiteGraph assigns them by widget index.
// API keys stay stable; one-reference legacy boosts need their names swapped.
function migrate(info) {
  if (!info) return info;
  if (info.properties?.[VERSION]) {
    // Strength was appended, never inserted before the hidden boost marker.
    const values = info.widgets_values;
    if (Array.isArray(values) && values.length === 5) {
      return { ...info, widgets_values: [...values, 1] };
    }
    return info;
  }
  const inputs = (info.inputs ?? []).map(input => ({ ...input,
    ...(input.widget ? { widget: { ...input.widget } } : {}) }));
  const connected = name => inputs.some(i => i.name === name && i.link != null);
  const pixel = connected("source_image") && connected("vae");
  const two = connected(pixel ? "source_image_b" : "source_latent_b");
  const values = info.widgets_values;
  const old = Array.isArray(values)
    ? { ref_boost: values[0] ?? 1, ref_boost_a: values[1] ?? 1, fit_mode: values[2] ?? "fit" }
    : { ref_boost: 1, ref_boost_a: 1, fit_mode: "fit", ...values };
  if (!two) for (const input of inputs) {
    const renamed = input.name === "ref_boost" ? "ref_boost_a"
      : input.name === "ref_boost_a" ? "ref_boost" : null;
    if (renamed) {
      input.name = renamed;
      if (input.widget) input.widget.name = renamed;
    }
  }
  return { ...info, inputs,
    properties: { ...info.properties, [VERSION]: 1 },
    widgets_values: [two ? old.ref_boost_a : old.ref_boost,
      two ? old.ref_boost : old.ref_boost_a, old.fit_mode, EXTERNAL, true, 1] };
}

app.registerExtension({
  name: "SDMLX.Krea2IdentityLabels",
  // Reconcile after graph links have been restored, including nested graphs.
  loadedGraphNode(node) { update(node, node.comfyClass ?? node.type); },
  beforeRegisterNodeDef(nodeType, nodeData) {
    const type = nodeData.name;
    if (!LABELS[type]) return;
    if (type === PATCH) {
      const configure = nodeType.prototype.configure;
      nodeType.prototype.configure = function (info, ...args) {
        return configure?.call(this, migrate(info), ...args);
      };
    }
    for (const hook of ["onNodeCreated", "onConfigure"]) {
      const previous = nodeType.prototype[hook];
      nodeType.prototype[hook] = function (...args) {
        const result = previous?.apply(this, args);
        update(this, type);
        return result;
      };
    }
  },
});
