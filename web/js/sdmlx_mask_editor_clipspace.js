import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

const PATCH_MARK = Symbol.for("sdmlx.maskEditorClipspaceUpload");
const WIDGET_PATCH_MARK = Symbol.for("sdmlx.maskEditorClipspaceWidget");
// Confirmed upload refs are available before either old or new frontend writes
// the widget. Bound this small session cache; never retain blobs or responses.
const uploadedReferences = new Map();
const MASK_EDITOR_LAYER =
  /^clipspace-(?:painted-masked|painted|paint|mask)-\d+\.png$/;
const MASK_EDITOR_WIDGET_VALUE =
  /^(clipspace-(?:painted-masked|painted|paint|mask)-\d+(?: \(\d+\))?\.png)(?: \[(input|output|temp)\])?$/;

function maskEditorWidgetReference(value) {
  if (typeof value !== "string") {
    return null;
  }

  const match = MASK_EDITOR_WIDGET_VALUE.exec(value);
  if (!match) {
    return null;
  }
  return { filename: match[1], type: match[2] || "input" };
}

export function canonicalMaskEditorWidgetValue(value, images) {
  const selected = maskEditorWidgetReference(value);
  if (!selected || !Array.isArray(images)) {
    return value;
  }

  const serverReference = images.find(
    (image) =>
      image?.filename === selected.filename &&
      (image.type || "input") === selected.type &&
      image?.subfolder === "clipspace"
  );
  if (!serverReference) {
    return value;
  }

  const type = serverReference.type || selected.type;
  return `clipspace/${selected.filename}${type ? ` [${type}]` : ""}`;
}

function syncMaskEditorNodeReference(node, widget, previousValue, value) {
  if (!node || !widget || widget.value !== value) {
    return;
  }

  if (node.properties?.image === previousValue) {
    node.properties.image = value;
  }

  const widgetIndex = node.widgets?.indexOf(widget) ?? -1;
  if (
    widgetIndex >= 0 &&
    Array.isArray(node.widgets_values) &&
    node.widgets_values[widgetIndex] === previousValue
  ) {
    node.widgets_values[widgetIndex] = value;
  }
  node.graph?.setDirtyCanvas?.(true, true);
}

function setMaskEditorNodeReference(node, widget, value) {
  const previousValue = widget.value;
  if (previousValue === value) {
    return false;
  }

  widget.value = value;
  syncMaskEditorNodeReference(node, widget, previousValue, value);
  return true;
}

function installMaskEditorWidgetGuard(node) {
  const widget = node?.widgets?.find((candidate) => candidate.name === "image");
  if (!widget || widget[WIDGET_PATCH_MARK]) {
    return widget || null;
  }

  const ownDescriptor = Object.getOwnPropertyDescriptor(widget, "value");
  if (ownDescriptor && !ownDescriptor.configurable) {
    return widget;
  }

  // Nodes 2 BaseWidget.value is an inherited accessor backed by its reactive
  // store. Shadowing it with closure-only state breaks prompt serialization.
  let owner = widget;
  let descriptor;
  while (owner && !(descriptor = Object.getOwnPropertyDescriptor(owner, "value"))) {
    owner = Object.getPrototypeOf(owner);
  }
  if (descriptor && ((descriptor.get && !descriptor.set) || descriptor.writable === false)) return widget;

  let currentValue = widget.value;
  Object.defineProperty(widget, "value", {
    configurable: true,
    enumerable: ownDescriptor?.enumerable ?? true,
    get() {
      return descriptor?.get ? descriptor.get.call(this) : currentValue;
    },
    set(nextValue) {
      const selected = maskEditorWidgetReference(nextValue);
      const uploaded = selected && uploadedReferences.get(`${selected.type}/${selected.filename}`);
      const corrected = canonicalMaskEditorWidgetValue(nextValue, uploaded ? [uploaded] : node.images);
      if (descriptor?.set) descriptor.set.call(this, corrected);
      else currentValue = corrected;
      if (corrected !== nextValue) {
        queueMicrotask(() =>
          syncMaskEditorNodeReference(node, widget, nextValue, corrected)
        );
      }
    },
  });
  Object.defineProperty(widget, WIDGET_PATCH_MARK, {
    value: true,
    configurable: false,
    enumerable: false,
  });
  return widget;
}

async function imageExists(filename, subfolder = "") {
  const query = new URLSearchParams({ filename, type: "input" });
  if (subfolder) {
    query.set("subfolder", subfolder);
  }
  try {
    const response = await api.fetchApi(`/view?${query}`, { method: "HEAD" });
    return response.ok ? true : response.status === 404 ? false : null;
  } catch (_error) {
    return null;
  }
}

async function repairLoadedMaskEditorReference(node) {
  const widget = installMaskEditorWidgetGuard(node);
  const selected = maskEditorWidgetReference(widget?.value);
  if (!widget || !selected || selected.type !== "input") {
    return;
  }

  // Preserve historical root references whenever both locations are possible.
  const previousValue = widget.value;
  if ((await imageExists(selected.filename)) !== false) {
    return;
  }
  if ((await imageExists(selected.filename, "clipspace")) !== true) {
    return;
  }
  // Do not overwrite a different image selected while the probes were pending.
  if (widget.value !== previousValue) return;

  setMaskEditorNodeReference(
    node,
    widget,
    `clipspace/${selected.filename} [${selected.type}]`
  );
}

export function isMaskEditorLayerUpload(route, options) {
  if (route !== "/upload/image" || typeof FormData === "undefined") {
    return false;
  }

  const body = options?.body;
  if (!(body instanceof FormData) || body.has("subfolder")) {
    return false;
  }

  const image = body.get("image");
  const filename =
    image && typeof image === "object" && typeof image.name === "string"
      ? image.name
      : "";
  return MASK_EDITOR_LAYER.test(filename);
}

function installMaskEditorClipspaceUpload() {
  if (api[PATCH_MARK] || typeof api.fetchApi !== "function") {
    return;
  }

  const originalFetchApi = api.fetchApi;
  api.fetchApi = function (route, options) {
    const relocated = isMaskEditorLayerUpload(route, options);
    if (relocated) {
      options.body.append("subfolder", "clipspace");
    }
    const result = originalFetchApi.call(this, route, options);
    if (!relocated) return result;
    return Promise.resolve(result).then(async (response) => {
      // Read a clone; return the original response and metadata unchanged.
      if (response.ok) {
        try {
          const data = await response.clone().json();
          if (typeof data.name === "string" && data.subfolder === "clipspace" && data.type === "input") {
            const key = `${data.type}/${data.name}`;
            uploadedReferences.delete(key);
            uploadedReferences.set(key, {filename: data.name, subfolder: data.subfolder, type: data.type});
            if (uploadedReferences.size > 256) uploadedReferences.delete(uploadedReferences.keys().next().value);
          }
        } catch (_error) {
          // Leave invalid/error responses to Comfy's existing error handling.
        }
      }
      return response;
    });
  };

  Object.defineProperty(api, PATCH_MARK, {
    value: true,
    configurable: false,
    enumerable: false,
  });
}

app.registerExtension({
  name: "sdmlx.MaskEditorClipspaceUpload",
  init() {
    installMaskEditorClipspaceUpload();
  },
  nodeCreated(node) {
    installMaskEditorWidgetGuard(node);
  },
  loadedGraphNode(node) {
    void repairLoadedMaskEditorReference(node);
  },
});
