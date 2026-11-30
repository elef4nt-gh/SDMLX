// rgthree retains the canonical file path even when it shows only the leaf.
function containsFile(entry, selected) {
  if (!entry || typeof entry !== "object") return entry === selected;
  const children = entry.submenu?.options;
  return children
    ? children.some(child => containsFile(child, selected))
    : (entry.rgthree_originalValue ?? entry.value ?? entry.content) === selected;
}

export function markSelectedFile(root, selected) {
  if (!root || typeof selected !== "string" || !selected) return;
  for (const row of root.querySelectorAll(".litemenu-entry")) {
    if (!containsFile(row.value, selected)) continue;
    if (!row.value?.submenu) {
      row.classList.add("sdmlx-selected-file");
      continue;
    }

    row.classList.add("sdmlx-selected-folder");
    // LiteGraph calls the item callback immediately before constructing its
    // submenu. rgthree may regroup that level into entirely new folder rows.
    const folder = row.value;
    const original = folder.callback;
    folder.callback = function (value, options, event, parent, ...rest) {
      const result = original?.call(this, value, options, event, parent, ...rest);
      queueMicrotask(() => markSelectedFile(parent.current_submenu?.root, selected));
      return result;
    };
  }
}

// A nested rgthree menu can return an empty wrapper. The newly mounted menu
// is still available synchronously, as it is for classic canvas combos.
export function withFileMenu(doc, selected, open) {
  const selector = ".litecontextmenu";
  const previous = new Set(doc.querySelectorAll(selector));
  const result = open();
  if (result?.root) markSelectedFile(result.root, selected);
  else for (const menu of doc.querySelectorAll(selector)) {
    if (!previous.has(menu)) markSelectedFile(menu, selected);
  }
  return result;
}

export function markCanvasFileMenu(widget) {
  if (widget.sdmlxMarksFileMenu || typeof widget.onClick !== "function") return;
  widget.sdmlxMarksFileMenu = true;
  const original = widget.onClick;
  widget.onClick = function (...args) {
    const doc = args[0]?.e?.target?.ownerDocument ?? document;
    return withFileMenu(doc, this.value, () => original.apply(this, args));
  };
}
