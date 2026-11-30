# Image Browser

The browser is available in the `SDMLX_LoadImageScale` and `SDMLX_LoadImageAdvanced` nodes.

## Behavior

- Input/Output tabs, clickable breadcrumbs and compact folder chips.
- Preview size from 80 to 320 px, remembered per browser in localStorage.
- Current-image marker, appended pages on scroll and a Load more fallback.
- Full, uncropped hover preview with filename and pixel dimensions.
- 36 px previews in the Suite image combo menus, preserving entry text/filtering.
- Backdrop close requires both press and release outside the dialog.
- Per-listing image URL stamps avoid stale previews when output names are reused.
- An inline-confirmed Trash action for images other than the current selection.

`POST /sdmlx/image-browser/trash` validates input/output library paths using the
existing image confinement checks. macOS uses NSFileManager's system Trash,
including Put Back support. Other systems use optional send2trash or return 403.
There is no permanent-delete fallback. An allowed internal file symlink moves
as a directory entry, leaving its target intact. Current-image protection is
a browser affordance, not a server check against every node/workflow.

GET listing/thumbnail routes remain read-only. Preserve image references,
native widget setters/callbacks, upload, folder recall, linked/stale selection
guards, original-image decode, mask/source identity, node sockets/widget order,
bounded RAM caches and existing-server-only registration. No core Comfy changes.
