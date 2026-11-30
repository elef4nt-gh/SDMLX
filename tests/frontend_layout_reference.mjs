// Extract real, version-pinned frontend layout/visibility code for small tests.
// No Comfy server, browser, model, or approximated height formula.
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { stripTypeScriptTypes } from 'node:module';
import assert from 'node:assert/strict';

export function layoutReference(root) {
  assert(root, 'Pass a pinned ComfyUI_frontend source directory');
  const upstream = fs.readFileSync(path.join(root, 'src/lib/litegraph/src/LGraphNode.ts'), 'utf8');
  const hasRows = upstream.includes('  isWidgetRowVisible(');
  const methods = ['computeSize', 'isWidgetVisible', 'getLayoutWidgets', '_arrangeWidgets', 'hasAdvancedWidgets', 'toggleAdvanced'];
  if (hasRows) methods.push('isWidgetRowVisible');
  const extracted = methods.map(name => {
    const start = upstream.search(new RegExp(`^  (?:private )?${name}\\(`, 'm'));
    assert(start >= 0, name);
    return upstream.slice(start, upstream.indexOf('\n  }', start) + 4);
  }).join('\n');
  const LiteGraph = {NODE_TEXT_SIZE:14, NODE_TITLE_HEIGHT:30, NODE_SLOT_HEIGHT:20,
    NODE_WIDTH:140, NODE_WIDGET_HEIGHT:20, vueNodesMode:process.env.NODES2 === '1'};
  let visibility = '';
  if (hasRows) {
    visibility = fs.readFileSync(path.join(root, 'src/types/widgetVisibility.ts'), 'utf8')
      .replace(/^import .*\n/gm, '').replace(/^export /gm, '');
  }
  const Reference = vm.runInNewContext(stripTypeScriptTypes(
    `${visibility}\n(class Reference {${extracted}})`), {
    LiteGraph, LGraphCanvas:{}, BaseWidget:{margin:15, arrowMargin:6, arrowWidth:8, minValueWidth:20},
    isPlainObject:value=>value != null && Object.getPrototypeOf(value) === Object.prototype,
    isWidgetInputSlot:slot=>!!slot.widget, distributeSpace:()=>[], NullGraphError:Error,
  });
  return {Reference, LiteGraph, hasRows};
}
