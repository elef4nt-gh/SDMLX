import { api } from "../../../scripts/api.js";

import { imageReference, imageViewURL, openFileBrowser } from "./sdmlx_image_browser.js";

export function importPrompt(node, slot, text, reference) {
  const editor = node.widgets.find(w => w.name === `prompt_${slot}`);
  const previous = editor.value;
  node.graph?.beforeChange?.();
  try {
    editor.value = text;
    editor.callback?.(text);
    node.onWidgetChanged?.(editor.name, text, previous, editor);
    node.properties ??= {};
    node.properties[SELECTION] = {...node.properties[SELECTION], [slot]:reference};
  } finally {
    node.graph?.afterChange?.();
  }
  node.setDirtyCanvas?.(true, true);
}

const LOCATION = 'sdmlx_prompt_browser_folder';
const libraries = [['prompts', 'Prompts'], ['input', 'Input'], ['output', 'Output']];

function savedFolder(node, library) {
  const path = node.properties?.[LOCATION]?.[library];
  return typeof path === 'string' && path.split('/').every(part =>
    part && !part.startsWith('.') && !/[\\\0]/.test(part)) ? path : '';
}

function rememberFolder(node, library, path) {
  node.properties ??= {};
  const previous = node.properties[LOCATION];
  if (previous?.library === library && previous[library] === path) return;
  const folders = Object.fromEntries(libraries.map(([key]) => [key, savedFolder(node, key)]));
  node.properties[LOCATION] = {...folders, library, [library]:path};
  node.graph?.incrementVersion?.();
  node.graph?.change?.();
}

const SELECTION = 'sdmlx_prompt_browser_selection';

async function readLocal(file, signal) {
  if (/\.txt$/i.test(file.name) || file.type === 'text/plain') {
    return {text:new TextDecoder('utf-8', {fatal:true}).decode(await file.arrayBuffer())};
  }
  const response = await api.fetchApi('/sdmlx/prompt-browser/image', {method:'POST', body:file, signal});
  if (!response.ok) throw new Error('Cannot read this workflow image.');
  return response.json();
}

function imagePreview(dialog, item, {signal, card, cancel, status}) {
  const panel = document.createElement('section');
  panel.className = 'sdmlx-prompt-preview';
  panel.setAttribute('aria-label', 'Choose a prompt');
  const header = document.createElement('header');
  const thumbnail = document.createElement('img');
  const localURL = item.file ? URL.createObjectURL(item.file) : null;
  thumbnail.src = localURL || api.apiURL(imageViewURL(item, true) + '&v=' + Date.now());
  thumbnail.alt = ''; thumbnail.width = 48; thumbnail.height = 48;
  thumbnail.style.objectFit = 'contain';
  const title = document.createElement('strong');
  title.textContent = item.file?.name || item.path;
  const back = document.createElement('button');
  back.type = 'button'; back.className = 'sdmlx-action'; back.textContent = 'Back';
  back.onclick = cancel;
  header.append(thumbnail, title, back);
  const list = document.createElement('div');
  list.className = 'sdmlx-prompt-list';
  list.textContent = 'Loading prompts…';
  panel.append(header, list);
  dialog.append(panel);
  dialog.classList.add('sdmlx-with-prompt-preview');
  card?.setAttribute('aria-pressed', 'true');

  let resolve;
  const choice = new Promise(done => { resolve = done; });
  const onEscape = event => { event.preventDefault(); cancel(); };
  dialog.addEventListener('cancel', onEscape);
  function remove() {
    if (!panel.parentNode) return;
    panel.remove();
    if (localURL) URL.revokeObjectURL(localURL);
    card?.removeAttribute('aria-pressed');
    dialog.classList.remove('sdmlx-with-prompt-preview');
    dialog.removeEventListener('cancel', onEscape);
    signal.removeEventListener('abort', remove);
    resolve(undefined);
  }
  signal.addEventListener('abort', remove, {once:true});
  return {
    remove,
    async select(choices) {
      status.textContent = choices.length > 1 ? 'Select a prompt to load.' : '';
      if (!choices.length) {
        list.textContent = 'No readable Comfy prompt found in this image.';
        return choice;
      }
      if (choices.length === 1) return choices[0].text;
      list.replaceChildren();
      for (const entry of choices) {
        const button = document.createElement('button');
        button.type = 'button'; button.className = 'sdmlx-card';
        const label = document.createElement('strong');
        label.textContent = entry.label;
        const text = document.createElement('span');
        text.className = 'sdmlx-text-preview'; text.textContent = entry.text;
        button.append(label, text);
        button.onclick = () => resolve(entry.text);
        list.append(button);
      }
      return choice;
    },
  };
}

export function openPromptBrowser(node, pickFile = false, droppedFile) {
  const selector = node.widgets.find(w => w.name === 'prompt');
  const slot = selector.value;
  const editor = node.widgets.find(w => w.name === `prompt_${slot}`);
  const graph = node.graph;
  const previous = node.properties?.[LOCATION]?.library;
  const type = libraries.some(([key]) => key === previous) ? previous : 'prompts';
  return openFileBrowser({
    title:'Browse prompts', heading:`Browse prompts · Slot ${slot}`, noun:'file', sources:libraries,
    initial:{type, subfolder:savedFolder(node, type)},
    folderFor: source => savedFolder(node, source),
    remember: (source, path) => rememberFolder(node, source, path),
    selected: () => node.properties?.[SELECTION]?.[slot],
    listURL(query) {
      const params = new URLSearchParams(query);
      params.set('view', 'gallery');
      params.set('library', query.get('type'));
      params.set('folder', query.get('subfolder'));
      return '/sdmlx/prompt-browser?' + params;
    },
    setupHeader({dialog, header, action, chooseFile}) {
      const input = document.createElement('input');
      input.type = 'file'; input.accept = '.txt,.png,.webp,.jpg,.jpeg'; input.hidden = true;
      header.append(input);
      input.onchange = () => {
        const file = input.files[0];
        input.value = '';
        if (file) chooseFile(file);
      };
      action('Open file…', () => input.click());
      if (droppedFile) return () => chooseFile(droppedFile);
      if (pickFile) return () => {
        input.addEventListener('cancel', () => dialog.close(), {once:true});
        input.click();
      };
    },
    async select(item, context) {
      const {dialog, signal, source, current} = context;
      const previousText = editor.value;
      const filename = item.file?.name || item.path;
      const preview = /\.(png|webp|jpe?g)$/i.test(filename) ? imagePreview(dialog, item, context) : null;
      try {
        let result;
        if (item.file) result = await readLocal(item.file, signal);
        else {
          const params = new URLSearchParams({library:source, file:item.path});
          const response = await api.fetchApi('/sdmlx/prompt-browser?' + params, {signal});
          if (!response.ok) throw new Error((await response.json()).error || 'File unavailable.');
          result = await response.json();
        }
        if (!current()) return false;
        const text = result.text ?? await preview.select(result.choices);
        if (!current() || text === undefined) return false;
        if (graph !== node.graph || selector.value !== slot || editor.value !== previousText) {
          throw new Error('The active prompt changed. Open the browser again.');
        }
        importPrompt(node, slot, text, item.file ? null : imageReference(item));
        if (!item.file) rememberFolder(node, source, item.path.split('/').slice(0, -1).join('/'));
        return true;
      } finally {
        preview?.remove();
      }
    },
  });
}
