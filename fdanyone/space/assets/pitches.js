const cardsRoot = element.querySelector('.layer-cards');
const row = element.querySelector('.layer-count');
const count = row.querySelector('input[type="range"]');
const countInput = row.querySelector('input.slider-value');

const LAYER_SPECS = [
  {key: 'pitch', labelKey: 'pitch_label', min: () => props.min_pitch ?? -15, max: () => props.max_pitch ?? 45, suffix: '°'},
  {key: 'views', labelKey: 'views_label', min: () => 1, max: () => 48, suffix: ''},
  {key: 'start_yaw', labelKey: 'start_yaw_label', min: () => -180, max: () => 180, suffix: '°'},
  {key: 'yaw_span', labelKey: 'yaw_span_label', min: () => 1, max: () => 360, suffix: '°'},
];

function toAsciiDigits(text) {
  return String(text)
    .replace(/[۰-۹]/g, ch => String(ch.charCodeAt(0) - 0x06f0))
    .replace(/[٠-٩]/g, ch => String(ch.charCodeAt(0) - 0x0660));
}

function getLayers() {
  return Array.isArray(props.value) && props.value.length
    ? props.value
    : [{pitch: 15, views: 6, start_yaw: 0, yaw_span: 360}];
}

function createSliderRow(spec, layerIndex) {
  const rowEl = document.createElement('div');
  rowEl.className = 'inline-slider layer-slider';
  rowEl.dataset.field = spec.key;
  rowEl.dataset.layer = String(layerIndex);
  const labelSpan = document.createElement('span');
  labelSpan.className = 'slider-label';
  labelSpan.innerHTML = props[spec.labelKey] || spec.key;
  const track = document.createElement('span');
  track.className = 'slider-track';
  const rail = document.createElement('span');
  rail.className = 'slider-rail';
  const range = document.createElement('input');
  range.type = 'range';
  range.step = '1';
  rail.append(range);
  const numInput = document.createElement('input');
  numInput.type = 'text';
  numInput.inputMode = spec.min() < 0 ? 'text' : 'numeric';
  numInput.className = 'slider-value';
  track.append(rail, numInput);
  rowEl.append(labelSpan, track);

  const commit = nextVal => {
    const layers = getLayers().map(item => ({...item}));
    const min = spec.min();
    const max = spec.max();
    const clamped = Math.max(min, Math.min(max, Math.round(nextVal)));
    if (layers[layerIndex][spec.key] === clamped) {
      update();
      return;
    }
    layers[layerIndex][spec.key] = clamped;
    props.value = layers;
    update();
    const pitches = layers.map(l => l.pitch);
    if (new Set(pitches).size === pitches.length) trigger('input');
  };

  range.addEventListener('input', () => {
    if (range.disabled) return;
    commit(Number(range.value));
  });

  numInput.addEventListener('focus', () => {
    if (numInput.disabled) return;
    const layers = getLayers();
    numInput.value = String(layers[layerIndex]?.[spec.key] ?? spec.min());
    numInput.select();
  });

  numInput.addEventListener('keydown', event => {
    if (event.key === 'Enter') { event.preventDefault(); numInput.blur(); }
    if (event.key === 'Escape') { numInput.value = ''; numInput.blur(); }
  });

  numInput.addEventListener('blur', () => {
    if (numInput.disabled) { update(); return; }
    let raw = toAsciiDigits(numInput.value).trim();
    if (spec.suffix && raw.endsWith(spec.suffix)) raw = raw.slice(0, -spec.suffix.length);
    raw = raw.replace(/[°\s,]+$/g, '').trim();
    const parsed = Number(raw);
    if (!raw || !Number.isFinite(parsed)) { update(); return; }
    commit(parsed);
  });

  return rowEl;
}

function update() {
  const layers = getLayers();
  const maxLayers = Number(props.max_layers ?? 5);
  const disabled = props.interactive === false;
  count.value = layers.length;
  count.max = maxLayers;
  count.disabled = disabled;
  count.setAttribute('aria-valuetext', String(layers.length));
  if (document.activeElement !== countInput) countInput.value = String(layers.length);
  countInput.disabled = disabled;
  row.style.setProperty('--range-progress', `${(Number(count.value) - 1) / Math.max(1, maxLayers - 1) * 100}%`);
  row.style.setProperty('--tick-count', maxLayers);
  row.classList.toggle('disabled', disabled);

  while (cardsRoot.children.length > layers.length) cardsRoot.lastElementChild.remove();
  const pitches = layers.map(l => l.pitch);

  layers.forEach((layer, idx) => {
    let card = cardsRoot.children[idx];
    if (!card) {
      card = document.createElement('div');
      card.className = 'layer-card';
      const header = document.createElement('div');
      header.className = 'layer-card-header';
      const title = document.createElement('span');
      title.className = 'layer-card-title';
      const meta = document.createElement('span');
      meta.className = 'layer-card-meta';
      header.append(title, meta);
      card.append(header);
      LAYER_SPECS.forEach(spec => card.append(createSliderRow(spec, idx)));
      cardsRoot.append(card);
    }
    const showHeader = layers.length > 1;
    const header = card.querySelector('.layer-card-header');
    header.hidden = !showHeader;
    header.querySelector('.layer-card-title').textContent = `Layer ${idx + 1}`;
    header.querySelector('.layer-card-meta').textContent = `${layer.pitch}° · ${layer.views} view${layer.views === 1 ? '' : 's'}`;
    card.classList.toggle('multi', showHeader);

    const dupPitch = pitches.filter(p => p === layer.pitch).length > 1;
    LAYER_SPECS.forEach(spec => {
      const rowEl = card.querySelector(`.layer-slider[data-field="${spec.key}"]`);
      const range = rowEl.querySelector('input[type="range"]');
      const numInput = rowEl.querySelector('input.slider-value');
      const min = spec.min();
      const max = spec.max();
      const val = Number(layer[spec.key] ?? min);
      range.min = min;
      range.max = max;
      range.value = val;
      range.disabled = disabled;
      const text = `${val}${spec.suffix}`;
      range.setAttribute('aria-label', `Layer ${idx + 1} ${spec.key}`);
      range.setAttribute('aria-valuetext', text);
      if (document.activeElement !== numInput) numInput.value = text;
      numInput.disabled = disabled;
      const isInvalid = spec.key === 'pitch' && dupPitch;
      numInput.classList.toggle('invalid', isInvalid);
      numInput.title = isInvalid ? 'Use a different pitch angle for each layer' : '';
      const fraction = max > min ? Math.max(0, Math.min(1, (val - min) / (max - min))) : 0;
      rowEl.style.setProperty('--range-progress', `${fraction * 100}%`);
      rowEl.classList.toggle('disabled', disabled);
    });
  });

  const totalViews = layers.reduce((sum, l) => sum + Number(l.views || 0), 0);
  const total = element.closest('#settings-grid')?.querySelector('.camera-view-count');
  if (total) total.textContent = `${totalViews} view${totalViews === 1 ? '' : 's'} in total`;
}

function applyLayerCount(rawCount) {
  if (count.disabled || !Number.isFinite(rawCount)) { update(); return; }
  const maxLayers = Number(props.max_layers ?? 5);
  const targetCount = Math.max(1, Math.min(maxLayers, Math.round(rawCount)));
  const current = getLayers().map(item => ({...item}));
  if (targetCount === current.length) { update(); return; }
  let next;
  if (targetCount < current.length) {
    next = current.slice(0, targetCount);
  } else {
    next = [...current];
    const presetPitches = props.pitch_presets?.[targetCount - 1] || [15, 0, 30, -15, 45];
    const fallbackPool = [15, 0, 30, -15, 45, 10, -10, 20, -5];
    const template = current[current.length - 1] || {views: 6, start_yaw: 0, yaw_span: 360};
    while (next.length < targetCount) {
      const used = new Set(next.map(item => item.pitch));
      const candidate = [...presetPitches, ...fallbackPool].find(p => !used.has(p)) ?? 0;
      next.push({
        pitch: candidate,
        views: template.views,
        start_yaw: template.start_yaw,
        yaw_span: template.yaw_span,
      });
    }
  }
  props.value = next;
  update();
  trigger('input');
}

count.addEventListener('input', () => applyLayerCount(count.valueAsNumber));
countInput.addEventListener('focus', () => {
  if (countInput.disabled) return;
  countInput.value = String(getLayers().length);
  countInput.select();
});
countInput.addEventListener('keydown', event => {
  if (event.key === 'Enter') { event.preventDefault(); countInput.blur(); }
  if (event.key === 'Escape') { countInput.value = ''; countInput.blur(); }
});
countInput.addEventListener('blur', () => {
  const parsed = Number(toAsciiDigits(countInput.value).trim());
  applyLayerCount(parsed);
});

watch(['value', 'min_pitch', 'max_pitch', 'max_layers', 'interactive'], update);
update();
