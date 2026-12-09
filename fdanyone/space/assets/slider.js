const root = element.querySelector('.inline-slider');
const range = root.querySelector('input[type="range"]');
const valueInput = root.querySelector('input.slider-value');
root.querySelector('.slider-label').innerHTML = props.label_html;
range.id = props.input_id;
function choices() { return Array.isArray(props.counts) && props.counts.length ? props.counts : null; }
function toAsciiDigits(text) {
  return String(text)
    .replace(/[۰-۹]/g, ch => String(ch.charCodeAt(0) - 0x06f0))
    .replace(/[٠-٩]/g, ch => String(ch.charCodeAt(0) - 0x0660));
}
function formatValue(val) {
  return val.toLocaleString('en-US', {
    minimumFractionDigits: props.minimum_decimals ?? 0,
    maximumFractionDigits: props.precision ?? 0,
    useGrouping: false,
  });
}
function publishViewCount() {
  element.closest('#settings-grid')?.querySelector('.pitches-control')?.dispatchEvent(
    new CustomEvent('view-count', {detail: props.value, bubbles: true})
  );
}
function update() {
  const counts = choices();
  const minimum = counts ? 0 : Number(props.minimum);
  const maximum = counts ? counts.length - 1 : Number(props.maximum);
  const value = Number(props.value ?? minimum);
  const position = counts ? Math.max(0, counts.indexOf(value)) : value;
  range.min = minimum; range.max = maximum; range.step = counts ? 1 : props.step;
  range.value = position;
  range.disabled = props.interactive === false || maximum <= minimum;
  const text = formatValue(value) + (props.suffix || '');
  range.setAttribute('aria-label', props.label);
  range.setAttribute('aria-valuetext', text);
  if (document.activeElement !== valueInput) valueInput.value = text;
  valueInput.disabled = range.disabled;
  valueInput.setAttribute('aria-label', `${props.label} value`);
  const fraction = maximum > minimum ? Math.max(0, Math.min(1, (position - minimum) / (maximum - minimum))) : 0;
  root.style.setProperty('--range-progress', `${fraction * 100}%`);
  root.style.setProperty('--tick-count', counts?.length || 0);
  root.classList.toggle('discrete', !!counts);
  root.classList.toggle('disabled', range.disabled);
}
function commitTypedValue() {
  if (range.disabled) { update(); return; }
  const suffix = props.suffix || '';
  let raw = toAsciiDigits(valueInput.value).trim();
  if (suffix && raw.endsWith(suffix.trim())) raw = raw.slice(0, raw.length - suffix.trim().length);
  raw = raw.replace(/[°s\s,]+$/g, '').trim();
  const parsed = Number(raw);
  if (!raw || !Number.isFinite(parsed)) { update(); return; }
  const counts = choices();
  let next;
  if (counts) {
    next = counts.reduce((best, cand) => Math.abs(cand - parsed) < Math.abs(best - parsed) ? cand : best);
  } else {
    const min = Number(props.minimum);
    const max = Number(props.maximum);
    const step = Number(props.step || 1);
    const clamped = Math.max(min, Math.min(max, parsed));
    const precision = Number(props.precision ?? 0);
    next = Number((Math.round((clamped - min) / step) * step + min).toFixed(precision));
    next = Math.max(min, Math.min(max, next));
  }
  const changed = next !== Number(props.value);
  props.value = next;
  update();
  if (changed) {
    if (counts) publishViewCount();
    trigger('input');
  }
}
valueInput.addEventListener('focus', () => {
  if (valueInput.disabled) return;
  const val = Number(props.value ?? 0);
  valueInput.value = formatValue(val);
  valueInput.select();
});
valueInput.addEventListener('keydown', event => {
  if (event.key === 'Enter') { event.preventDefault(); valueInput.blur(); }
  if (event.key === 'Escape') { valueInput.value = ''; valueInput.blur(); }
});
valueInput.addEventListener('blur', commitTypedValue);
element.addEventListener('view-counts', event => {
  const counts = event.detail;
  const current = Number(props.value);
  props.counts = counts;
  props.value = counts.reduce((best, value) => Math.abs(value - current) < Math.abs(best - current) ? value : best);
  update();
  publishViewCount();
});
range.addEventListener('input', () => {
  if (range.disabled) return;
  const counts = choices();
  props.value = counts ? counts[Number(range.value)] : Number(range.value);
  update();
  if (counts) {
    publishViewCount();
  }
  if (!props.commit_on_change) trigger('input');
});
range.addEventListener('change', () => {
  if (!range.disabled && props.commit_on_change) trigger('input');
});
watch(['value', 'minimum', 'maximum', 'step', 'precision', 'minimum_decimals', 'suffix', 'counts', 'interactive'], update);
update();
