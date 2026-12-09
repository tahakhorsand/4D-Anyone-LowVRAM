const root = element.querySelector('.run-monitor');
const stages = [...root.querySelectorAll('.run-stage')];
const detail = root.querySelector('.run-step');
const elapsed = root.querySelector('.run-elapsed');
const consolePanel = root.querySelector('.run-console');
const log = root.querySelector('.console-log');
const toggle = root.querySelector('.console-toggle');
const followButton = root.querySelector('.console-follow');
const runName = root.querySelector('.console-run');
let token, follow = true, expanded = true, latest = '', drawn = '', placeholder = '';

function escapeHtml(str) {
    return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function ansiToHtml(str) {
    if (!str) return '';
    // Strip OSC and non-SGR CSI control sequences before parsing SGR colors
    const cleaned = str
        .replace(/\x1b\][^\x07]*(?:\x07|\x1b\\)/g, '')
        .replace(/\x1b\[[0-9;?]*[A-Za-ln-z]/g, '');
    const ansiColors = {
        '30': '#64748b', '31': '#f87171', '32': '#4ade80', '33': '#facc15',
        '34': '#60a5fa', '35': '#c084fc', '36': '#2dd4bf', '37': '#f1f5f9',
        '90': '#94a3b8', '91': '#ef4444', '92': '#22c55e', '93': '#eab308',
        '94': '#3b82f6', '95': '#a855f7', '96': '#06b6d4', '97': '#ffffff'
    };
    const parts = cleaned.split(/\x1b\[([0-9;]*)m/g);
    let html = '';
    let currentColor = null;
    let bold = false;

    for (let i = 0; i < parts.length; i++) {
        if (i % 2 === 1) {
            const codes = parts[i].split(';');
            for (const code of codes) {
                if (code === '0' || code === '') {
                    currentColor = null;
                    bold = false;
                } else if (code === '1') {
                    bold = true;
                } else if (code === '22') {
                    bold = false;
                } else if (code === '39') {
                    currentColor = null;
                } else if (ansiColors[code]) {
                    currentColor = ansiColors[code];
                }
            }
        } else {
            if (!parts[i]) continue;
            let chunk = escapeHtml(parts[i]);
            let style = '';
            if (currentColor) style += `color:${currentColor};`;
            if (bold) style += `font-weight:600;`;
            if (style) {
                html += `<span style="${style}">${chunk}</span>`;
            } else {
                html += chunk;
            }
        }
    }
    return html;
}

function drawLog() {
    const text = latest || placeholder;
    if (!follow || !expanded || text === drawn) return;
    log.innerHTML = ansiToHtml(text);
    drawn = text;
    log.scrollTop = log.scrollHeight;
    requestAnimationFrame(() => {
        if (follow && expanded) log.scrollTop = log.scrollHeight;
    });
}

function setExpanded(value) {
    expanded = value;
    consolePanel.dataset.expanded = String(value);
    toggle.setAttribute('aria-expanded', String(value));
    toggle.querySelector('span').textContent = value ? '▾' : '▸';
    if (value) drawLog();
}

toggle.addEventListener('click', () => setExpanded(!expanded));

log.addEventListener('scroll', () => {
    if (!expanded) return;
    follow = log.scrollHeight - log.scrollTop - log.clientHeight < 30;
    followButton.hidden = follow;
    if (follow) drawLog();
});

followButton.addEventListener('click', () => {
    follow = true;
    followButton.hidden = true;
    drawLog();
    log.scrollTop = log.scrollHeight;
});

function render() {
    const value = props.value;
    root.hidden = !value;
    if (!value) {
        token = undefined;
        latest = drawn = '';
        return;
    }
    const active = ['starting', 'queued', 'running'].includes(value.state);
    placeholder = active ? 'Waiting For Console Output…' : 'No Console Output';
    if (token !== value.token) {
        const submitting = token === 'preparing' && active;
        token = value.token;
        latest = '';
        follow = true;
        drawn = null;
        followButton.hidden = true;
        if (!submitting) setExpanded(active);
    }
    root.dataset.state = value.state;
    stages.forEach((stage, index) => {
        const done = index < value.stage || value.state === 'complete';
        const current = index === value.stage && !done;
        stage.dataset.state = done ? 'complete' : current ? value.state : 'pending';
        stage.querySelector('.stage-icon').textContent = done ? '✓' : value.state === 'failed' && current ? '!' : String(index + 1);
        stage.querySelector('.stage-fill').style.width = `${Math.round(value.progress[index] * 100)}%`;
        const bar = stage.querySelector('[role="progressbar"]');
        bar.setAttribute('aria-valuenow', String(Math.round(value.progress[index] * 100)));
        bar.setAttribute('aria-valuetext', done ? 'Complete' : current ? value.detail : 'Waiting');
    });
    detail.textContent = value.detail;
    if (value.elapsed == null) elapsed.textContent = '';
    else {
        const seconds = Math.floor(value.elapsed);
        elapsed.textContent = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
    }
    elapsed.title = 'Elapsed Time';
    runName.textContent = value.name;
    runName.title = value.name ? `Run ${value.name}` : '';
    if (typeof value.log === 'string') latest = value.log;
    drawLog();
}

watch('value', render);
render();
