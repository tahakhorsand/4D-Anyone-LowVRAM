(function() {
    let overlay = document.getElementById('hw-floating-overlay');
    if (!overlay) {
        overlay = document.createElement('div');
        overlay.id = 'hw-floating-overlay';
        overlay.style.cssText = `
            position: fixed;
            z-index: 9999999;
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
            user-select: none;
            box-sizing: border-box;
        `;
        document.body.appendChild(overlay);

        overlay.innerHTML = `
            <style>
                #hw-floating-overlay * { box-sizing: border-box; }
                .hw-card-mini {
                    display: none;
                    cursor: grab;
                    background: rgba(15, 23, 42, 0.92);
                    backdrop-filter: blur(12px);
                    -webkit-backdrop-filter: blur(12px);
                    border: 1px solid rgba(59, 130, 246, 0.5);
                    border-radius: 24px;
                    padding: 6px 14px;
                    box-shadow: 0 8px 24px rgba(0,0,0,0.5);
                    color: #f8fafc;
                    font-size: 11px;
                    align-items: center;
                    gap: 10px;
                    white-space: nowrap;
                }
                .hw-card-mini:active { cursor: grabbing; }
                .hw-card-full {
                    display: block;
                    background: rgba(15, 23, 42, 0.94);
                    backdrop-filter: blur(14px);
                    -webkit-backdrop-filter: blur(14px);
                    border: 1px solid rgba(51, 65, 85, 0.8);
                    border-radius: 12px;
                    padding: 12px 14px;
                    width: 320px;
                    box-shadow: 0 16px 36px rgba(0,0,0,0.65);
                    color: #f8fafc;
                }
                .hw-drag-header {
                    display: flex;
                    justify-content: space-between;
                    align-items: center;
                    margin-bottom: 10px;
                    padding-bottom: 6px;
                    border-bottom: 1px solid rgba(51, 65, 85, 0.7);
                    cursor: grab;
                }
                .hw-drag-header:active { cursor: grabbing; }
                .hw-btn-ctrl {
                    background: #1e293b;
                    border: 1px solid #475569;
                    border-radius: 4px;
                    color: #94a3b8;
                    font-size: 11px;
                    padding: 2px 7px;
                    cursor: pointer;
                    line-height: 1.2;
                    transition: all .15s ease;
                }
                .hw-btn-ctrl:hover {
                    background: #334155;
                    color: #f8fafc;
                    border-color: #64748b;
                }
                .hw-metric-box {
                    background: #1e293b;
                    padding: 8px 10px;
                    border-radius: 6px;
                    border-left: 3px solid #10b981;
                }
                .hw-metric-header {
                    display: flex;
                    justify-content: space-between;
                    font-size: 11px;
                    color: #cbd5e1;
                    margin-bottom: 2px;
                }
                .hw-metric-val {
                    font-size: 13px;
                    font-weight: 700;
                    color: #f1f5f9;
                    margin-bottom: 4px;
                }
                .hw-progress-rail {
                    background: #334155;
                    height: 4px;
                    border-radius: 2px;
                    overflow: hidden;
                }
                .hw-progress-bar {
                    height: 100%;
                    width: 0%;
                    transition: width 0.3s ease;
                }
                #hw-floating-overlay[data-minimized="true"] .hw-card-full { display: none !important; }
                #hw-floating-overlay[data-minimized="true"] .hw-card-mini { display: flex !important; }
                #hw-floating-overlay[data-minimized="false"] .hw-card-full { display: block !important; }
                #hw-floating-overlay[data-minimized="false"] .hw-card-mini { display: none !important; }
            </style>

            <!-- Minimized Pill -->
            <div class="hw-card-mini" id="hw-mini-card">
                <span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:#22c55e;box-shadow:0 0 5px #22c55e;"></span>
                <span>🎮 <b id="hw-mini-vram">--/-- GB</b></span>
                <span style="color:#475569;">|</span>
                <span>⚡ <b id="hw-mini-gpu">0%</b></span>
                <span style="color:#475569;">|</span>
                <span>💻 <b id="hw-mini-ram">--/-- GB</b></span>
                <button type="button" class="hw-btn-ctrl" id="hw-max-btn" title="Expand">+</button>
            </div>

            <!-- Full Expanded Card -->
            <div class="hw-card-full" id="hw-full-card">
                <div class="hw-drag-header" id="hw-drag-bar">
                    <div style="display:flex;align-items:center;gap:7px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">
                        <span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:#22c55e;box-shadow:0 0 5px #22c55e;flex-shrink:0;"></span>
                        <span style="font-weight:600;font-size:12px;color:#38bdf8;">🖥️ Hardware Monitor</span>
                        <span id="hw-gpu-name" style="font-size:10px;color:#94a3b8;overflow:hidden;text-overflow:ellipsis;"></span>
                    </div>
                    <button type="button" class="hw-btn-ctrl" id="hw-min-btn" title="Minimize">−</button>
                </div>

                <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;">
                    <!-- VRAM -->
                    <div class="hw-metric-box" id="hw-box-vram">
                        <div class="hw-metric-header">
                            <span>🎮 <b>GPU VRAM</b></span>
                            <span id="hw-pct-vram" style="color:#10b981;font-weight:bold;">0%</span>
                        </div>
                        <div class="hw-metric-val" id="hw-val-vram">
                            -- <span style="font-size:10px;font-weight:normal;color:#94a3b8;">/ -- GB</span>
                        </div>
                        <div class="hw-progress-rail">
                            <div class="hw-progress-bar" id="hw-bar-vram" style="background:#10b981;"></div>
                        </div>
                    </div>

                    <!-- GPU Load -->
                    <div class="hw-metric-box" id="hw-box-gpu" style="border-left-color:#38bdf8;">
                        <div class="hw-metric-header">
                            <span>⚡ <b>GPU Load</b></span>
                            <span id="hw-pct-gpu" style="color:#38bdf8;font-weight:bold;">0%</span>
                        </div>
                        <div class="hw-metric-val" id="hw-val-gpu">
                            0°C <span style="font-size:10px;font-weight:normal;color:#94a3b8;">| 0W</span>
                        </div>
                        <div class="hw-progress-rail">
                            <div class="hw-progress-bar" id="hw-bar-gpu" style="background:#38bdf8;"></div>
                        </div>
                    </div>

                    <!-- RAM -->
                    <div class="hw-metric-box" id="hw-box-ram">
                        <div class="hw-metric-header">
                            <span>💻 <b>Sys RAM</b></span>
                            <span id="hw-pct-ram" style="color:#10b981;font-weight:bold;">0%</span>
                        </div>
                        <div class="hw-metric-val" id="hw-val-ram">
                            -- <span style="font-size:10px;font-weight:normal;color:#94a3b8;">/ -- GB</span>
                        </div>
                        <div class="hw-progress-rail">
                            <div class="hw-progress-bar" id="hw-bar-ram" style="background:#10b981;"></div>
                        </div>
                    </div>

                    <!-- CPU -->
                    <div class="hw-metric-box" id="hw-box-cpu" style="border-left-color:#a855f7;">
                        <div class="hw-metric-header">
                            <span>⚙️ <b>CPU Load</b></span>
                            <span id="hw-pct-cpu" style="color:#a855f7;font-weight:bold;">0%</span>
                        </div>
                        <div class="hw-metric-val" id="hw-val-cpu">
                            -- Threads
                        </div>
                        <div class="hw-progress-rail">
                            <div class="hw-progress-bar" id="hw-bar-cpu" style="background:#a855f7;"></div>
                        </div>
                    </div>
                </div>

                <div style="margin-top:7px;font-size:10px;color:#64748b;text-align:center;">
                    💡 <i>Drag header to move anywhere • Click − to minimize</i>
                </div>
            </div>
        `;

        function clampOverlay(save) {
            const width = overlay.offsetWidth || 60;
            const height = overlay.offsetHeight || 40;
            const maxX = Math.max(10, window.innerWidth - width - 10);
            const maxY = Math.max(10, window.innerHeight - height - 10);
            const currentLeft = parseFloat(overlay.style.left) || 20;
            const currentTop = parseFloat(overlay.style.top) || 20;
            let left = Math.max(10, Math.min(maxX, currentLeft));
            let top = Math.max(10, Math.min(maxY, currentTop));
            const vpMode = document.getElementById('viewport-mode')?.getBoundingClientRect();
            if (vpMode && vpMode.width > 0 && left < vpMode.right + 8 && left + overlay.offsetWidth > vpMode.left - 8 && top < vpMode.bottom + 8) {
                top = Math.min(maxY, Math.round(vpMode.bottom + 8));
            }
            overlay.style.left = `${left}px`;
            overlay.style.top = `${top}px`;
            if (save) {
                try { localStorage.setItem('hw_monitor_pos', JSON.stringify({ left, top })); } catch(e) {}
            }
        }

        let isMin = false;
        try { isMin = localStorage.getItem('hw_monitor_minimized') === 'true'; } catch(e) {}
        overlay.dataset.minimized = String(isMin);

        let savedPos = null;
        try { savedPos = JSON.parse(localStorage.getItem('hw_monitor_pos')); } catch(e) {}
        if (savedPos && typeof savedPos.left === 'number' && typeof savedPos.top === 'number') {
            overlay.style.left = `${savedPos.left}px`;
            overlay.style.top = `${savedPos.top}px`;
        } else {
            overlay.style.left = '16px';
            overlay.style.top = '56px';
        }
        requestAnimationFrame(() => clampOverlay(false));
        window.addEventListener('resize', () => clampOverlay(false));

        const minBtn = overlay.querySelector('#hw-min-btn');
        const maxBtn = overlay.querySelector('#hw-max-btn');
        if (minBtn) {
            minBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                overlay.dataset.minimized = 'true';
                try { localStorage.setItem('hw_monitor_minimized', 'true'); } catch(e) {}
                requestAnimationFrame(() => clampOverlay(true));
            });
        }
        if (maxBtn) {
            maxBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                overlay.dataset.minimized = 'false';
                try { localStorage.setItem('hw_monitor_minimized', 'false'); } catch(e) {}
                requestAnimationFrame(() => clampOverlay(true));
            });
        }

        function attachDrag(handle) {
            if (!handle) return;
            handle.addEventListener('mousedown', (e) => {
                if (e.target.tagName.toLowerCase() === 'button') return;
                e.preventDefault();
                const rect = overlay.getBoundingClientRect();
                const shiftX = e.clientX - rect.left;
                const shiftY = e.clientY - rect.top;

                function onMouseMove(moveEvent) {
                    const maxX = Math.max(10, window.innerWidth - overlay.offsetWidth - 10);
                    const maxY = Math.max(10, window.innerHeight - overlay.offsetHeight - 10);
                    const left = Math.max(10, Math.min(maxX, moveEvent.clientX - shiftX));
                    const top = Math.max(10, Math.min(maxY, moveEvent.clientY - shiftY));
                    overlay.style.left = `${left}px`;
                    overlay.style.top = `${top}px`;
                }

                function onMouseUp() {
                    window.removeEventListener('mousemove', onMouseMove);
                    window.removeEventListener('mouseup', onMouseUp);
                    window.removeEventListener('blur', onMouseUp);
                    clampOverlay(true);
                }

                window.addEventListener('mousemove', onMouseMove);
                window.addEventListener('mouseup', onMouseUp);
                window.addEventListener('blur', onMouseUp);
            });
        }

        attachDrag(overlay.querySelector('#hw-drag-bar'));
        attachDrag(overlay.querySelector('#hw-mini-card'));
    }

    function updateMetrics(data) {
        if (!data || typeof data !== 'object') return;
        const ov = document.getElementById('hw-floating-overlay');
        if (!ov) return;

        const elGpuName = ov.querySelector('#hw-gpu-name');
        if (elGpuName && data.gpu_name) elGpuName.textContent = `(${data.gpu_name})`;

        const vramColor = data.gpu_pct > 88 ? '#ef4444' : (data.gpu_pct > 70 ? '#f59e0b' : '#10b981');
        const elValVram = ov.querySelector('#hw-val-vram');
        if (elValVram) elValVram.innerHTML = `${data.gpu_used} <span style="font-size:10px;font-weight:normal;color:#94a3b8;">/ ${data.gpu_total} GB</span>`;
        const elPctVram = ov.querySelector('#hw-pct-vram');
        if (elPctVram) { elPctVram.textContent = `${data.gpu_pct}%`; elPctVram.style.color = vramColor; }
        const elBarVram = ov.querySelector('#hw-bar-vram');
        if (elBarVram) { elBarVram.style.width = `${Math.min(100, data.gpu_pct)}%`; elBarVram.style.background = vramColor; }
        const elBoxVram = ov.querySelector('#hw-box-vram');
        if (elBoxVram) elBoxVram.style.borderLeftColor = vramColor;

        const gpuColor = data.gpu_load > 90 ? '#ef4444' : (data.gpu_load > 60 ? '#f59e0b' : '#38bdf8');
        const elPctGpu = ov.querySelector('#hw-pct-gpu');
        if (elPctGpu) { elPctGpu.textContent = `${data.gpu_load}%`; elPctGpu.style.color = gpuColor; }
        const elValGpu = ov.querySelector('#hw-val-gpu');
        if (elValGpu) elValGpu.innerHTML = `${data.gpu_temp}°C <span style="font-size:10px;font-weight:normal;color:#94a3b8;">| ${data.gpu_power}W</span>`;
        const elBarGpu = ov.querySelector('#hw-bar-gpu');
        if (elBarGpu) { elBarGpu.style.width = `${Math.min(100, data.gpu_load)}%`; elBarGpu.style.background = gpuColor; }
        const elBoxGpu = ov.querySelector('#hw-box-gpu');
        if (elBoxGpu) elBoxGpu.style.borderLeftColor = gpuColor;

        const ramColor = data.ram_pct > 85 ? '#ef4444' : (data.ram_pct > 70 ? '#f59e0b' : '#10b981');
        const elValRam = ov.querySelector('#hw-val-ram');
        if (elValRam) elValRam.innerHTML = `${data.ram_used} <span style="font-size:10px;font-weight:normal;color:#94a3b8;">/ ${data.ram_total} GB</span>`;
        const elPctRam = ov.querySelector('#hw-pct-ram');
        if (elPctRam) { elPctRam.textContent = `${data.ram_pct}%`; elPctRam.style.color = ramColor; }
        const elBarRam = ov.querySelector('#hw-bar-ram');
        if (elBarRam) { elBarRam.style.width = `${Math.min(100, data.ram_pct)}%`; elBarRam.style.background = ramColor; }
        const elBoxRam = ov.querySelector('#hw-box-ram');
        if (elBoxRam) elBoxRam.style.borderLeftColor = ramColor;

        const elPctCpu = ov.querySelector('#hw-pct-cpu');
        if (elPctCpu) elPctCpu.textContent = `${data.cpu_pct}%`;
        const elBarCpu = ov.querySelector('#hw-bar-cpu');
        if (elBarCpu) elBarCpu.style.width = `${Math.min(100, data.cpu_pct)}%`;
        const elValCpu = ov.querySelector('#hw-val-cpu');
        if (elValCpu) elValCpu.textContent = `${data.threads} Threads`;

        const elMiniVram = ov.querySelector('#hw-mini-vram');
        if (elMiniVram) elMiniVram.textContent = `${data.gpu_used}/${data.gpu_total} GB`;
        const elMiniGpu = ov.querySelector('#hw-mini-gpu');
        if (elMiniGpu) elMiniGpu.textContent = `${data.gpu_load}% (${data.gpu_temp}°C)`;
        const elMiniRam = ov.querySelector('#hw-mini-ram');
        if (elMiniRam) elMiniRam.textContent = `${data.ram_used}/${data.ram_total} GB`;
    }

    watch('value', () => updateMetrics(props.value));
    updateMetrics(props.value);
})();
