import {fetchCached} from "../media_cache.js";

let get_wasm_bindgen = null;
let _wasm_module = null;

function has_wasm_simd() {
    try {
        return WebAssembly.validate(new Uint8Array([
            0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0,
            10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11,
        ]));
    }
    catch {
        return false;
    }
}
const UNSUPPORTED_BROWSER_MESSAGE = "Your browser is too old to run the Rerun Viewer. " +
    "The Viewer requires WebAssembly SIMD support, available in " +
    "Chrome 91+, Firefox 89+, Safari 16.4+, or any modern Chromium-based browser. " +
    "Please update your browser and try again.";

function export_stream(bytes) {
    return new ReadableStream({
        start(controller) {
            controller.enqueue(bytes);
            controller.close();
        },
    });
}
async function fetch_viewer_js(base_url) {

    return (await import("./re_viewer.js")).default;
}
async function fetch_viewer_wasm(base_url, on_progress) {

    const url = base_url
        ? new URL("./re_viewer_bg.wasm", base_url)
        : new URL("./re_viewer_bg.wasm", import.meta.url);
    const response = await fetchCached(url);
    if (!response.ok) {
        throw new Error(`Failed to fetch viewer Wasm: ${response.status} ${response.statusText}`);
    }
    return wrap_fetch_with_progress(response, on_progress);

}

function estimate_total_bytes(response) {

    const final_length = response.headers.get("rerun-final-length");
    if (final_length != null)
        return parseInt(final_length, 10);

    if (response.headers.get("content-encoding") === "gzip") {
        const uncompressed = response.headers.get("x-goog-meta-uncompressed-size");
        if (uncompressed != null)
            return parseInt(uncompressed, 10);

        const cl = response.headers.get("content-length");
        if (cl != null)
            return parseInt(cl, 10) * 3;
    }

    const cl = response.headers.get("content-length");
    if (cl != null)
        return parseInt(cl, 10);
    return null;
}

function wrap_fetch_with_progress(response, on_progress) {
    const total_bytes = estimate_total_bytes(response);
    if (!response.body)
        return response;
    let received = 0;
    const body = response.body;
    const tracked = new ReadableStream({
        async start(controller) {
            const reader = body.getReader();
            while (true) {
                const { done, value } = await reader.read();
                if (done)
                    break;
                received += value.byteLength;
                on_progress?.(received, total_bytes);
                controller.enqueue(value);
            }
            controller.close();
        },
    });
    return new Response(tracked, {
        status: response.status,
        statusText: response.statusText,
        headers: response.headers,
    });
}
function format_mib(bytes) {
    return (bytes / (1024 * 1024)).toFixed(1) + " MiB";
}
async function load(base_url, on_progress, frame_scheduler) {
    if (!has_wasm_simd()) {
        throw new Error(UNSUPPORTED_BROWSER_MESSAGE);
    }

    if (!get_wasm_bindgen || !_wasm_module) {
        [get_wasm_bindgen, _wasm_module] = await Promise.all([
            fetch_viewer_js(base_url),
            WebAssembly.compileStreaming(fetch_viewer_wasm(base_url, on_progress)),
        ]);
    }
    let bindgen = get_wasm_bindgen(frame_scheduler);
    await bindgen({ module_or_path: _wasm_module });
    return class extends bindgen.WebHandle {
        free() {
            super.free();

            bindgen.deinit();
        }
    };
}
let _minimize_current_fullscreen_viewer = null;
function randomId() {
    const bytes = new Uint8Array(16);
    crypto.getRandomValues(bytes);
    return Array.from(bytes)
        .map((byte) => byte.toString(16).padStart(2, "0"))
        .join("");
}
function delay(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
}

function resolveAbsoluteUrl(url) {
    return new URL(url, window.location.href).toString();
}

export class WebViewer {
    #id = randomId();

    #handle = null;
    #canvas = null;
    #loader = null;
    #state = "stopped";
    #fullscreen = false;
    #allow_fullscreen = false;
    constructor() {
        injectStyle();
        setupGlobalEventListeners();
    }

    async start(rrd, parent, options) {
        parent ??= document.body;
        options ??= {};
        options = options ? { ...options } : options;
        this.#allow_fullscreen = options.allow_fullscreen || false;
        if (this.#state !== "stopped")
            return;
        this.#state = "starting";
        this.#clearLoader();
        this.#canvas = document.createElement("canvas");
        this.#canvas.style.width = options.width ?? "640px";
        this.#canvas.style.height = options.height ?? "360px";
        parent.append(this.#canvas);

        this.#loader = document.createElement("div");
        this.#loader.innerHTML = `
      <div style="display: flex; flex-direction: column; align-items: center; justify-content: center; height: 100%; background-color: #1c1c1c; font-family: sans-serif; color: white;">
        <div style="margin-bottom: 16px;">Loading Rerun\u2026</div>
        <div style="width: 200px;">
          <div style="background: #333; border-radius: 4px; height: 6px; overflow: hidden;">
            <div class="rerun-progress-bar" style="background: white; height: 100%; width: 0%; transition: width 0.2s;"></div>
          </div>
          <div class="rerun-progress-text" style="margin-top: 6px; font-size: 12px; color: #999;"></div>
        </div>
      </div>
    `;
        this.#loader.style.position = "absolute";
        this.#loader.style.inset = "0";
        parent.style.position = "relative";
        parent.append(this.#loader);
        const progress_bar = this.#loader.querySelector(".rerun-progress-bar");
        const progress_text = this.#loader.querySelector(".rerun-progress-text");
        const on_progress = (received, total) => {
            if (total != null && total > 0) {
                const pct = Math.min((received / total) * 100, 100);
                progress_bar.style.width = pct.toFixed(1) + "%";
                progress_text.textContent = `${Math.round(pct)}%`;
            }
            else {
                progress_text.textContent = format_mib(received);
            }
        };

        await delay(0);
        let base_url = options?.base_url;
        if (base_url) {
            delete options.base_url;
        }
        let WebHandle_class;
        const frame_scheduler = options.frame_scheduler;
        delete options.frame_scheduler;
        try {
            WebHandle_class = await load(base_url, on_progress, frame_scheduler);
        }
        catch (e) {
            this.#clearLoader();
            this.#fail("Failed to load rerun", String(e));
            throw e;
        }
        if (this.#state !== "starting") {
            this.#clearLoader();
            return;
        }
        const fullscreen = this.#allow_fullscreen
            ? {
                get_state: () => this.#fullscreen,
                on_toggle: () => this.toggle_fullscreen(),
            }
            : undefined;
        const on_viewer_event = (event_json) => {

            this.#dispatch_raw_event(event_json);

            let event = JSON.parse(event_json);
            this.#dispatch_event(event.type, event);
        };
        const login = options.login
            ? {
                signed_in_url: resolveAbsoluteUrl(options.login.signed_in_url),
                signed_out_url: resolveAbsoluteUrl(options.login.signed_out_url),
            }
            : undefined;
        this.#handle = new WebHandle_class({
            ...options,
            login,
            fullscreen,
            on_viewer_event,
        });
        try {
            await this.#handle.start(this.#canvas);
        }
        catch (e) {
            this.#clearLoader();
            this.#fail("Failed to start", String(e));
            throw e;
        }
        if (this.#state !== "starting") {
            this.#clearLoader();
            return;
        }
        this.#clearLoader();
        this.#state = "ready";
        this.#dispatch_event("ready");
        if (rrd) {
            this.open(rrd);
        }
        let self = this;
        function check_for_panic() {
            if (self.#handle?.has_panicked()) {
                self.#fail("Rerun has crashed.", self.#handle?.panic_message());
            }
            else {
                let delay_ms = 1000;
                setTimeout(check_for_panic, delay_ms);
            }
        }
        check_for_panic();
        return;
    }
    #raw_events = new Set();
    #dispatch_raw_event(event_json) {
        for (const callback of this.#raw_events) {
            callback(event_json);
        }
    }

    _on_raw_event(callback) {
        this.#raw_events.add(callback);
        return () => this.#raw_events.delete(callback);
    }
    #event_map = new Map();
    #dispatch_event(event, ...args) {

        setTimeout(() => {
            const callbacks = this.#event_map.get(event);
            if (callbacks) {
                for (const [callback, { once }] of [...callbacks.entries()]) {
                    callback(...args);
                    if (once)
                        callbacks.delete(callback);
                }
            }
        }, 0);
    }
    on(event, callback) {
        const callbacks = this.#event_map.get(event) ?? new Map();
        callbacks.set(callback, { once: false });
        this.#event_map.set(event, callbacks);
        return () => callbacks.delete(callback);
    }
    once(event, callback) {
        const callbacks = this.#event_map.get(event) ?? new Map();
        callbacks.set(callback, { once: true });
        this.#event_map.set(event, callbacks);
        return () => callbacks.delete(callback);
    }
    off(event, callback) {
        const callbacks = this.#event_map.get(event);
        if (callbacks) {
            callbacks.delete(callback);
        }
        else {
            console.warn("Attempted to call `WebViewer.off` with an unregistered callback. Are you passing in the same function instance?");
        }
    }

    get canvas() {
        return this.#canvas;
    }

    get ready() {
        return this.#state === "ready";
    }

    open(rrd) {
        if (!this.#handle) {
            throw new Error(`attempted to open \`${rrd}\` in a stopped viewer`);
        }
        const urls = Array.isArray(rrd) ? rrd : [rrd];
        for (const url of urls) {
            try {
                this.#handle.add_receiver(url);
            }
            catch (e) {
                this.#fail("Failed to open recording", String(e));
                throw e;
            }
        }
    }

    close(rrd) {
        if (!this.#handle) {
            throw new Error(`attempted to close \`${rrd}\` in a stopped viewer`);
        }
        const urls = Array.isArray(rrd) ? rrd : [rrd];
        for (const url of urls) {
            try {
                this.#handle.remove_receiver(url);
            }
            catch (e) {
                this.#fail("Failed to close recording", String(e));
                throw e;
            }
        }
    }

    save_recording() {
        if (!this.#handle) {
            throw new Error(`attempted to save recording in a stopped web viewer`);
        }
        const bytes = this.#handle.save_recording();
        return export_stream(bytes);
    }

    save_blueprint() {
        if (!this.#handle) {
            throw new Error(`attempted to save blueprint in a stopped web viewer`);
        }
        const bytes = this.#handle.save_blueprint();
        return export_stream(bytes);
    }

    stop() {
        if (this.#state === "stopped")
            return;
        if (this.#allow_fullscreen && this.#canvas && this.#fullscreen) {
            this.#minimize();
        }
        this.#state = "stopped";
        this.#canvas?.remove();
        this.#clearLoader();
        try {
            this.#handle?.destroy();
            this.#handle?.free();
        }
        catch (e) {
            this.#handle = null;
            throw e;
        }
        this.#canvas = null;
        this.#handle = null;
        this.#loader = null;
        this.#fullscreen = false;
        this.#allow_fullscreen = false;
    }
    #fail(message, error_message) {
        console.error("WebViewer failure:", message, error_message);
        if (this.canvas?.parentElement) {
            const parent = this.canvas.parentElement;
            parent.innerHTML = `
        <div style="display: flex; flex-direction: column; align-items: center; justify-content: center; height: 100%; color: white; font-family: sans-serif; background-color: #1c1c1c;">
          <h1 class="rerun-fail-message"></h1>
          <pre class="rerun-fail-error" style="text-align: left; white-space: pre-wrap; word-break: break-word; max-width: 90vw;"></pre>
          <button class="rerun-fail-clear-cache">Clear caches and reload</button>
        </div>
      `;
            parent.querySelector(".rerun-fail-message").textContent = message;
            const errorEl = parent.querySelector(".rerun-fail-error");
            if (error_message) {
                errorEl.textContent = error_message;
            }
            else {
                errorEl.remove();
            }
            parent.querySelector(".rerun-fail-clear-cache").addEventListener("click", async () => {
                if ("caches" in window) {
                    const keys = await caches.keys();
                    await Promise.all(keys.map((key) => caches.delete(key)));
                }
                window.location.reload();
            });
        }
        this.stop();
    }
    #clearLoader() {
        this.#loader?.remove();
        this.#loader = null;
    }

    open_channel(channel_name = "rerun-io/web-viewer") {
        if (!this.#handle) {
            throw new Error(`attempted to open channel \"${channel_name}\" in a stopped web viewer`);
        }
        const id = crypto.randomUUID();
        try {
            this.#handle.open_channel(id, channel_name);
        }
        catch (e) {
            this.#fail("Failed to open channel", String(e));
            throw e;
        }
        const on_send = ( data) => {
            if (!this.#handle) {
                throw new Error(`attempted to send data through channel \"${channel_name}\" to a stopped web viewer`);
            }
            try {
                this.#handle.send_rrd_to_channel(id, data);
            }
            catch (e) {
                this.#fail("Failed to send data", String(e));
                throw e;
            }
        };
        const on_send_table = ( data) => {
            if (!this.#handle) {
                throw new Error(`attempted to send data through channel \"${channel_name}\" to a stopped web viewer`);
            }
            try {
                this.#handle.send_table_to_channel(id, data);
            }
            catch (e) {
                this.#fail("Failed to send table", String(e));
                throw e;
            }
        };
        const on_close = () => {
            if (!this.#handle) {
                throw new Error(`attempted to send data through channel \"${channel_name}\" to a stopped web viewer`);
            }
            try {
                this.#handle.close_channel(id);
            }
            catch (e) {
                this.#fail("Failed to close channel", String(e));
                throw e;
            }
        };
        const get_state = () => this.#state;
        return new LogChannel(on_send, on_send_table, on_close, get_state);
    }

    override_panel_state(panel, state) {
        if (!this.#handle) {
            throw new Error(`attempted to set ${panel} panel to ${state} in a stopped web viewer`);
        }
        try {
            this.#handle.override_panel_state(panel, state);
        }
        catch (e) {
            this.#fail("Failed to override panel state", String(e));
            throw e;
        }
    }

    toggle_panel_overrides(value) {
        if (!this.#handle) {
            throw new Error(`attempted to toggle panel overrides in a stopped web viewer`);
        }
        try {
            this.#handle.toggle_panel_overrides(value);
        }
        catch (e) {
            this.#fail("Failed to toggle panel overrides", String(e));
            throw e;
        }
    }

    get_active_recording_id() {
        if (!this.#handle) {
            throw new Error(`attempted to get active recording id in a stopped web viewer`);
        }
        return this.#handle.get_active_recording_id() ?? null;
    }

    set_active_recording_id(value) {
        if (!this.#handle) {
            throw new Error(`attempted to set active recording id to ${value} in a stopped web viewer`);
        }
        this.#handle.set_active_recording_id(value);
    }

    get_playing(recording_id) {
        if (!this.#handle) {
            throw new Error(`attempted to get play state in a stopped web viewer`);
        }
        return this.#handle.get_playing(recording_id) || false;
    }

    set_playing(recording_id, value) {
        if (!this.#handle) {
            throw new Error(`attempted to set play state to ${value ? "playing" : "paused"} in a stopped web viewer`);
        }
        this.#handle.set_playing(recording_id, value);
    }

    get_current_time(recording_id, timeline) {
        if (!this.#handle) {
            throw new Error(`attempted to get current time in a stopped web viewer`);
        }
        return this.#handle.get_time_for_timeline(recording_id, timeline) || 0;
    }

    set_current_time(recording_id, timeline, time) {
        if (!this.#handle) {
            throw new Error(`attempted to set current time to ${time} in a stopped web viewer`);
        }
        this.#handle.set_time_for_timeline(recording_id, timeline, time);
    }

    get_active_timeline(recording_id) {
        if (!this.#handle) {
            throw new Error(`attempted to get active timeline in a stopped web viewer`);
        }
        return this.#handle.get_active_timeline(recording_id) ?? null;
    }

    set_active_timeline(recording_id, timeline) {
        if (!this.#handle) {
            throw new Error(`attempted to set active timeline to ${timeline} in a stopped web viewer`);
        }
        this.#handle.set_active_timeline(recording_id, timeline);
    }

    get_time_range(recording_id, timeline) {
        if (!this.#handle) {
            throw new Error(`attempted to get time range in a stopped web viewer`);
        }
        return this.#handle.get_timeline_time_range(recording_id, timeline);
    }

    toggle_fullscreen() {
        if (!this.#allow_fullscreen)
            return;
        if (!this.#handle || !this.#canvas) {
            throw new Error(`attempted to toggle fullscreen mode in a stopped web viewer`);
        }
        if (this.#fullscreen) {
            this.#minimize();
        }
        else {
            this.#maximize();
        }
    }
    set_credentials(access_token, email) {
        if (!this.#handle) {
            throw new Error(`attempted to set credentials in a stopped web viewer`);
        }
        this.#handle.set_credentials(access_token, email);
    }
    #minimize = () => { };
    #maximize = () => {
        _minimize_current_fullscreen_viewer?.();
        const canvas = this.#canvas;
        const rect = canvas.getBoundingClientRect();
        const sync_style_to_rect = () => {
            canvas.style.left = rect.left + "px";
            canvas.style.top = rect.top + "px";
            canvas.style.width = rect.width + "px";
            canvas.style.height = rect.height + "px";
        };
        const undo_style = () => canvas.removeAttribute("style");
        const transition = (callback) => setTimeout(() => requestAnimationFrame(callback), transition_delay_ms);
        canvas.classList.add(classes.fullscreen_base, classes.fullscreen_rect);
        sync_style_to_rect();
        requestAnimationFrame(() => {
            if (!this.#fullscreen)
                return;
            canvas.classList.add(classes.transition);
            transition(() => {
                if (!this.#fullscreen)
                    return;
                undo_style();
                document.body.classList.add(classes.hide_scrollbars);
                document.documentElement.classList.add(classes.hide_scrollbars);
                this.#dispatch_event("fullscreen", true);
            });
        });
        this.#minimize = () => {
            document.body.classList.remove(classes.hide_scrollbars);
            document.documentElement.classList.remove(classes.hide_scrollbars);
            sync_style_to_rect();
            canvas.classList.remove(classes.fullscreen_rect);
            transition(() => {
                if (this.#fullscreen)
                    return;
                undo_style();
                canvas.classList.remove(classes.fullscreen_base, classes.transition);
            });
            _minimize_current_fullscreen_viewer = null;
            this.#fullscreen = false;
            this.#dispatch_event("fullscreen", false);
        };
        _minimize_current_fullscreen_viewer = () => this.#minimize();
        this.#fullscreen = true;
    };
}
export class LogChannel {
    #on_send;
    #on_send_table;
    #on_close;
    #get_state;
    #closed = false;

    constructor(on_send, on_send_table, on_close, get_state) {
        this.#on_send = on_send;
        this.#on_send_table = on_send_table;
        this.#on_close = on_close;
        this.#get_state = get_state;
    }
    get ready() {
        return !this.#closed && this.#get_state() === "ready";
    }

    send_rrd(rrd_bytes) {
        if (!this.ready)
            return;
        this.#on_send(rrd_bytes);
    }
    send_table(table_bytes) {
        if (!this.ready)
            return;
        this.#on_send_table(table_bytes);
    }

    close() {
        if (!this.ready)
            return;
        this.#on_close();
        this.#closed = true;
    }
}
const classes = {
    hide_scrollbars: "rerun-viewer-hide-scrollbars",
    fullscreen_base: "rerun-viewer-fullscreen-base",
    fullscreen_rect: "rerun-viewer-fullscreen-rect",
    transition: "rerun-viewer-transition",
};
const transition_delay_ms = 100;
const css = `
  html.${classes.hide_scrollbars},
  body.${classes.hide_scrollbars} {
    scrollbar-gutter: auto !important;
    overflow: hidden !important;
  }

  .${classes.fullscreen_base} {
    position: fixed;
    z-index: 99999;
  }

  .${classes.transition} {
    transition: all ${transition_delay_ms / 1000}s linear;
  }

  .${classes.fullscreen_rect} {
    left: 0;
    top: 0;
    width: 100%;
    height: 100%;
  }
`;
function injectStyle() {
    const ID = "__rerun_viewer_style";
    if (document.getElementById(ID)) {

        return;
    }
    const style = document.createElement("style");
    style.id = ID;
    style.appendChild(document.createTextNode(css));
    document.head.appendChild(style);
}
function setupGlobalEventListeners() {
    window.addEventListener("keyup", (e) => {
        if (e.code === "Escape") {
            _minimize_current_fullscreen_viewer?.();
        }
    });
}
