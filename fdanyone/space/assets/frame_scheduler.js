export function createFrameScheduler(fps) {
    const callbacks = new Map();
    const observers = new Set();
    let nextId = 0, timer = null, frame = null, disposed = false;
    let loading = true, playing = false, visible = true;
    let awakeUntil = 0, interactiveUntil = 0;
    let deadline = 0, lastFrame = -Infinity, interval = 0;

    function cancelPending() {
        if (timer !== null) clearTimeout(timer);
        if (frame !== null) cancelAnimationFrame(frame);
        timer = frame = null;
    }
    function active(now) {
        return visible && (loading || playing || now < awakeUntil);
    }
    function schedule() {
        if (disposed || !callbacks.size) return;
        const now = performance.now();
        if (!active(now)) { cancelPending(); return; }
        const period = 1000 / (loading || now < interactiveUntil ? Math.max(60, fps) : fps);
        if (period !== interval) {
            interval = period;
            deadline = lastFrame + period;
            cancelPending();
        }
        if (timer !== null || frame !== null) return;
        const enqueue = () => {
            timer = null;
            frame = requestAnimationFrame(draw);
        };

        const delay = deadline - now - Math.min(1000 / 60, interval / 2);
        if (delay > 0) timer = setTimeout(enqueue, delay);
        else enqueue();
    }
    function draw(now) {
        frame = null;
        if (disposed || !active(now)) return;
        lastFrame = now;

        deadline = now - deadline >= interval ? now + interval : deadline + interval;
        const batch = [...callbacks.keys()];
        for (const id of batch) {
            const callback = callbacks.get(id);
            callbacks.delete(id);
            callback?.(now);
        }
        for (const callback of observers) callback(now);
        schedule();
    }
    function invalidate() {
        if (disposed) return;
        awakeUntil = performance.now() + 1000;
        schedule();
    }
    return {
        request(callback) {
            if (disposed) return 0;
            const id = ++nextId;
            callbacks.set(id, callback);
            schedule();
            return id;
        },
        cancel(id) {
            callbacks.delete(id);
            if (!callbacks.size) cancelPending();
        },
        invalidate,
        onFrame(callback) {
            observers.add(callback);
            return () => observers.delete(callback);
        },
        alignTime(seconds) {
            if (!playing || performance.now() < interactiveUntil || !Number.isFinite(seconds)) return;

            deadline = lastFrame + ((Math.floor(seconds * fps) + 1.5) / fps - seconds) * 1000;
            cancelPending();
            schedule();
        },
        interact() {
            interactiveUntil = performance.now() + 250;
            invalidate();
        },
        setPlaying(value) {
            loading = false;
            playing = value;
            invalidate();
        },
        setVisible(value) {
            visible = value;
            if (visible) invalidate();
            else cancelPending();
        },
        dispose() {
            disposed = true;
            cancelPending();
            callbacks.clear();
            observers.clear();
        }
    };
}
