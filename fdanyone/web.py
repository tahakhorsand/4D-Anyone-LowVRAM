import threading
import webbrowser

from fastapi import FastAPI

def create_app():
    return FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

def serve(app, *, host="127.0.0.1", port=7860, open_browser=False):
    import uvicorn

    config = uvicorn.Config(app, host=host, port=port, log_level="warning", timeout_graceful_shutdown=5)
    with config.bind_socket() as sock:
        bound_port = sock.getsockname()[1]
        print(f"Starting http://{host}:{bound_port}/", flush=True)
        if open_browser:
            display_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
            url = f"http://{'[' + display_host + ']' if ':' in display_host else display_host}:{bound_port}/"
            timer = threading.Timer(0.8, webbrowser.open, args=(url,))
            timer.daemon = True
            timer.start()
        uvicorn.Server(config).run(sockets=[sock])
