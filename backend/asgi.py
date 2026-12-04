"""ASGI entrypoint that serves the Flask application through Uvicorn."""

from a2wsgi import WSGIMiddleware

from backend.app import app as wsgi_app


# Retain the previous one-process / four-thread production capacity on Render.
app = WSGIMiddleware(wsgi_app, workers=4)
