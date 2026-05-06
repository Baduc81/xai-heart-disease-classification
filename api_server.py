"""Compatibility entrypoint for running the FastAPI app with uvicorn."""

from backend.api.app import app

__all__ = ["app"]
