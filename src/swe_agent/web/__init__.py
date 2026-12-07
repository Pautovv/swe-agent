"""FastAPI web server and SSE streaming interface for swe-agent."""

from swe_agent.web.server import app, create_app

__all__ = ["app", "create_app"]
