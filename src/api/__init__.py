"""Web API of the P0 pipeline. Contract: docs/api/openapi.yaml.

The real server does not exist yet; ``src/api/dev_server.py`` serves finished runs to the UI.
"""

from .result import build_recording, build_result

__all__ = ["build_recording", "build_result"]
