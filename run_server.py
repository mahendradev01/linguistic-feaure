"""Start the EFL-DSS API server."""

from __future__ import annotations

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="127.0.0.1",
        port=8100,
        reload=True,
        reload_dirs=["app", "knowledge"],
    )
