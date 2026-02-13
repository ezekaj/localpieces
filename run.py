#!/usr/bin/env python3
"""Start LocalPieces server."""
import uvicorn
from localpieces.config import HOST, PORT

if __name__ == "__main__":
    uvicorn.run(
        "localpieces.main:create_app",
        factory=True,
        host=HOST,
        port=PORT,
        reload=False,
        log_level="info",
    )
