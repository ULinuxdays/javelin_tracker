from __future__ import annotations

import os

from . import create_app

app = create_app()

def _truthy(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() not in {"0", "false", "no", "off", ""}


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5001)),
        debug=_truthy(os.environ.get("FLASK_DEBUG")),
    )
