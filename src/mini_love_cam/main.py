from __future__ import annotations

import uvicorn


def run() -> None:
    uvicorn.run("mini_love_cam.app:app", host="127.0.0.1", port=8765)


if __name__ == "__main__":
    run()
