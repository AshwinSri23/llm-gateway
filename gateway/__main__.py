"""Run the gateway:  python -m gateway --config config.yaml"""
from __future__ import annotations

import argparse
import logging

from aiohttp import web

from .app import make_app
from .config import load


def main() -> None:
    ap = argparse.ArgumentParser(prog="gateway")
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load(a.config)
    web.run_app(make_app(cfg, config_path=a.config), host=cfg.listen_host, port=cfg.listen_port, access_log=None,
                print=None, handler_cancellation=True)     # a client that hangs up frees its slot


if __name__ == "__main__":
    main()
