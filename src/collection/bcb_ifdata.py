#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compatibilidade com `make collect`: delega a `download_ifdata`."""
from __future__ import annotations

from src.collection.download_ifdata import principal


if __name__ == "__main__":
    raise SystemExit(principal())
