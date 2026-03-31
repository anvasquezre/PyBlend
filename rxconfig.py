"""Reflex configuration file for Recipe Optimization App."""

import reflex as rx

config = rx.Config(
    app_name="app",
    db_url="sqlite:///reflex.db",
    loglevel=rx.constants.LogLevel.INFO,
)
