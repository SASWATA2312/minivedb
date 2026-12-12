"""WSGI entry point for Vercel."""

from minivedb.api import create_app


app = create_app()
