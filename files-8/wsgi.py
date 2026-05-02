"""WSGI entry-point for production hosts (Render, Railway, Fly, etc.)."""
from app import app, load_model

load_model()
