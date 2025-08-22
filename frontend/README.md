# Frontend — Fake News & Disaster Detector

A lightweight static UI (no build step) that talks to the FastAPI backend.

## How to use
1) Start your backend:
   ```bash
   uvicorn backend.app.main:app --reload --port 8000
   ```
2) Open `index.html` in your browser (double-click or `open index.html`).

## Config
- By default, the UI calls `http://localhost:8000`.
- To point to a different host/port, edit the `API_BASE` constant at the top of `app.js`.

## Features
- Paste tweet text, optionally include URL and upload an image.
- Shows Fake/Real + disaster predictions (Informative / Humanitarian / Damage) with probabilities.
- Helplines lookup by country/state.
