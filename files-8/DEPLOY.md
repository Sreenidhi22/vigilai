# VigilAI — Deployment Guide

The app has **two parts** that must be hosted separately:

| Part | What it is | Where to host |
|---|---|---|
| **Frontend** (`dist/index.html`) | Static webpage — webcam UI, dashboard | InfinityFree, Netlify, Cloudflare Pages, GitHub Pages |
| **Backend** (`app.py` + Python + YOLOv8) | AI inference server | Render.com, Hugging Face Spaces, ngrok tunnel, your own server |

> **InfinityFree only supports PHP + MySQL — it cannot run Python.** That's why the backend goes elsewhere. The browser then connects from the InfinityFree frontend to the Python backend over HTTPS.

---

## Recommended: Netlify Drop + Render.com (5 min, free, permanent link)

This is the cleanest "send a hyperlink to the client" path.

### A. Backend on Render.com (free, always-on HTTPS)

1. Push this folder to a new GitHub repo:
   ```bash
   cd /Users/nidhi/Downloads/files-8
   git init && git add . && git commit -m "VigilAI"
   gh repo create vigilai --public --source=. --push
   ```
   *(Or upload via github.com → New repository → Upload files.)*

2. Go to <https://render.com> → sign up with GitHub.
3. **New → Web Service → connect the `vigilai` repo.**
4. Render auto-detects `render.yaml` in the repo. Click **Apply**.
5. Wait ~5–8 min for the first build (downloads YOLOv8 models, installs `ultralytics`).
6. Once it shows **Live**, copy the public URL — looks like `https://vigilai-backend.onrender.com`.
7. Test it: visit `https://vigilai-backend.onrender.com/status` — should return JSON.

> **Free tier limits:** the Render free instance sleeps after 15 min of inactivity. First request after sleep takes ~30 s to wake up (model reloads). Plenty for demos; upgrade to **Starter ($7/mo)** for always-on.

### B. Frontend on Netlify Drop (no account, 30 seconds)

1. Open <https://app.netlify.com/drop>
2. Drag the **`dist`** folder (containing `index.html`) into the drop zone.
3. Netlify gives you an instant HTTPS URL like `https://amazing-curie-12abcd.netlify.app`.
4. *(Optional)* Sign up to claim the site and set a custom name like `https://vigilai.netlify.app`.

### C. Build the shareable link

Combine the two URLs using a query parameter — the page will auto-fill the backend field:

```
https://vigilai.netlify.app/?backend=https://vigilai-backend.onrender.com
```

Send that to your client. They click it, hit **CONNECT**, then **START CAM** — done.

---

## Alternative A: InfinityFree (frontend) + ngrok (backend)

Use this if you specifically want InfinityFree for the frontend.

### A. Backend via ngrok (runs from your own laptop)

1. Install ngrok: <https://ngrok.com/download> + sign up (free).
2. In one terminal:
   ```bash
   cd /Users/nidhi/Downloads/files-8
   python3 app.py
   ```
3. In another terminal:
   ```bash
   ngrok http 5050
   ```
4. Copy the `https://xxxx-xx-xx-xx.ngrok-free.app` URL it prints.

> Your laptop must stay on while the client is using the demo. ngrok URLs change every restart on the free plan — use a paid plan ($8/mo) for a fixed subdomain.

### B. Upload frontend to InfinityFree

1. Go to <https://www.infinityfree.com> and sign up.
2. Create a free website — get a subdomain like `vigilai.rf.gd`.
3. Open the **Control Panel → File Manager → htdocs/**.
4. Upload `dist/index.html`.
5. Visit `https://vigilai.rf.gd` — the page loads.

### C. Build the shareable link

```
https://vigilai.rf.gd/?backend=https://xxxx-xx-xx-xx.ngrok-free.app
```

---

## Alternative B: Hugging Face Spaces (backend, more RAM than Render)

HF Spaces gives you 16 GB RAM on the free CPU plan (vs 512 MB on Render) — better for YOLO.

1. Sign up at <https://huggingface.co>.
2. Create a new **Space** → Docker → public.
3. Upload `app.py`, `wsgi.py`, `requirements.txt`, both `.pt` files.
4. Add a `Dockerfile`:
   ```Dockerfile
   FROM python:3.11-slim
   RUN apt-get update && apt-get install -y libgl1 libglib2.0-0
   WORKDIR /app
   COPY requirements.txt .
   RUN pip install --no-cache-dir -r requirements.txt
   COPY . .
   EXPOSE 7860
   CMD ["gunicorn", "wsgi:app", "--workers", "1", "--timeout", "180", "--bind", "0.0.0.0:7860"]
   ```
5. Space builds automatically. Public URL: `https://your-username-vigilai.hf.space`.

---

## Alternative C: Frontend also on Render.com

Render also hosts static sites for free.

1. After deploying the backend, **New → Static Site → same repo**.
2. Publish directory: `dist`.
3. Get a URL like `https://vigilai-frontend.onrender.com`.

---

## Files relevant to deployment

| File | Purpose |
|---|---|
| `requirements.txt` | Python dependencies for the backend |
| `wsgi.py` | Entry-point for production (loads YOLO models on startup) |
| `Procfile` | Tells Render/Heroku/Railway how to run the server |
| `render.yaml` | One-click deploy config for Render.com |
| `.gitignore` | Keeps junk out of the repo |
| `dist/index.html` | Clean copy of the frontend ready for static-host upload |

---

## Troubleshooting

**"BACKEND BLOCKED (HTTP)" warning in the dashboard**
→ Your frontend is on HTTPS but the backend URL is HTTP. Browsers block this. Use an HTTPS backend (ngrok, Render, HF Spaces all give HTTPS by default).

**Backend takes 30 s to respond on first click**
→ Render's free tier sleeps after 15 min idle. First request wakes it up. Upgrade to Starter ($7/mo) for always-on, or use HF Spaces (no sleep).

**"Out of memory" on Render free tier**
→ 512 MB is tight for both pose + weapon model. Either:
- Comment out the secondary weapon model load in `load_model()`, **or**
- Move to HF Spaces (16 GB RAM free), **or**
- Upgrade Render to Starter (512 MB → 2 GB).

**Webcam doesn't open on the client's phone**
→ Modern browsers require HTTPS for camera access. As long as you're using the Netlify / InfinityFree / Render HTTPS URL, you're fine.

**Client sees old version after I redeploy**
→ Hard-refresh: `Ctrl+Shift+R` (Windows/Linux) or `Cmd+Shift+R` (Mac).
