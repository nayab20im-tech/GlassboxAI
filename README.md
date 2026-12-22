# Context-Aware AI Memory Engine (React + Flask + Gemini + MongoDB)

A full-stack, stateful AI chatbot built with **React (Vite)**, **Flask REST API**, **Python 3.13**, **Google GenAI SDK (`gemini-4-helium`)**, and **MongoDB**.

## Architecture

```text
ai-chatbot-memory-engine/
├── api.py                 # Flask REST API (/api/state, /api/chat, /api/facts, /api/pins, /api/sessions/*)
├── context_engine.py      # Token budgeting, dynamic 4-layer prompt, rolling summary & fact extraction
├── memory_base.py         # Abstract Repository interface (BaseMemoryStore)
├── memory_mongo.py        # 3-collection MongoDB engine (messages, sessions, user_facts)
├── memory_ram.py          # In-memory fallback implementing the exact same contract
├── main.py                # Optional CLI runner
├── test_memory.py         # 7 offline unit tests
├── benchmark.py           # Offline token savings benchmark
├── requirements.txt       # Python dependencies (including Flask + Flask-CORS)
└── frontend/              # React + Vite Glass-Box Memory Inspector UI
    ├── package.json
    ├── vite.config.js     # Proxies /api -> http://127.0.0.1:5000
    └── src/
        ├── App.jsx
        ├── App.css
        ├── api.js
        └── main.jsx
```

## Run Locally (Windows / PowerShell)

### Terminal 1 — Flask Backend
```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Paste GEMINI_API_KEY and MONGODB_URI into .env
python api.py
```

### Terminal 2 — React Frontend
```powershell
cd frontend
npm install
npm run dev
```

Open **`http://localhost:5173`** in your browser.
