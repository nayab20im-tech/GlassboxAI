import { useEffect, useRef, useState } from "react";
import { api } from "./api";

export default function App() {
  const [state, setState] = useState(null);
  const [loading, setLoading] = useState(true);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState("");
  const [toasts, setToasts] = useState([]);

  // Chat input
  const [input, setInput] = useState("");

  // Sidebar UI state
  const [activeTab, setActiveTab] = useState("facts");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(true);
  const [showSuperseded, setShowSuperseded] = useState(false);
  const [newSessionName, setNewSessionName] = useState("");
  const [forkName, setForkName] = useState("");
  const [sessionModal, setSessionModal] = useState(null); // "new" | "fork" | null
  const [pinText, setPinText] = useState("");
  const [factKey, setFactKey] = useState("");
  const [factValue, setFactValue] = useState("");
  const [showRawJson, setShowRawJson] = useState(false);
  const [showSystemPrompt, setShowSystemPrompt] = useState(false);
  const [theme, setTheme] = useState(() => localStorage.getItem("glassbox-theme") || "system");

  const chatEndRef = useRef(null);

  const pushToast = (text, kind = "info") => {
    const id = `${Date.now()}_${Math.random()}`;
    setToasts((prev) => [...prev, { id, text, kind }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 4500);
  };

  const loadState = async (sessionId) => {
    try {
      setError("");
      const data = await api.getState(sessionId);
      setState(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadState();
  }, []);

  useEffect(() => {
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    const apply = () => {
      document.documentElement.dataset.theme = theme === "system" ? (media.matches ? "dark" : "light") : theme;
    };
    localStorage.setItem("glassbox-theme", theme);
    apply();
    if (theme === "system") {
      media.addEventListener?.("change", apply);
      return () => media.removeEventListener?.("change", apply);
    }
  }, [theme]);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [state?.messages?.length, sending]);

  const handleSend = async (e) => {
    e?.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || sending || !state) return;

    const optimisticMsg = {
      id: `temp_${Date.now()}`,
      role: "user",
      content: trimmed,
      token_count: Math.max(1, Math.floor(trimmed.length / 4)),
      compressed: false,
    };

    setState((prev) => ({ ...prev, messages: [...prev.messages, optimisticMsg] }));
    setInput("");
    setSending(true);
    setError("");

    try {
      const res = await api.sendMessage(state.session_id, trimmed);
      setState(res.state);

      for (const fc of res.fact_changes || []) {
        if (fc.action === "added") {
          pushToast(`Fact saved: ${fc.key} = ${fc.value}`, "success");
        } else if (fc.action === "updated") {
          pushToast(
            `Fact updated: ${fc.key} = ${fc.value} (was ${fc.previous_value})`,
            "success"
          );
        }
      }
      if (res.summary_updated) {
        pushToast("Older turns compressed into rolling summary", "info");
      }
      for (const warn of res.warnings || []) {
        pushToast(warn, "warn");
      }
    } catch (err) {
      setError(err.message);
      // Remove optimistic message because backend rolled it back cleanly
      await loadState(state.session_id);
    } finally {
      setSending(false);
    }
  };

  const handleSwitchSession = async (sessionId) => {
    try {
      const next = await api.switchSession(sessionId);
      setState(next);
      setSessionModal(null);
      setNewSessionName("");
      pushToast(`Switched to session '${next.session_id}'`);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleForkSession = async (e) => {
    e.preventDefault();
    if (!forkName.trim() || !state) return;
    try {
      const res = await api.forkSession(state.session_id, forkName.trim());
      setState(res.state);
      setSessionModal(null);
      setForkName("");
      pushToast(
        `Forked '${res.state.session_id}' (${res.copied_messages} msgs cloned)`,
        "success"
      );
    } catch (err) {
      setError(err.message);
    }
  };

  const handleClearSession = async () => {
    if (!state) return;
    if (!window.confirm(`Clear all messages & rolling summary for '${state.session_id}'?`)) {
      return;
    }
    try {
      const next = await api.clearSession(state.session_id);
      setState(next);
      pushToast(`Cleared session '${next.session_id}'`);
    } catch (err) {
      setError(err.message);
    }
  };

  const handleAddPin = async (e) => {
    e.preventDefault();
    if (!pinText.trim() || !state) return;
    try {
      const next = await api.addPin(state.session_id, pinText.trim());
      setState(next);
      setPinText("");
      pushToast("Pinned new instruction", "success");
    } catch (err) {
      setError(err.message);
    }
  };

  const handleRemovePin = async (indexOneBased) => {
    try {
      const next = await api.removePin(state.session_id, indexOneBased);
      setState(next);
      pushToast("Unpinned rule");
    } catch (err) {
      setError(err.message);
    }
  };

  const handleAddFact = async (e) => {
    e.preventDefault();
    if (!factKey.trim() || !factValue.trim() || !state) return;
    try {
      const res = await api.upsertFact(state.session_id, factKey.trim(), factValue.trim());
      setState(res.state);
      setFactKey("");
      setFactValue("");
      pushToast(
        `Fact ${res.outcome.action}: ${res.outcome.key} = ${res.outcome.value}`,
        "success"
      );
    } catch (err) {
      setError(err.message);
    }
  };

  const handleForgetFact = async (key) => {
    try {
      const next = await api.forgetFact(state.session_id, key);
      setState(next);
      pushToast(`Forgot fact '${key}'`);
    } catch (err) {
      setError(err.message);
    }
  };

  if (loading) {
    return (
      <div className="splash">
        <div className="spinner" />
        <p>Connecting to Flask API &amp; MongoDB...</p>
      </div>
    );
  }

  if (!state) {
    return (
      <div className="splash">
        <h2>Cannot connect to Flask backend</h2>
        <p className="error-text">{error || "Ensure `python api.py` is running on port 5000."}</p>
        <button className="btn btn-primary" onClick={() => loadState()}>
          Retry Connection
        </button>
      </div>
    );
  }

  const budgetPct = Math.min(
    100,
    Math.round((state.window_tokens / Math.max(1, state.max_window_tokens)) * 100)
  );
  const visibleFacts = showSuperseded
    ? state.facts
    : state.facts.filter((f) => f.status === "active");

  return (
    <div className={`app-shell ${sidebarCollapsed ? "sidebar-collapsed" : "sidebar-expanded"}`}>

      {/* Toast Notifications */}
      <div className="toast-stack">
        {toasts.map((t) => (
          <div key={t.id} className={`toast toast-${t.kind}`}>
            {t.text}
          </div>
        ))}
      </div>

      {/* LEFT SIDEBAR: GLASS-BOX MEMORY INSPECTOR */}
      <aside className="sidebar">
        <button className="rail-toggle" onClick={() => setSidebarCollapsed((v) => !v)} aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"} title={sidebarCollapsed ? "Open memory panel" : "Collapse sidebar"}>{sidebarCollapsed ? "☰" : "×"}</button>
        <div className="brand">
          <div className="brand-dot" />
          <div>
            <h1>Glassbox</h1>
            <p className="muted">
              Your AI workspace
            </p>
          </div>
        </div>

        <nav className="rail-nav" aria-label="Workspace navigation">
          <button className="rail-icon active" title="New chat" onClick={() => { setSessionModal("new"); setSidebarCollapsed(false); }}>＋</button>
          <button className={`rail-icon ${activeTab === "facts" ? "active" : ""}`} title="Memory facts" onClick={() => { setActiveTab("facts"); setSidebarCollapsed(false); }}>✧</button>
          <button className={`rail-icon ${activeTab === "pins" ? "active" : ""}`} title="Pinned rules" onClick={() => { setActiveTab("pins"); setSidebarCollapsed(false); }}>⌑</button>
          <button className={`rail-icon ${activeTab === "context" ? "active" : ""}`} title="Context inspector" onClick={() => { setActiveTab("context"); setSidebarCollapsed(false); }}>◫</button>
        </nav>

        {/* Sessions */}
        <section className="panel">
          <div className="panel-title">CHATS</div>
          <select
            className="select"
            value={state.session_id}
            onChange={(e) => handleSwitchSession(e.target.value)}
          >
            {state.sessions.map((s) => (
              <option key={s.session_id} value={s.session_id}>
                {s.session_id} ({s.messages} msgs)
              </option>
            ))}
          </select>

          <div className="btn-row">
            <button
              className="btn"
              onClick={() => setSessionModal(sessionModal === "new" ? null : "new")}
            >
              ＋ New chat
            </button>
            <button
              className="btn"
              onClick={() => setSessionModal(sessionModal === "fork" ? null : "fork")}
            >
              Fork
            </button>
            <button className="btn btn-danger" onClick={handleClearSession}>
              Clear
            </button>
          </div>

          {sessionModal === "new" && (
            <form
              className="inline-form"
              onSubmit={(e) => {
                e.preventDefault();
                if (newSessionName.trim()) handleSwitchSession(newSessionName.trim());
              }}
            >
              <input
                className="input"
                placeholder="Name this chat"
                value={newSessionName}
                onChange={(e) => setNewSessionName(e.target.value)}
                autoFocus
              />
              <button className="btn btn-primary" type="submit">
                Go
              </button>
            </form>
          )}

          {sessionModal === "fork" && (
            <form className="inline-form" onSubmit={handleForkSession}>
              <input
                className="input"
                placeholder="Name this branch"
                value={forkName}
                onChange={(e) => setForkName(e.target.value)}
                autoFocus
              />
              <button className="btn btn-primary" type="submit">
                Fork
              </button>
            </form>
          )}
        </section>

        {/* Compact usage summary */}
        <section className="usage-card">
          <div className="usage-heading">
            <span>CONTEXT USAGE</span>
            <strong>{state.window_tokens.toLocaleString()} <small>/ {state.max_window_tokens.toLocaleString()}</small></strong>
          </div>
          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${budgetPct}%` }} />
          </div>
          <div className="usage-meta">
            <span>{state.stats.total_turns} turns</span>
            <span>{state.stats.archived_messages} archived</span>
            <span>{state.stats.summary_updates} summaries</span>
          </div>
        </section>

        {/* Inspector Tabs */}
        <div className="tabs">
          <button
            className={`tab ${activeTab === "facts" ? "active" : ""}`}
            onClick={() => setActiveTab("facts")}
          >
            Facts ({state.facts.filter((f) => f.status === "active").length})
          </button>
          <button
            className={`tab ${activeTab === "pins" ? "active" : ""}`}
            onClick={() => setActiveTab("pins")}
          >
            Pins ({state.pinned_rules.length})
          </button>
          <button
            className={`tab ${activeTab === "context" ? "active" : ""}`}
            onClick={() => setActiveTab("context")}
          >
            Context
          </button>
        </div>

        <div className="tab-body">
          {activeTab === "facts" && (
            <div>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={showSuperseded}
                  onChange={(e) => setShowSuperseded(e.target.checked)}
                />
                <span>Show superseded history</span>
              </label>

              {visibleFacts.length === 0 ? (
                <p className="empty-hint">
                  No facts yet. Mention your name, tech stack, or goals in chat.
                </p>
              ) : (
                <ul className="item-list">
                  {visibleFacts.map((fact, idx) => {
                    const active = fact.status === "active";
                    return (
                      <li key={`${fact.key}_${idx}`} className={active ? "" : "superseded"}>
                        <div>
                          <span className="fact-key">{fact.key}</span>
                          <span className="fact-val">{fact.value}</span>
                        </div>
                        {active ? (
                          <button
                            className="icon-btn"
                            title="Forget fact"
                            onClick={() => handleForgetFact(fact.key)}
                          >
                            &times;
                          </button>
                        ) : (
                          <span className="badge-muted">old</span>
                        )}
                      </li>
                    );
                  })}
                </ul>
              )}

              <form className="stack-form" onSubmit={handleAddFact}>
                <div className="panel-title">SAVE A MEMORY</div>
                <input
                  className="input"
                  placeholder="Fact name"
                  value={factKey}
                  onChange={(e) => setFactKey(e.target.value)}
                />
                <input
                  className="input"
                  placeholder="What should I remember?"
                  value={factValue}
                  onChange={(e) => setFactValue(e.target.value)}
                />
                <button className="btn btn-primary" type="submit">
                  Save Fact
                </button>
              </form>
            </div>
          )}

          {activeTab === "pins" && (
            <div>
              {state.pinned_rules.length === 0 ? (
                <p className="empty-hint">
                  Pinned rules stay locked in Gemini&apos;s system instruction across every turn.
                </p>
              ) : (
                <ul className="item-list">
                  {state.pinned_rules.map((rule, idx) => (
                    <li key={idx}>
                      <span className="pin-text">
                        <strong>{idx + 1}.</strong> {rule}
                      </span>
                      <button
                        className="icon-btn"
                        title="Unpin rule"
                        onClick={() => handleRemovePin(idx + 1)}
                      >
                        &times;
                      </button>
                    </li>
                  ))}
                </ul>
              )}

              <form className="stack-form" onSubmit={handleAddPin}>
                <div className="panel-title">PIN A RULE</div>
                <input
                  className="input"
                  placeholder="Add a rule to always follow"
                  value={pinText}
                  onChange={(e) => setPinText(e.target.value)}
                />
                <button className="btn btn-primary" type="submit">
                  Pin Rule
                </button>
              </form>
            </div>
          )}

          {activeTab === "context" && (
            <div className="context-tab">
              <div className="panel-title">Rolling Summary</div>
              <div className="summary-box">
                {state.rolling_summary ||
                  "No rolling summary yet. Compresses automatically once older turns build up."}
              </div>

              <button
                className="btn full-width"
                onClick={() => setShowRawJson((v) => !v)}
              >
                {showRawJson ? "Hide" : "Inspect"} Raw Window JSON ({state.raw_window.length} msgs)
              </button>
              {showRawJson && (
                <pre className="code-box">{JSON.stringify(state.raw_window, null, 2)}</pre>
              )}

              <button
                className="btn full-width"
                onClick={() => setShowSystemPrompt((v) => !v)}
              >
                {showSystemPrompt ? "Hide" : "Inspect"} Active System Prompt
              </button>
              {showSystemPrompt && <pre className="code-box">{state.system_prompt}</pre>}
            </div>
          )}
        </div>
      </aside>

      {/* MAIN CHAT WORKSPACE */}
      <main className="chat-main">
        <header className="chat-header">
          <div>
            <h2>{state.session_id}</h2>
            <p className="muted">
              Active raw window: {state.stats.active_window_messages} messages (~{state.window_tokens}{" "}
              tokens)
            </p>
          </div>
          <div className="header-actions">
            <label className="theme-label" htmlFor="theme-select">Theme</label>
            <select id="theme-select" className="theme-select" value={theme} onChange={(e) => setTheme(e.target.value)} aria-label="Choose appearance">
              <option value="light">Light</option><option value="dark">Dark</option><option value="system">System</option>
            </select>
            <span className="status-pill">Live &middot; {state.backend}</span>
          </div>
        </header>

        {error && (
          <div className="error-banner">
            <span>{error}</span>
            <button className="icon-btn" onClick={() => setError("")}>
              &times;
            </button>
          </div>
        )}

        <div className="chat-feed">
          {state.messages.length === 0 ? (
            <div className="welcome-card">
              <div className="welcome-mark">✦</div>
              <span className="welcome-eyebrow">YOUR PERSONAL AI WORKSPACE</span>
              <h3>Clear thoughts.<br /><span>Better conversations.</span></h3>
              <p>Ask anything, explore ideas, or pick up where you left off. Glassbox keeps useful context close without getting in your way.</p>
              <div className="welcome-note"><span className="welcome-pulse" /> Memory is ready when you are</div>
            </div>
          ) : (
            state.messages.map((msg) => (
              <div
                key={msg.id}
                className={`msg-row ${msg.role === "user" ? "msg-user" : "msg-model"}`}
              >
                <div className="msg-bubble">
                  <div className="msg-content">{msg.content}</div>
                  <div className="msg-meta">
                    <span className={msg.compressed ? "tag-compressed" : "tag-active"}>
                      {msg.compressed ? "Compressed in summary" : "Active window"}
                    </span>
                    <span>~{msg.token_count} tok</span>
                  </div>
                </div>
              </div>
            ))
          )}

          {sending && (
            <div className="msg-row msg-model">
              <div className="msg-bubble thinking">
                <div className="spinner-sm" />
                <span>Generating reply &amp; updating memory...</span>
              </div>
            </div>
          )}
          <div ref={chatEndRef} />
        </div>

        <form className="chat-composer" onSubmit={handleSend}>
          <textarea
            className="composer-input"
            rows={1}
            placeholder="Ask Glassbox anything..."
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSend();
              }
            }}
            disabled={sending}
          />
          <button
            className="btn btn-primary send-btn"
            type="submit"
            disabled={sending || !input.trim()}
          >
            {sending ? "..." : "Send"}
          </button>
        </form>
      </main>
    </div>
  );
}
