const API_BASE = "/api";

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || `Request failed (${res.status})`);
  }
  return data;
}

export const api = {
  getState: (sessionId) =>
    request(sessionId ? `/state?session_id=${encodeURIComponent(sessionId)}` : "/state"),

  sendMessage: (sessionId, message) =>
    request("/chat", {
      method: "POST",
      body: JSON.stringify({ session_id: sessionId, message }),
    }),

  switchSession: (sessionId) =>
    request("/sessions/switch", {
      method: "POST",
      body: JSON.stringify({ session_id: sessionId }),
    }),

  forkSession: (sourceSessionId, newSessionId) =>
    request("/sessions/fork", {
      method: "POST",
      body: JSON.stringify({
        source_session_id: sourceSessionId,
        new_session_id: newSessionId,
      }),
    }),

  clearSession: (sessionId) =>
    request("/sessions/clear", {
      method: "POST",
      body: JSON.stringify({ session_id: sessionId }),
    }),

  addPin: (sessionId, rule) =>
    request("/pins", {
      method: "POST",
      body: JSON.stringify({ session_id: sessionId, rule }),
    }),

  removePin: (sessionId, index) =>
    request(`/pins/${index}?session_id=${encodeURIComponent(sessionId)}`, {
      method: "DELETE",
    }),

  upsertFact: (sessionId, key, value) =>
    request("/facts", {
      method: "POST",
      body: JSON.stringify({ session_id: sessionId, key, value }),
    }),

  forgetFact: (sessionId, key) =>
    request(
      `/facts/${encodeURIComponent(key)}?session_id=${encodeURIComponent(sessionId)}`,
      { method: "DELETE" }
    ),
};
