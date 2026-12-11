// Determine API base URL cleanly whether served via FastAPI (/ui) or a separate static dev server
const API_BASE = (() => {
  if (window.API_BASE_URL) return window.API_BASE_URL;
  if (window.location.protocol.startsWith("http") && window.location.port === "8000") {
    return window.location.origin;
  }
  return "http://127.0.0.1:8000";
})();

// Application state
let currentSessionId = localStorage.getItem("ai_assistant_session_id") || createSessionId();
localStorage.setItem("ai_assistant_session_id", currentSessionId);

function createSessionId() {
  const randomPart = Math.random().toString(36).substring(2, 8);
  return `session-${Date.now().toString(36)}-${randomPart}`;
}

function showToast(message, durationMs = 3500) {
  const toast = document.getElementById("globalToast");
  toast.textContent = message;
  toast.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => toast.classList.add("hidden"), durationMs);
}

async function apiFetch(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options);
  const contentType = response.headers.get("content-type") || "";
  const data = contentType.includes("application/json")
    ? await response.json()
    : await response.text();

  if (!response.ok) {
    const detail =
      typeof data === "object" && data !== null && data.detail
        ? typeof data.detail === "string"
          ? data.detail
          : JSON.stringify(data.detail)
        : `Request failed with status ${response.status}`;
    throw new Error(detail);
  }
  return data;
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text ?? "";
  return div.innerHTML;
}

function formatDate(isoString) {
  if (!isoString) return "--";
  const d = new Date(isoString);
  return Number.isNaN(d.getTime()) ? isoString : d.toLocaleString();
}

// Navigation
function switchSection(sectionName) {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.section === sectionName);
  });
  document.querySelectorAll(".page-section").forEach((sec) => {
    sec.classList.toggle("active", sec.id === `section-${sectionName}`);
  });
  document.getElementById("sidebar").classList.remove("open");

  if (sectionName === "dashboard") loadDashboard();
  if (sectionName === "chat") loadChatView();
  if (sectionName === "classifier") loadPredictionsHistory();
  if (sectionName === "documents") loadDocuments();
  if (sectionName === "history") loadHistoryPage();
}

// Health check
async function loadHealth() {
  const apiBadge = document.getElementById("apiStatusBadge");
  const dbBadge = document.getElementById("dbStatusBadge");
  const mlBadge = document.getElementById("mlStatusBadge");
  const geminiBadge = document.getElementById("geminiStatusBadge");
  const mobileDot = document.getElementById("mobileStatusDot");
  const swaggerLink = document.getElementById("swaggerLink");
  swaggerLink.href = `${API_BASE}/docs`;

  try {
    const health = await apiFetch("/health");
    apiBadge.textContent = "Online";
    apiBadge.className = "badge badge-success";

    dbBadge.textContent = health.database === "connected" ? "Connected" : "Error";
    dbBadge.className =
      health.database === "connected" ? "badge badge-success" : "badge badge-danger";

    mlBadge.textContent = health.model_loaded ? "Ready" : "Not Trained";
    mlBadge.className = health.model_loaded ? "badge badge-success" : "badge badge-warning";

    geminiBadge.textContent = health.gemini_configured ? "Configured" : "Missing";
    geminiBadge.className =
      health.gemini_configured ? "badge badge-success" : "badge badge-warning";

    mobileDot.style.background = "#059669";
  } catch {
    apiBadge.textContent = "Offline";
    apiBadge.className = "badge badge-danger";
    mobileDot.style.background = "#dc2626";
  }
}

// Dashboard
async function loadDashboard() {
  await loadHealth();
  try {
    const [sessions, docs, predictions, evalSummary] = await Promise.all([
      apiFetch("/history"),
      apiFetch("/documents"),
      apiFetch("/predictions"),
      apiFetch("/model/evaluation"),
    ]);

    document.getElementById("kpiSessions").textContent = sessions.length;
    document.getElementById("kpiDocuments").textContent = docs.length;
    document.getElementById("kpiPredictions").textContent = predictions.length;

    renderEvaluationSummary(evalSummary);
  } catch (err) {
    showToast(`Dashboard refresh error: ${err.message}`);
  }
}

function renderEvaluationSummary(evalSummary) {
  const evalContainer = document.getElementById("modelEvalContainer");
  const compContainer = document.getElementById("modelComparisonContainer");
  const selectedEl = document.getElementById("kpiSelectedModel");
  const f1El = document.getElementById("kpiTestF1");
  const datasetBadge = document.getElementById("evalDatasetBadge");

  if (!evalSummary.available || !evalSummary.details) {
    selectedEl.textContent = "Not Trained";
    f1El.textContent = "Run python -m ml.train";
    evalContainer.innerHTML =
      '<p class="muted-text">No evaluation_results.json found. Train the ML model to inspect real metrics.</p>';
    compContainer.innerHTML = '<p class="muted-text">No comparison metrics available yet.</p>';
    return;
  }

  const d = evalSummary.details;
  const test = d.test_evaluation || {};
  const cm = test.confusion_matrix || [
    [0, 0],
    [0, 0],
  ];

  selectedEl.textContent = evalSummary.selected_model || "--";
  f1El.textContent = `Held-out test F1: ${test.f1_score ?? "--"} | Macro F1: ${test.macro_f1 ?? "--"}`;
  datasetBadge.textContent = `${d.total_samples ?? "--"} samples`;

  evalContainer.innerHTML = `
    <p class="muted-text" style="margin-bottom: 12px;">
      <strong>Dataset:</strong> ${escapeHtml(d.dataset_name || "N/A")}<br/>
      <strong>Split:</strong> ${d.train_val_samples ?? "--"} train/CV &middot; ${d.test_samples ?? "--"} held-out test
    </p>
    <div class="metric-grid">
      <div class="metric-tile"><span>Accuracy</span><strong>${(test.accuracy * 100).toFixed(2)}%</strong></div>
      <div class="metric-tile"><span>F1-Score (Offensive)</span><strong>${(test.f1_score * 100).toFixed(2)}%</strong></div>
      <div class="metric-tile"><span>Precision</span><strong>${(test.precision * 100).toFixed(2)}%</strong></div>
      <div class="metric-tile"><span>Recall</span><strong>${(test.recall * 100).toFixed(2)}%</strong></div>
    </div>
    <h4 style="font-size: 0.85rem; margin-bottom: 8px;">Held-Out Test Confusion Matrix</h4>
    <table class="data-table">
      <thead>
        <tr>
          <th>Actual \\ Predicted</th>
          <th>Normal</th>
          <th>Abuse / Offensive</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>Normal</strong></td>
          <td>${cm[0]?.[0] ?? 0}</td>
          <td>${cm[0]?.[1] ?? 0}</td>
        </tr>
        <tr>
          <td><strong>Abuse / Offensive</strong></td>
          <td>${cm[1]?.[0] ?? 0}</td>
          <td>${cm[1]?.[1] ?? 0}</td>
        </tr>
      </tbody>
    </table>
  `;

  const comparison = d.validation_comparison || {};
  const rows = Object.entries(comparison)
    .map(([name, m]) => {
      const isWinner = name === d.selected_model;
      return `
        <tr>
          <td>
            <strong>${escapeHtml(name)}</strong>
            ${isWinner ? '<span class="badge badge-success" style="margin-left:6px;">Selected</span>' : ""}
          </td>
          <td>${(m.cv_accuracy * 100).toFixed(2)}%</td>
          <td>${(m.cv_precision * 100).toFixed(2)}%</td>
          <td>${(m.cv_recall * 100).toFixed(2)}%</td>
          <td><strong>${(m.cv_macro_f1 * 100).toFixed(2)}%</strong></td>
        </tr>
      `;
    })
    .join("");

  compContainer.innerHTML = `
    <table class="data-table">
      <thead>
        <tr>
          <th>Model</th>
          <th>CV Acc</th>
          <th>CV Prec</th>
          <th>CV Rec</th>
          <th>CV Macro-F1</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

// AI Chat
function updateActiveSessionBadge() {
  document.getElementById("activeSessionBadge").textContent = `Session: ${currentSessionId}`;
}

async function loadChatView() {
  updateActiveSessionBadge();
  await Promise.all([loadMiniSessions(), loadSessionMessages(currentSessionId)]);
}

async function loadMiniSessions() {
  const container = document.getElementById("chatSessionList");
  try {
    const sessions = await apiFetch("/history");
    if (!sessions.length) {
      container.innerHTML = '<p class="muted-text">No saved sessions yet.</p>';
      return;
    }

    container.innerHTML = sessions
      .map(
        (s) => `
        <button class="session-mini-item ${s.session_id === currentSessionId ? "active" : ""}" data-sid="${escapeHtml(s.session_id)}">
          <div style="font-size:0.8rem; font-weight:600;">${escapeHtml(s.session_id)}</div>
          <div class="muted-text" style="font-size:0.75rem; margin-top:2px;">
            ${escapeHtml(s.last_message_preview || "Empty session")} (${s.message_count} msgs)
          </div>
        </button>
      `
      )
      .join("");

    container.querySelectorAll(".session-mini-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        currentSessionId = btn.dataset.sid;
        localStorage.setItem("ai_assistant_session_id", currentSessionId);
        loadChatView();
      });
    });
  } catch (err) {
    container.innerHTML = `<p class="muted-text">${escapeHtml(err.message)}</p>`;
  }
}

async function loadSessionMessages(sessionId) {
  const box = document.getElementById("chatMessages");
  try {
    const data = await apiFetch(`/history/${encodeURIComponent(sessionId)}`);
    if (!data.messages.length) {
      renderChatEmptyState();
      return;
    }
    box.innerHTML = "";
    data.messages.forEach((msg) => appendChatBubble(msg.role, msg.content, msg.sources || []));
    box.scrollTop = box.scrollHeight;
  } catch {
    // New session not yet saved in DB
    renderChatEmptyState();
  }
}

function renderChatEmptyState() {
  document.getElementById("chatMessages").innerHTML = `
    <div class="empty-state">
      <div class="empty-icon">💡</div>
      <h3>Start a new grounded conversation</h3>
      <p>
        Ask a question about your uploaded PDF or TXT documents. Answers include
        verifiable document and page citations.
      </p>
    </div>
  `;
}

function appendChatBubble(role, content, sources = []) {
  const box = document.getElementById("chatMessages");
  const empty = box.querySelector(".empty-state");
  if (empty) empty.remove();

  const bubble = document.createElement("div");
  bubble.className = `message-bubble ${role === "user" ? "message-user" : "message-assistant"}`;

  const textNode = document.createElement("div");
  textNode.textContent = content;
  bubble.appendChild(textNode);

  if (role === "assistant" && Array.isArray(sources) && sources.length > 0) {
    const sourcesBox = document.createElement("div");
    sourcesBox.className = "sources-box";
    sources.forEach((src) => {
      const chip = document.createElement("span");
      chip.className = "source-chip";
      const pagePart = src.page ? ` · p.${src.page}` : "";
      const scorePart = typeof src.score === "number" ? ` (${(src.score * 100).toFixed(0)}%)` : "";
      chip.textContent = `📄 ${src.document}${pagePart}${scorePart}`;
      sourcesBox.appendChild(chip);
    });
    bubble.appendChild(sourcesBox);
  }

  box.appendChild(bubble);
  box.scrollTop = box.scrollHeight;
}

async function handleChatSubmit(event) {
  event.preventDefault();
  const input = document.getElementById("chatInput");
  const sendBtn = document.getElementById("sendChatBtn");
  const loading = document.getElementById("chatLoading");

  const message = input.value.trim();
  if (!message) return;

  appendChatBubble("user", message);
  input.value = "";
  sendBtn.disabled = true;
  loading.classList.remove("hidden");

  try {
    const res = await apiFetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: currentSessionId, message }),
    });
    appendChatBubble("assistant", res.answer, res.sources || []);
    await loadMiniSessions();
  } catch (err) {
    appendChatBubble("assistant", `Error: ${err.message}`, []);
    showToast(err.message);
  } finally {
    sendBtn.disabled = false;
    loading.classList.add("hidden");
  }
}

// Text Classifier
async function handlePredictSubmit(event) {
  event.preventDefault();
  const input = document.getElementById("predictInput");
  const btn = document.getElementById("predictBtn");
  const text = input.value.trim();
  if (!text) {
    showToast("Please enter text to classify.");
    return;
  }

  btn.disabled = true;
  btn.textContent = "Analyzing...";
  try {
    const result = await apiFetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    renderPredictionResult(result);
    await loadPredictionsHistory();
  } catch (err) {
    showToast(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Analyze Text";
  }
}

function renderPredictionResult(result) {
  const card = document.getElementById("predictionResultCard");
  const badge = document.getElementById("predictionLabelBadge");
  const confRow = document.getElementById("confidenceRow");
  const confText = document.getElementById("predictionConfidenceText");
  const confBar = document.getElementById("predictionConfidenceBar");

  card.classList.remove("hidden");
  badge.textContent = result.prediction;
  badge.className =
    result.prediction === "Normal" ? "badge badge-success" : "badge badge-danger";

  if (typeof result.confidence === "number") {
    confRow.classList.remove("hidden");
    const pct = (result.confidence * 100).toFixed(2);
    confText.textContent = `${pct}%`;
    confBar.style.width = `${pct}%`;
  } else {
    confRow.classList.remove("hidden");
    confText.textContent = "N/A (model does not expose calibrated probabilities)";
    confBar.style.width = "0%";
  }
}

async function loadPredictionsHistory() {
  const container = document.getElementById("predictionsHistoryList");
  try {
    const items = await apiFetch("/predictions");
    if (!items.length) {
      container.innerHTML = '<p class="muted-text">No predictions recorded yet.</p>';
      return;
    }

    container.innerHTML = `
      <div class="item-list">
        ${items
          .map((item) => {
            const badgeClass =
              item.predicted_label === "Normal" ? "badge-success" : "badge-danger";
            const conf =
              typeof item.confidence === "number"
                ? `${(item.confidence * 100).toFixed(1)}%`
                : "N/A";
            return `
              <div class="list-card">
                <div style="flex: 1; min-width: 0;">
                  <div style="font-size:0.88rem; word-break: break-word;">${escapeHtml(item.input_text)}</div>
                  <div class="muted-text" style="font-size:0.75rem; margin-top:4px;">
                    ${formatDate(item.created_at)} &middot; Confidence: ${conf}
                  </div>
                </div>
                <span class="badge ${badgeClass}">${escapeHtml(item.predicted_label)}</span>
              </div>
            `;
          })
          .join("")}
      </div>
    `;
  } catch (err) {
    container.innerHTML = `<p class="muted-text">${escapeHtml(err.message)}</p>`;
  }
}

// Document Management
async function handleUploadSubmit(event) {
  event.preventDefault();
  const fileInput = document.getElementById("fileInput");
  const uploadBtn = document.getElementById("uploadBtn");
  const feedback = document.getElementById("uploadStatusMsg");

  if (!fileInput.files.length) return;

  const formData = new FormData();
  formData.append("file", fileInput.files[0]);

  uploadBtn.disabled = true;
  uploadBtn.textContent = "Indexing...";
  feedback.classList.add("hidden");

  try {
    const res = await apiFetch("/documents/upload", {
      method: "POST",
      body: formData,
    });
    feedback.textContent = res.message;
    feedback.classList.remove("hidden");
    fileInput.value = "";
    await loadDocuments();
    await loadHealth();
  } catch (err) {
    showToast(err.message);
  } finally {
    uploadBtn.disabled = false;
    uploadBtn.textContent = "Upload & Index";
  }
}

async function loadDocuments() {
  const container = document.getElementById("documentsListContainer");
  try {
    const docs = await apiFetch("/documents");
    if (!docs.length) {
      container.innerHTML = '<p class="muted-text">No documents uploaded yet.</p>';
      return;
    }

    container.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>Filename</th>
            <th>Chunks</th>
            <th>Status</th>
            <th>Uploaded</th>
          </tr>
        </thead>
        <tbody>
          ${docs
            .map(
              (doc) => `
            <tr>
              <td><strong>${escapeHtml(doc.filename)}</strong></td>
              <td>${doc.chunk_count ?? 0}</td>
              <td><span class="badge badge-success">${escapeHtml(doc.status)}</span></td>
              <td class="muted-text">${formatDate(doc.upload_date)}</td>
            </tr>
          `
            )
            .join("")}
        </tbody>
      </table>
    `;
  } catch (err) {
    container.innerHTML = `<p class="muted-text">${escapeHtml(err.message)}</p>`;
  }
}

async function handleReindex() {
  const btn = document.getElementById("reindexBtn");
  btn.disabled = true;
  btn.textContent = "Re-indexing...";
  try {
    const res = await apiFetch("/documents/reindex", { method: "POST" });
    showToast(`Re-indexed ${res.documents_indexed} document(s), ${res.total_chunks} chunks.`);
    await loadDocuments();
    await loadHealth();
  } catch (err) {
    showToast(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "🔄 Re-index All";
  }
}

// History Page
async function loadHistoryPage() {
  const container = document.getElementById("historyTableContainer");
  try {
    const sessions = await apiFetch("/history");
    if (!sessions.length) {
      container.innerHTML = '<p class="muted-text">No conversation history saved yet.</p>';
      return;
    }

    container.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>Session ID</th>
            <th>Preview</th>
            <th>Messages</th>
            <th>Created</th>
            <th>Actions</th>
          </tr>
        </thead>
        <tbody>
          ${sessions
            .map(
              (s) => `
            <tr>
              <td><code>${escapeHtml(s.session_id)}</code></td>
              <td>${escapeHtml(s.last_message_preview || "No messages")}</td>
              <td>${s.message_count}</td>
              <td class="muted-text">${formatDate(s.created_at)}</td>
              <td style="display:flex; gap:8px;">
                <button class="btn btn-secondary btn-sm open-session-btn" data-sid="${escapeHtml(s.session_id)}">
                  Reopen
                </button>
                <button class="btn btn-danger btn-sm delete-session-btn" data-sid="${escapeHtml(s.session_id)}">
                  Delete
                </button>
              </td>
            </tr>
          `
            )
            .join("")}
        </tbody>
      </table>
    `;

    container.querySelectorAll(".open-session-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        currentSessionId = btn.dataset.sid;
        localStorage.setItem("ai_assistant_session_id", currentSessionId);
        switchSection("chat");
      });
    });

    container.querySelectorAll(".delete-session-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const sid = btn.dataset.sid;
        try {
          await apiFetch(`/history/${encodeURIComponent(sid)}`, { method: "DELETE" });
          if (currentSessionId === sid) {
            currentSessionId = createSessionId();
            localStorage.setItem("ai_assistant_session_id", currentSessionId);
          }
          showToast(`Deleted session ${sid}`);
          await loadHistoryPage();
        } catch (err) {
          showToast(err.message);
        }
      });
    });
  } catch (err) {
    container.innerHTML = `<p class="muted-text">${escapeHtml(err.message)}</p>`;
  }
}

// Event Listeners
document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchSection(btn.dataset.section));
  });

  document.getElementById("menuToggleBtn").addEventListener("click", () => {
    document.getElementById("sidebar").classList.toggle("open");
  });

  document.getElementById("refreshDashboardBtn").addEventListener("click", loadDashboard);

  document.getElementById("newChatBtn").addEventListener("click", () => {
    currentSessionId = createSessionId();
    localStorage.setItem("ai_assistant_session_id", currentSessionId);
    loadChatView();
  });

  document.getElementById("chatForm").addEventListener("submit", handleChatSubmit);
  document.getElementById("chatInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      document.getElementById("chatForm").requestSubmit();
    }
  });

  document.getElementById("predictForm").addEventListener("submit", handlePredictSubmit);
  document.querySelectorAll(".btn-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      document.getElementById("predictInput").value = chip.dataset.sample;
    });
  });
  document.getElementById("refreshPredictionsBtn").addEventListener("click", loadPredictionsHistory);

  document.getElementById("uploadForm").addEventListener("submit", handleUploadSubmit);
  document.getElementById("refreshDocsBtn").addEventListener("click", loadDocuments);
  document.getElementById("reindexBtn").addEventListener("click", handleReindex);

  document.getElementById("refreshHistoryBtn").addEventListener("click", loadHistoryPage);

  loadDashboard();
});
