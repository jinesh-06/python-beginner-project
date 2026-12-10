(() => {
  const SESSION_STORAGE_KEY = "student_chat_session_id";
  const MODE_STORAGE_KEY = "student_chat_mode";

  const chatMessages = document.getElementById("chat-messages");
  const emptyState = document.getElementById("empty-state");
  const emptyStateDesc = document.getElementById("empty-state-desc");
  const chatForm = document.getElementById("chat-form");
  const messageInput = document.getElementById("message-input");
  const sendButton = document.getElementById("send-button");
  const loadingIndicator = document.getElementById("loading-indicator");
  const errorBanner = document.getElementById("error-banner");
  const sessionBadge = document.getElementById("session-badge");
  const newSessionBtn = document.getElementById("new-session-btn");
  const starterButtons = document.querySelectorAll(".starter-btn");

  const modeRagBtn = document.getElementById("mode-rag-btn");
  const modeGeneralBtn = document.getElementById("mode-general-btn");
  const modeSubtitle = document.getElementById("mode-subtitle");

  const uploadForm = document.getElementById("upload-form");
  const docFileInput = document.getElementById("doc-file-input");
  const selectedFilesLabel = document.getElementById("selected-files-label");
  const uploadBtn = document.getElementById("upload-btn");
  const uploadStatus = document.getElementById("upload-status");
  const documentsList = document.getElementById("documents-list");
  const docCountBadge = document.getElementById("doc-count-badge");
  const refreshDocsBtn = document.getElementById("refresh-docs-btn");

  let isSubmitting = false;
  let isUploading = false;
  let historyLoaded = false;
  let sessionId = getOrCreateSessionId();
  let chatMode = getStoredMode();

  function createSessionId() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return `session_${window.crypto.randomUUID().slice(0, 8)}`;
    }
    return `session_${Date.now().toString(36)}`;
  }

  function getOrCreateSessionId() {
    const existing = window.localStorage.getItem(SESSION_STORAGE_KEY);
    if (existing && existing.trim()) {
      return existing.trim();
    }
    const created = createSessionId();
    window.localStorage.setItem(SESSION_STORAGE_KEY, created);
    return created;
  }

  function getStoredMode() {
    const saved = window.localStorage.getItem(MODE_STORAGE_KEY);
    return saved === "general" ? "general" : "rag";
  }

  function updateSessionBadge() {
    sessionBadge.textContent = `Session: ${sessionId}`;
  }

  function setMode(mode) {
    chatMode = mode === "general" ? "general" : "rag";
    window.localStorage.setItem(MODE_STORAGE_KEY, chatMode);

    const isRag = chatMode === "rag";
    modeRagBtn.classList.toggle("active", isRag);
    modeGeneralBtn.classList.toggle("active", !isRag);

    sessionBadge.hidden = isRag;
    newSessionBtn.hidden = isRag;

    if (isRag) {
      modeSubtitle.textContent =
        "Document Q&A mode: answers grounded strictly in uploaded files";
      messageInput.placeholder = "Ask a question about your uploaded documents...";
      sendButton.textContent = "Ask";
      if (emptyStateDesc) {
        emptyStateDesc.textContent =
          "Upload PDF or TXT documents in the Knowledge Base panel, then ask questions here. Answers cite source filenames and page numbers when available.";
      }
    } else {
      modeSubtitle.textContent =
        "General Chat mode: Ask about Python, FastAPI, SQLite, or the Student Management API";
      messageInput.placeholder =
        "Ask a question about Python, FastAPI, or students...";
      sendButton.textContent = "Send";
      if (emptyStateDesc) {
        emptyStateDesc.textContent =
          "Start a conversation below. The assistant keeps the latest 10 messages of this session in SQLite memory and streams responses live.";
      }
      if (!historyLoaded) {
        historyLoaded = true;
        loadExistingSessionMessages();
      }
    }
  }

  function showError(message) {
    errorBanner.textContent = message;
    errorBanner.hidden = false;
  }

  function clearError() {
    errorBanner.textContent = "";
    errorBanner.hidden = true;
  }

  function showUploadStatus(message, isError = false) {
    uploadStatus.textContent = message;
    uploadStatus.className = `upload-status ${isError ? "error" : "success"}`;
    uploadStatus.hidden = false;
  }

  function clearUploadStatus() {
    uploadStatus.textContent = "";
    uploadStatus.hidden = true;
  }

  function setLoading(loading, label = "Waiting for response...") {
    isSubmitting = loading;
    sendButton.disabled = loading;
    loadingIndicator.hidden = !loading;
    const textNode = loadingIndicator.querySelector(".loading-text");
    if (textNode) {
      textNode.textContent = label;
    }
  }

  function scrollToBottom() {
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  function hideEmptyState() {
    if (emptyState) {
      emptyState.hidden = true;
    }
  }

  function formatFallbackReason(reason) {
    const labels = {
      missing_api_key: "Fallback (no API key)",
      rate_limit: "Fallback (quota limit)",
      network_error: "Fallback (network error)",
      provider_error: "Fallback (provider error)",
    };
    return labels[reason] || "Fallback";
  }

  function renderSources(row, sources, found) {
    if (!found) {
      const hint = document.createElement("div");
      hint.className = "not-found-hint";
      hint.textContent =
        "No relevant match found above the similarity threshold in the uploaded documents.";
      row.appendChild(hint);
      return;
    }

    if (!Array.isArray(sources) || sources.length === 0) {
      return;
    }

    const sourcesBox = document.createElement("div");
    sourcesBox.className = "sources-box";

    const label = document.createElement("span");
    label.className = "sources-label";
    label.textContent = sources.length > 1 ? "Sources:" : "Source:";
    sourcesBox.appendChild(label);

    sources.forEach((source) => {
      const chip = document.createElement("span");
      chip.className = "source-chip";
      const pagePart =
        source.page !== null && source.page !== undefined
          ? ` (Page ${source.page})`
          : "";
      const similarityPct =
        typeof source.similarity === "number"
          ? ` · ${Math.round(source.similarity * 100)}%`
          : "";
      chip.textContent = `${source.filename}${pagePart}${similarityPct}`;
      sourcesBox.appendChild(chip);
    });

    row.appendChild(sourcesBox);
  }

  function appendMessage(role, text, providerInfo = null, ragInfo = null) {
    hideEmptyState();

    const row = document.createElement("div");
    row.className = `message-row ${role}`;

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    if (ragInfo && ragInfo.found === false) {
      bubble.classList.add("not-found");
    }
    bubble.textContent = text;
    row.appendChild(bubble);

    if (role === "assistant" && ragInfo) {
      renderSources(row, ragInfo.sources, ragInfo.found);
    }

    const meta = document.createElement("div");
    meta.className = "message-meta";

    const label = document.createElement("span");
    label.textContent = role === "user" ? "You" : "Assistant";
    meta.appendChild(label);

    if (role === "assistant" && providerInfo && providerInfo.provider) {
      const badge = document.createElement("span");
      const provider = providerInfo.provider;
      if (provider === "rag") {
        badge.className = "provider-badge rag";
        badge.textContent = "Document RAG";
      } else {
        const isGemini = provider === "gemini";
        badge.className = `provider-badge ${isGemini ? "gemini" : "fallback"}`;
        badge.textContent = isGemini
          ? "Gemini"
          : formatFallbackReason(providerInfo.reason);
      }
      meta.appendChild(badge);
    }

    row.appendChild(meta);
    chatMessages.appendChild(row);
    scrollToBottom();

    return { row, bubble, meta };
  }

  function setAssistantProviderBadge(metaElement, provider, reason) {
    const existingBadge = metaElement.querySelector(".provider-badge");
    if (existingBadge) {
      existingBadge.remove();
    }

    const badge = document.createElement("span");
    const isGemini = provider === "gemini";
    badge.className = `provider-badge ${isGemini ? "gemini" : "fallback"}`;
    badge.textContent = isGemini ? "Gemini" : formatFallbackReason(reason);
    metaElement.appendChild(badge);
  }

  function autoResizeInput() {
    messageInput.style.height = "auto";
    messageInput.style.height = `${Math.min(messageInput.scrollHeight, 150)}px`;
  }

  async function extractErrorDetail(response, fallbackMsg) {
    try {
      const payload = await response.json();
      if (payload && payload.detail) {
        return typeof payload.detail === "string"
          ? payload.detail
          : fallbackMsg;
      }
    } catch {
      // Ignore non-JSON error bodies.
    }
    return fallbackMsg;
  }

  async function loadDocuments() {
    try {
      const response = await fetch("/documents");
      if (!response.ok) {
        return;
      }
      const docs = await response.json();
      renderDocumentsList(docs);
    } catch {
      // Keep UI usable even if initial fetch fails.
    }
  }

  function renderDocumentsList(docs) {
    documentsList.innerHTML = "";
    const count = Array.isArray(docs) ? docs.length : 0;
    docCountBadge.textContent = `${count} ${count === 1 ? "doc" : "docs"}`;

    if (count === 0) {
      const empty = document.createElement("li");
      empty.className = "doc-empty";
      empty.textContent = "No documents uploaded yet.";
      documentsList.appendChild(empty);
      return;
    }

    docs.forEach((doc) => {
      const item = document.createElement("li");
      item.className = "doc-item";

      const info = document.createElement("div");
      info.className = "doc-info";

      const name = document.createElement("div");
      name.className = "doc-name";
      name.textContent = doc.filename;

      const meta = document.createElement("div");
      meta.className = "doc-meta";
      const pageLabel =
        doc.page_count !== null && doc.page_count !== undefined
          ? `${doc.page_count} ${doc.page_count === 1 ? "page" : "pages"} · `
          : "";
      meta.textContent = `${String(doc.file_type).toUpperCase()} · ${pageLabel}${doc.chunk_count} chunks`;

      info.appendChild(name);
      info.appendChild(meta);

      const deleteBtn = document.createElement("button");
      deleteBtn.type = "button";
      deleteBtn.className = "doc-delete-btn";
      deleteBtn.textContent = "Delete";
      deleteBtn.addEventListener("click", () => deleteDocument(doc.id, doc.filename, deleteBtn));

      item.appendChild(info);
      item.appendChild(deleteBtn);
      documentsList.appendChild(item);
    });
  }

  async function deleteDocument(docId, filename, button) {
    clearUploadStatus();
    button.disabled = true;
    button.textContent = "...";
    try {
      const response = await fetch(`/documents/${docId}`, {
        method: "DELETE",
      });
      if (!response.ok) {
        const msg = await extractErrorDetail(
          response,
          `Failed to delete '${filename}'.`
        );
        throw new Error(msg);
      }
      showUploadStatus(`Deleted '${filename}'.`);
      await loadDocuments();
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "Failed to delete document.";
      showUploadStatus(message, true);
      button.disabled = false;
      button.textContent = "Delete";
    }
  }

  async function handleDocumentUpload(event) {
    event.preventDefault();
    if (isUploading) {
      return;
    }

    const files = docFileInput.files;
    if (!files || files.length === 0) {
      showUploadStatus("Please select one or more PDF or TXT files.", true);
      return;
    }

    clearUploadStatus();
    isUploading = true;
    uploadBtn.disabled = true;
    uploadBtn.textContent = "Indexing...";

    try {
      const formData = new FormData();
      Array.from(files).forEach((file) => {
        formData.append("files", file);
      });

      const response = await fetch("/documents/upload", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const detail = await extractErrorDetail(
          response,
          `Upload failed with status ${response.status}.`
        );
        throw new Error(detail);
      }

      const payload = await response.json();
      const parts = [];
      if (payload.uploaded_count > 0) {
        parts.push(`Indexed ${payload.uploaded_count} document(s)`);
      }
      if (payload.skipped_duplicates > 0) {
        parts.push(`Skipped ${payload.skipped_duplicates} duplicate(s)`);
      }
      showUploadStatus(parts.join(" · ") || "Upload complete.");

      docFileInput.value = "";
      selectedFilesLabel.textContent = "Up to 10 documents per upload";
      uploadBtn.disabled = true;
      await loadDocuments();
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "Failed to upload documents.";
      showUploadStatus(message, true);
      uploadBtn.disabled = !docFileInput.files || docFileInput.files.length === 0;
    } finally {
      isUploading = false;
      uploadBtn.textContent = "Upload & Index";
    }
  }

  async function loadExistingSessionMessages() {
    try {
      const response = await fetch("/messages");
      if (!response.ok) {
        return;
      }
      const messages = await response.json();
      const sessionMessages = messages.filter(
        (item) => item.session_id === sessionId
      );
      if (sessionMessages.length === 0) {
        return;
      }

      sessionMessages.forEach((item) => {
        const role =
          item.role === "assistant" || item.sender === "assistant"
            ? "assistant"
            : "user";
        appendMessage(role, item.message);
      });
    } catch {
      // Do not block chat if loading previous messages fails.
    }
  }

  async function sendRagQuestion(question) {
    if (isSubmitting) {
      return;
    }

    const trimmed = question.trim();
    if (!trimmed) {
      showError("Please enter a question before sending.");
      return;
    }

    clearError();
    appendMessage("user", trimmed);
    messageInput.value = "";
    autoResizeInput();
    setLoading(true, "Searching documents and generating answer...");

    try {
      const response = await fetch("/documents/chat", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ question: trimmed }),
      });

      if (!response.ok) {
        const msg = await extractErrorDetail(
          response,
          `Request failed with status ${response.status}.`
        );
        throw new Error(msg);
      }

      const payload = await response.json();
      const providerHeader = response.headers.get("X-Chat-Provider");
      const fallbackReason = response.headers.get("X-Fallback-Reason");
      const providerInfo =
        providerHeader === "fallback"
          ? { provider: "fallback", reason: fallbackReason }
          : { provider: "rag", reason: null };

      appendMessage("assistant", payload.answer, providerInfo, {
        sources: payload.sources || [],
        found: Boolean(payload.found),
      });
    } catch (error) {
      const message =
        error instanceof Error
          ? error.message
          : "Unable to answer your document question right now.";
      showError(message);
    } finally {
      setLoading(false);
      messageInput.focus();
    }
  }

  async function sendStreamingMessage(text) {
    if (isSubmitting) {
      return;
    }

    const trimmed = text.trim();
    if (!trimmed) {
      showError("Please enter a message before sending.");
      return;
    }

    clearError();
    appendMessage("user", trimmed);
    messageInput.value = "";
    autoResizeInput();

    setLoading(true, "Connecting...");

    let assistantEntry = null;

    try {
      const response = await fetch("/chat/stream", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          session_id: sessionId,
          message: trimmed,
        }),
      });

      if (!response.ok) {
        const errorMessage = await extractErrorDetail(
          response,
          `Request failed with status ${response.status}.`
        );
        throw new Error(errorMessage);
      }

      if (!response.body) {
        throw new Error("Streaming is not supported by this browser.");
      }

      const provider = response.headers.get("X-Chat-Provider") || "gemini";
      const fallbackReason = response.headers.get("X-Fallback-Reason");

      assistantEntry = appendMessage("assistant", "");
      setAssistantProviderBadge(assistantEntry.meta, provider, fallbackReason);
      setLoading(true, "Streaming response...");

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");

      while (true) {
        const { value, done } = await reader.read();
        if (done) {
          const remaining = decoder.decode();
          if (remaining) {
            assistantEntry.bubble.textContent += remaining;
            scrollToBottom();
          }
          break;
        }

        const chunkText = decoder.decode(value, { stream: true });
        if (chunkText) {
          assistantEntry.bubble.textContent += chunkText;
          scrollToBottom();
        }
      }

      if (!assistantEntry.bubble.textContent.trim()) {
        assistantEntry.bubble.textContent = "No response was received.";
      }
    } catch (error) {
      const message =
        error instanceof Error
          ? error.message
          : "Unable to send your message right now.";
      showError(message);
      if (assistantEntry && !assistantEntry.bubble.textContent.trim()) {
        assistantEntry.row.remove();
      }
    } finally {
      setLoading(false);
      messageInput.focus();
    }
  }

  function handleSubmitMessage(text) {
    if (chatMode === "rag") {
      sendRagQuestion(text);
    } else {
      sendStreamingMessage(text);
    }
  }

  chatForm.addEventListener("submit", (event) => {
    event.preventDefault();
    handleSubmitMessage(messageInput.value);
  });

  messageInput.addEventListener("input", autoResizeInput);

  messageInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      handleSubmitMessage(messageInput.value);
    }
  });

  starterButtons.forEach((button) => {
    button.addEventListener("click", () => {
      const prompt = button.getAttribute("data-prompt") || "";
      if (prompt) {
        handleSubmitMessage(prompt);
      }
    });
  });

  newSessionBtn.addEventListener("click", () => {
    if (isSubmitting) {
      return;
    }
    sessionId = createSessionId();
    window.localStorage.setItem(SESSION_STORAGE_KEY, sessionId);
    updateSessionBadge();
    clearError();

    chatMessages.querySelectorAll(".message-row").forEach((row) => row.remove());
    if (emptyState) {
      emptyState.hidden = false;
    }
    messageInput.focus();
  });

  modeRagBtn.addEventListener("click", () => setMode("rag"));
  modeGeneralBtn.addEventListener("click", () => setMode("general"));

  docFileInput.addEventListener("change", () => {
    const files = docFileInput.files;
    if (!files || files.length === 0) {
      selectedFilesLabel.textContent = "Up to 10 documents per upload";
      uploadBtn.disabled = true;
      return;
    }
    selectedFilesLabel.textContent =
      files.length === 1
        ? files[0].name
        : `${files.length} files selected`;
    uploadBtn.disabled = false;
  });

  uploadForm.addEventListener("submit", handleDocumentUpload);
  refreshDocsBtn.addEventListener("click", loadDocuments);

  updateSessionBadge();
  setMode(chatMode);
  loadDocuments();
})();
