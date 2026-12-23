const chatBox = document.getElementById("chatBox");
const userInput = document.getElementById("userInput");
const sendBtn = document.getElementById("sendBtn");
const sidebar = document.getElementById("sidebar");
const roleSelect = document.getElementById("roleSelect");
const adminRoleOption = document.getElementById("adminRoleOption");
const customerIdInput = document.getElementById("customerIdInput");
const ownerIdInput = document.getElementById("ownerIdInput");
const adminLoginModal = document.getElementById("adminLoginModal");
const adminUsernameInput = document.getElementById("adminUsername");
const adminPasswordInput = document.getElementById("adminPassword");
const adminLoginError = document.getElementById("adminLoginError");
const adminLoginSubmit = document.getElementById("adminLoginSubmit");
const initTimeEl = document.getElementById("initTime");
const welcomeBanner = document.getElementById("welcomeBanner");
const initialGreeting = document.getElementById("initialGreeting");

const SOURCES_MARKER = "\n\nNguồn:\n";
const CUSTOMER_ID_PATTERN = /^[A-Za-z0-9_-]{1,32}$/;
const NUMERIC_CELL_RE = /^-?[\d.,]+(?:\s*(?:đ|vnđ|%|buổi))?$/i;
const MAX_HISTORY_MESSAGES = 12;
const MAX_HISTORY_ITEM_CHARS = 1500;

let history = [];
let lastCommittedCustomerId = customerIdInput.value.trim().toUpperCase() || "KH001";
let lastCommittedOwnerId = ownerIdInput.value.trim().toUpperCase() || "MCS01";
let previousRole = roleSelect.value;
let adminSession = null; // { ma_admin, quyen, role } | null

if (typeof window.marked !== "undefined" && typeof window.marked.setOptions === "function") {
  window.marked.setOptions({ gfm: true, breaks: true });
}

function getCurrentTime() {
  const now = new Date();
  return now.toLocaleTimeString("vi-VN", { hour: "2-digit", minute: "2-digit" });
}

initTimeEl.textContent = getCurrentTime();

function toggleSidebar() {
  sidebar.classList.toggle("collapsed");
}

function escapeHtml(text) {
  return String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function renderInlineMarkdownFallback(escapedLine) {
  return escapedLine
    .replace(/`([^`\n]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\*([^*\n]+)\*/g, "<em>$1</em>");
}

function renderMarkdownTableFallback(tableLines) {
  if (tableLines.length < 2) return "";
  const parseRow = (line) =>
    line
      .trim()
      .replace(/^\|/, "")
      .replace(/\|$/, "")
      .split(/(?<!\\)\|/)
      .map((cell) => cell.replace(/\\\|/g, "|").trim());

  const headers = parseRow(tableLines[0]);
  const bodyRows = tableLines.slice(2).map(parseRow);
  const thead = `<thead><tr>${headers.map((h) => `<th>${renderInlineMarkdownFallback(h)}</th>`).join("")}</tr></thead>`;
  const tbody = `<tbody>${bodyRows
    .map(
      (row) =>
        `<tr>${headers
          .map((_, idx) => `<td>${renderInlineMarkdownFallback(row[idx] ?? "")}</td>`)
          .join("")}</tr>`
    )
    .join("")}</tbody>`;
  return `<table>${thead}${tbody}</table>`;
}

function renderSafeMarkdownFallback(rawText) {
  const lines = escapeHtml(rawText).split(/\r?\n/);
  const blocks = [];
  let inUl = false;
  let inOl = false;

  function closeLists() {
    if (inUl) {
      blocks.push("</ul>");
      inUl = false;
    }
    if (inOl) {
      blocks.push("</ol>");
      inOl = false;
    }
  }

  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    const trimmed = line.trim();

    if (
      trimmed.startsWith("|") &&
      i + 1 < lines.length &&
      /^\|[\s:|-]+\|$/.test(lines[i + 1].trim())
    ) {
      closeLists();
      const tblLines = [line, lines[i + 1]];
      i += 2;
      while (i < lines.length && lines[i].trim().startsWith("|")) {
        tblLines.push(lines[i]);
        i += 1;
      }
      i -= 1;
      blocks.push(renderMarkdownTableFallback(tblLines));
      continue;
    }

    const ulMatch = line.match(/^\s*[-*•]\s+(.+)$/);
    const olMatch = line.match(/^\s*\d+[.)]\s+(.+)$/);

    if (ulMatch) {
      if (inOl) {
        blocks.push("</ol>");
        inOl = false;
      }
      if (!inUl) {
        blocks.push("<ul>");
        inUl = true;
      }
      blocks.push(`<li>${renderInlineMarkdownFallback(ulMatch[1])}</li>`);
      continue;
    }

    if (olMatch) {
      if (inUl) {
        blocks.push("</ul>");
        inUl = false;
      }
      if (!inOl) {
        blocks.push("<ol>");
        inOl = true;
      }
      blocks.push(`<li>${renderInlineMarkdownFallback(olMatch[1])}</li>`);
      continue;
    }

    closeLists();

    if (!trimmed) {
      blocks.push('<div class="md-spacer"></div>');
      continue;
    }

    const headingMatch = trimmed.match(/^#{1,3}\s+(.+)$/);
    const quoteMatch = trimmed.match(/^&gt;\s+(.+)$/);
    if (headingMatch) {
      blocks.push(`<p class="md-heading">${renderInlineMarkdownFallback(headingMatch[1])}</p>`);
    } else if (quoteMatch) {
      blocks.push(`<blockquote>${renderInlineMarkdownFallback(quoteMatch[1])}</blockquote>`);
    } else {
      blocks.push(`<p>${renderInlineMarkdownFallback(line)}</p>`);
    }
  }

  closeLists();
  return blocks.join("");
}

function renderMarkdownToHtml(rawText) {
  if (typeof window.marked !== "undefined" && typeof window.marked.parse === "function") {
    const rawHtml = window.marked.parse(String(rawText || ""));
    if (typeof window.DOMPurify !== "undefined" && typeof window.DOMPurify.sanitize === "function") {
      return window.DOMPurify.sanitize(rawHtml, {
        USE_PROFILES: { html: true },
      });
    }
    // If DOMPurify CDN failed to load, use escaped fallback to stay strictly XSS-safe
    return renderSafeMarkdownFallback(rawText);
  }
  return renderSafeMarkdownFallback(rawText);
}

function enhanceRenderedTables(containerEl) {
  const tables = containerEl.querySelectorAll("table");
  tables.forEach((table) => {
    table.classList.add("sql-table");
    const cells = table.querySelectorAll("tbody td");
    cells.forEach((td) => {
      const val = td.textContent.trim();
      if (val && val !== "—" && NUMERIC_CELL_RE.test(val)) {
        td.classList.add("num-cell");
      }
    });

    if (!table.parentElement || !table.parentElement.classList.contains("table-scroll")) {
      const wrapper = document.createElement("div");
      wrapper.className = "table-scroll";
      table.parentNode.insertBefore(wrapper, table);
      wrapper.appendChild(table);
    }
  });
}

function containsMarkdownTable(text) {
  return /\n?\|.+\|\s*\r?\n\|[\s:|-]+\|/.test(String(text || ""));
}

function splitReplyAndSources(text) {
  const raw = String(text || "");
  const idx = raw.indexOf(SOURCES_MARKER);
  if (idx === -1) {
    return { body: raw.trim(), sources: [] };
  }
  const body = raw.slice(0, idx).trim();
  const sources = raw
    .slice(idx + SOURCES_MARKER.length)
    .split(/\r?\n/)
    .map((line) => line.trim().replace(/^[-•*]\s*/, ""))
    .filter(Boolean);
  return { body, sources };
}

function buildAuthContext() {
  const role = roleSelect.value;
  if (role === "admin") {
    return { role: adminSession ? adminSession.role : "admin" };
  }
  if (role === "customer") {
    const cid = customerIdInput.value.trim().toUpperCase();
    return { role: "customer", customer_id: cid };
  }
  if (role === "chu_san") {
    const oid = ownerIdInput.value.trim().toUpperCase();
    return { role: "chu_san", ma_chu_san: oid };
  }
  return { role: "guest" };
}

function getRoleDescription() {
  const role = roleSelect.value;
  if (role === "admin") {
    return adminSession ? `${adminSession.quyen} (${adminSession.ma_admin})` : "Quản trị (Admin)";
  }
  if (role === "customer") {
    const cid = customerIdInput.value.trim().toUpperCase() || "KH001";
    return `Khách hàng (${cid})`;
  }
  if (role === "chu_san") {
    const oid = ownerIdInput.value.trim().toUpperCase() || "MCS01";
    return `Chủ sân (${oid})`;
  }
  return "Khách vãng lai";
}

function appendSystemNotice(text) {
  const notice = document.createElement("div");
  notice.className = "system-notice";
  notice.textContent = text;
  chatBox.appendChild(notice);
  chatBox.scrollTop = chatBox.scrollHeight;
}

function appendMessage(text, role, tables = []) {
  const row = document.createElement("div");
  row.className = `message-row ${role}`;

  if (role === "assistant") {
    const avatar = document.createElement("div");
    avatar.className = "avatar bot-avatar";
    avatar.textContent = "AI";
    row.appendChild(avatar);
  }

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  if (role === "assistant") {
    const { body, sources } = splitReplyAndSources(text);
    const bodyEl = document.createElement("div");
    bodyEl.className = "md-body";
    bodyEl.innerHTML = renderMarkdownToHtml(body);
    enhanceRenderedTables(bodyEl);
    bubble.appendChild(bodyEl);

    const hasInlineTable = containsMarkdownTable(body);
    if (!hasInlineTable && Array.isArray(tables) && tables.length > 0) {
      for (const tbl of tables) {
        if (!tbl || !tbl.markdown) continue;
        const card = document.createElement("div");
        card.className = "sql-table-card";

        if (tbl.title) {
          const titleEl = document.createElement("div");
          titleEl.className = "sql-table-title";
          titleEl.textContent = tbl.title;
          card.appendChild(titleEl);
        }

        const tableContent = document.createElement("div");
        tableContent.className = "sql-table-body";
        tableContent.innerHTML = renderMarkdownToHtml(tbl.markdown);
        enhanceRenderedTables(tableContent);
        card.appendChild(tableContent);
        bubble.appendChild(card);
      }
    }

    if (sources.length > 0) {
      const sourcesBox = document.createElement("div");
      sourcesBox.className = "sources-box";

      const title = document.createElement("div");
      title.className = "sources-title";
      title.textContent = "Nguồn tham khảo";
      sourcesBox.appendChild(title);

      const list = document.createElement("ul");
      list.className = "sources-list";
      for (const src of sources) {
        const li = document.createElement("li");
        li.textContent = src;
        list.appendChild(li);
      }
      sourcesBox.appendChild(list);
      bubble.appendChild(sourcesBox);
    }
  } else {
    bubble.textContent = text;
  }

  row.appendChild(bubble);

  if (role === "user") {
    const avatar = document.createElement("div");
    avatar.className = "avatar user-avatar";
    avatar.textContent = "Bạn";
    row.appendChild(avatar);
  }

  chatBox.appendChild(row);
  chatBox.scrollTop = chatBox.scrollHeight;
  return row;
}

function appendTypingIndicator() {
  const row = document.createElement("div");
  row.className = "message-row assistant";
  row.innerHTML = `
    <div class="avatar bot-avatar">AI</div>
    <div class="bubble">
      <div class="typing-dots"><span></span><span></span><span></span></div>
    </div>
  `;
  chatBox.appendChild(row);
  chatBox.scrollTop = chatBox.scrollHeight;
  return row;
}

function clearChat(noticeText = "") {
  history = [];
  const keepNodes = new Set([welcomeBanner, initTimeEl, initialGreeting]);
  Array.from(chatBox.children).forEach((child) => {
    if (!keepNodes.has(child)) {
      child.remove();
    }
  });
  initTimeEl.textContent = getCurrentTime();
  if (noticeText) {
    appendSystemNotice(noticeText);
  }
  chatBox.scrollTop = chatBox.scrollHeight;
}

function syncRoleUI() {
  const isCustomer = roleSelect.value === "customer";
  const isOwner = roleSelect.value === "chu_san";
  customerIdInput.classList.toggle("hidden", !isCustomer);
  ownerIdInput.classList.toggle("hidden", !isOwner);
  if (isCustomer && !customerIdInput.value.trim()) {
    customerIdInput.value = "KH001";
  }
  if (isOwner && !ownerIdInput.value.trim()) {
    ownerIdInput.value = "MCS01";
  }

  adminRoleOption.textContent = adminSession
    ? `${adminSession.quyen} (${adminSession.ma_admin})`
    : "Quản trị (Admin)";
}

function openAdminLoginModal() {
  adminLoginError.textContent = "";
  adminLoginError.classList.add("hidden");
  adminPasswordInput.value = "";
  adminLoginModal.classList.remove("hidden");
  setTimeout(() => adminUsernameInput.focus(), 30);
}

function closeAdminLoginModal() {
  adminLoginModal.classList.add("hidden");
  if (!adminSession && roleSelect.value === "admin") {
    roleSelect.value = previousRole === "admin" ? "guest" : previousRole;
    syncRoleUI();
  }
}

async function submitAdminLogin(e) {
  e.preventDefault();
  const maAdmin = adminUsernameInput.value.trim();
  const matKhau = adminPasswordInput.value;
  if (!maAdmin || !matKhau) return;

  adminLoginSubmit.disabled = true;
  adminLoginError.classList.add("hidden");

  try {
    const res = await fetch("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ma_admin: maAdmin, mat_khau: matKhau }),
    });
    const data = await res.json();
    if (!res.ok) {
      adminLoginError.textContent = data.detail || "Đăng nhập thất bại.";
      adminLoginError.classList.remove("hidden");
      return;
    }
    adminSession = {
      ma_admin: data.ma_admin,
      quyen: data.quyen,
      role: data.role,
    };
    localStorage.setItem(
      "sportai_current_user",
      JSON.stringify({
        fullname: data.ma_admin,
        role: "admin",
        ma_admin: data.ma_admin,
        quyen: data.quyen,
      })
    );
    roleSelect.value = "admin";
    previousRole = "admin";
    adminLoginModal.classList.add("hidden");
    adminPasswordInput.value = "";
    syncRoleUI();
    syncHeaderAuthState();
    clearChat(`Đã đăng nhập ${adminSession.quyen} (${adminSession.ma_admin}) — lịch sử hội thoại đã được làm mới.`);
  } catch (err) {
    adminLoginError.textContent = "Không kết nối được tới máy chủ xác thực.";
    adminLoginError.classList.remove("hidden");
  } finally {
    adminLoginSubmit.disabled = false;
  }
}

async function restoreAdminSession() {
  try {
    const res = await fetch("/api/auth/me");
    if (!res.ok) return;
    const data = await res.json();
    if (data.authenticated) {
      adminSession = {
        ma_admin: data.ma_admin,
        quyen: data.quyen,
        role: data.role,
      };
      roleSelect.value = "admin";
      previousRole = "admin";
      syncRoleUI();
    }
  } catch (err) {
    // Ignore when backend is unreachable on initial paint
  }
}

roleSelect.addEventListener("change", () => {
  if (roleSelect.value === "admin" && !adminSession) {
    openAdminLoginModal();
    return;
  }
  previousRole = roleSelect.value;
  syncRoleUI();
  if (roleSelect.value === "customer") {
    lastCommittedCustomerId = customerIdInput.value.trim().toUpperCase() || "KH001";
    customerIdInput.value = lastCommittedCustomerId;
  } else if (roleSelect.value === "chu_san") {
    lastCommittedOwnerId = ownerIdInput.value.trim().toUpperCase() || "MCS01";
    ownerIdInput.value = lastCommittedOwnerId;
  }
  clearChat(`Đã chuyển sang vai trò ${getRoleDescription()} — lịch sử hội thoại đã được làm mới.`);
});

customerIdInput.addEventListener("change", () => {
  const normalized = customerIdInput.value.trim().toUpperCase();
  customerIdInput.value = normalized;
  if (roleSelect.value === "customer" && normalized && normalized !== lastCommittedCustomerId) {
    lastCommittedCustomerId = normalized;
    clearChat(`Đã chuyển sang ${getRoleDescription()} — lịch sử hội thoại đã được làm mới.`);
  }
});

ownerIdInput.addEventListener("change", () => {
  const normalized = ownerIdInput.value.trim().toUpperCase();
  ownerIdInput.value = normalized;
  if (roleSelect.value === "chu_san" && normalized && normalized !== lastCommittedOwnerId) {
    lastCommittedOwnerId = normalized;
    clearChat(`Đã chuyển sang ${getRoleDescription()} — lịch sử hội thoại đã được làm mới.`);
  }
});

adminLoginModal.addEventListener("click", (e) => {
  if (e.target === adminLoginModal) {
    closeAdminLoginModal();
  }
});

document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  if (!adminLoginModal.classList.contains("hidden")) {
    closeAdminLoginModal();
  }
  const authScreenEl = document.getElementById("authScreen");
  if (authScreenEl && !authScreenEl.classList.contains("hidden")) {
    closeAuthScreen();
  }
});

function setBusyState(busy) {
  sendBtn.disabled = busy;
  roleSelect.disabled = busy;
  customerIdInput.disabled = busy;
  ownerIdInput.disabled = busy;
}

function sendQuickQuestion(question) {
  if (sendBtn.disabled) return;
  userInput.value = question;
  sendMessage(new Event("submit"));
}

async function sendMessage(e) {
  e.preventDefault();
  const text = userInput.value.trim();
  if (!text || sendBtn.disabled) return;

  if (roleSelect.value === "admin" && !adminSession) {
    openAdminLoginModal();
    return;
  }

  const authContext = buildAuthContext();
  if (authContext && authContext.role === "customer") {
    if (!CUSTOMER_ID_PATTERN.test(authContext.customer_id)) {
      appendMessage("Vui lòng nhập mã khách hàng hợp lệ (VD: KH001).", "error");
      customerIdInput.focus();
      return;
    }
    customerIdInput.value = authContext.customer_id;
    if (authContext.customer_id !== lastCommittedCustomerId) {
      lastCommittedCustomerId = authContext.customer_id;
      clearChat(`Đã chuyển sang ${getRoleDescription()} — lịch sử hội thoại đã được làm mới.`);
    }
  } else if (authContext && authContext.role === "chu_san") {
    if (!CUSTOMER_ID_PATTERN.test(authContext.ma_chu_san)) {
      appendMessage("Vui lòng nhập mã chủ sân hợp lệ (VD: MCS01).", "error");
      ownerIdInput.focus();
      return;
    }
    ownerIdInput.value = authContext.ma_chu_san;
    if (authContext.ma_chu_san !== lastCommittedOwnerId) {
      lastCommittedOwnerId = authContext.ma_chu_san;
      clearChat(`Đã chuyển sang ${getRoleDescription()} — lịch sử hội thoại đã được làm mới.`);
    }
  }

  appendMessage(text, "user");
  history.push({ role: "user", content: text.slice(0, 3800) });
  if (history.length > MAX_HISTORY_MESSAGES + 1) {
    history = history.slice(-(MAX_HISTORY_MESSAGES + 1));
  }
  userInput.value = "";
  setBusyState(true);

  const loadingRow = appendTypingIndicator();

  try {
    const res = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        messages: history.slice(-(MAX_HISTORY_MESSAGES + 1)),
        auth_context: authContext,
      }),
    });

    if (!res.ok) {
      let data = {};
      try {
        data = await res.json();
      } catch (_) {
        data = {};
      }
      loadingRow.remove();
      if (res.status === 401 && roleSelect.value === "admin") {
        adminSession = null;
        localStorage.removeItem("sportai_current_user");
        syncRoleUI();
        syncHeaderAuthState();
        openAuthScreen("login", "manager");
      }
      appendMessage(
        data.detail || `Đã xảy ra lỗi khi gọi AI (HTTP ${res.status}).`,
        "error"
      );
      history.pop();
    } else {
      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let liveRow = null;
      let liveBubble = null;
      let streamedText = "";
      let finalPayload = null;
      let streamError = null;

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() || "";

        for (const rawEv of events) {
          const line = rawEv.trim();
          if (!line.startsWith("data:")) continue;
          let evt = null;
          try {
            evt = JSON.parse(line.slice(5).trim());
          } catch (_) {
            continue;
          }
          if (evt.type === "token" && evt.content) {
            if (!liveRow) {
              loadingRow.remove();
              liveRow = document.createElement("div");
              liveRow.className = "message assistant";
              const avatar = document.createElement("div");
              avatar.className = "avatar";
              avatar.textContent = "AI";
              liveBubble = document.createElement("div");
              liveBubble.className = "bubble md-body";
              liveRow.append(avatar, liveBubble);
              chatBox.appendChild(liveRow);
            }
            streamedText += evt.content;
            liveBubble.textContent = streamedText;
            chatBox.scrollTop = chatBox.scrollHeight;
          } else if (evt.type === "done") {
            finalPayload = evt;
          } else if (evt.type === "error") {
            streamError = evt;
          }
        }
      }

      if (loadingRow.parentNode) loadingRow.remove();
      if (liveRow) liveRow.remove();

      if (streamError) {
        appendMessage(streamError.detail || "Đã xảy ra lỗi khi gọi AI.", "error");
        history.pop();
      } else {
        const reply = (finalPayload && finalPayload.reply) || streamedText || "";
        const tables = (finalPayload && Array.isArray(finalPayload.tables)) ? finalPayload.tables : [];
        appendMessage(reply, "assistant", tables);
        const { body } = splitReplyAndSources(reply);
        const compactAssistant = (body || reply).slice(0, MAX_HISTORY_ITEM_CHARS);
        history.push({ role: "assistant", content: compactAssistant });
        if (history.length > MAX_HISTORY_MESSAGES) {
          history = history.slice(-MAX_HISTORY_MESSAGES);
        }
      }
    }
  } catch (err) {
    loadingRow.remove();
    appendMessage(
      "Không kết nối được tới Backend. Hãy kiểm tra server uvicorn đang chạy.",
      "error"
    );
    history.pop();
  } finally {
    setBusyState(false);
    userInput.focus();
  }
}

syncRoleUI();

let authMode = "login"; // "login" | "register" | "forgot"
let authRole = "customer"; // "customer" | "owner" | "admin"
let authMethod = "phone"; // "phone" | "email"

function readSavedUser() {
  try {
    const raw = localStorage.getItem("sportai_current_user");
    return raw ? JSON.parse(raw) : null;
  } catch (_) {
    localStorage.removeItem("sportai_current_user");
    return null;
  }
}

function openAuthScreen(mode = "login", presetRole = "customer") {
  authMode = mode;
  authRole = presetRole === "owner" ? "owner" : "customer";
  const screen = document.getElementById("authScreen");
  if (!screen) return;
  screen.classList.remove("hidden");
  screen.setAttribute("aria-hidden", "false");
  renderAuthRoleTabs();
  renderAuthMode();
}

function closeAuthScreen() {
  const screen = document.getElementById("authScreen");
  if (!screen) return;
  screen.classList.add("hidden");
  screen.setAttribute("aria-hidden", "true");
}

function switchAuthRole(role) {
  if (role === "admin") {
    if (authMode === "login") {
      closeAuthScreen();
      openAdminLoginModal();
    }
    return;
  }
  authRole = role === "owner" ? "owner" : "customer";
  renderAuthRoleTabs();
  renderAuthMode();
}

function renderAuthRoleTabs() {
  const isRegister = authMode === "register";
  const adminTab = document.getElementById("authAdminTab");
  if (adminTab) adminTab.classList.toggle("hidden", isRegister);

  document.querySelectorAll("#authRoleTabs .auth-portal-tab").forEach((btn) => {
    const r = btn.dataset.role;
    btn.classList.toggle("active", r === authRole && !(r === "admin" && isRegister));
  });
}

function switchAuthMethod(method) {
  if (authMode === "register") return;
  authMethod = method;
  document.querySelectorAll(".auth-method-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.method === method);
  });
  document.getElementById("phoneInputGroup").classList.toggle("hidden", method !== "phone");
  document.getElementById("emailInputGroup").classList.toggle("hidden", method !== "email");
  document.getElementById("authFeedback").textContent = "";
}

function renderAuthMode() {
  const isRegister = authMode === "register";
  const isOwnerReg = isRegister && authRole === "owner";
  const isCustomerReg = isRegister && authRole === "customer";
  const isForgot = authMode === "forgot";

  document.getElementById("authScreenTitle").textContent = isOwnerReg
    ? "Đăng ký Chủ sân"
    : isCustomerReg
      ? "Đăng ký Khách hàng"
      : isForgot
        ? "Quên mật khẩu"
        : "Đăng nhập";

  document.getElementById("ownerRegisterFields")?.classList.toggle("hidden", !isOwnerReg);
  document.getElementById("authMethodTabs")?.classList.toggle("hidden", isRegister || isForgot);
  document.getElementById("regNameGroup")?.classList.toggle("hidden", !isCustomerReg);
  document.getElementById("regGenderGroup")?.classList.toggle("hidden", !isCustomerReg);
  document.getElementById("regDobGroup")?.classList.toggle("hidden", !isCustomerReg);
  document.getElementById("regAddressGroup")?.classList.toggle("hidden", !isCustomerReg);

  document.getElementById("phoneInputGroup")?.classList.toggle("hidden", isOwnerReg || (!isCustomerReg && authMethod !== "phone"));
  document.getElementById("emailInputGroup")?.classList.toggle("hidden", isOwnerReg || (!isCustomerReg && authMethod !== "email"));
  document.getElementById("passwordInputGroup")?.classList.toggle("hidden", isOwnerReg || isForgot);
  document.getElementById("forgotRow")?.classList.toggle("hidden", isRegister || isForgot);

  document.getElementById("authSubmitBtn").textContent = isRegister
    ? "TẠO TÀI KHOẢN"
    : isForgot
      ? "GỬI YÊU CẦU KHÔI PHỤC"
      : "ĐĂNG NHẬP";

  document.getElementById("authSwitchText").textContent = isRegister || isForgot
    ? "Đã có tài khoản?"
    : "Bạn chưa có tài khoản?";
  document.getElementById("authSwitchBtn").textContent = isRegister || isForgot
    ? "Đăng nhập"
    : "Đăng ký";
  document.getElementById("authFeedback").textContent = "";
}

function toggleAuthMode() {
  if (authMode === "login") {
    authMode = "register";
    if (authRole === "admin") authRole = "customer";
  } else {
    authMode = "login";
  }
  renderAuthRoleTabs();
  renderAuthMode();
}

function openForgotMode() {
  authMode = "forgot";
  renderAuthMode();
}

function toggleAuthPassword() {
  const input = document.getElementById("authPassword");
  input.type = input.type === "password" ? "text" : "password";
}

function toggleOwnerPassword() {
  const input = document.getElementById("ownerPassword");
  if (input) input.type = input.type === "password" ? "text" : "password";
}

async function handleAuthSubmit(e) {
  e.preventDefault();
  const feedback = document.getElementById("authFeedback");
  const submitBtn = document.getElementById("authSubmitBtn");
  feedback.style.color = "#dc2626";
  feedback.textContent = "";

    if (authMode === "register" && authRole === "owner") {
    const TenChuSan = document.getElementById("ownerName").value.trim();
    const SoDienThoai = document.getElementById("ownerPhone").value.trim();
    const Email = document.getElementById("ownerEmail").value.trim();
    const MST = document.getElementById("ownerMst").value.trim();
    const MatKhau = document.getElementById("ownerPassword").value;

    if (!TenChuSan || !SoDienThoai || !Email || !MST || !MatKhau) {
      feedback.textContent = "Vui lòng nhập đầy đủ Tên chủ sân, Số điện thoại, Email, MST và Mật khẩu.";
      return;
    }
    if (MatKhau.length < 6) {
      feedback.textContent = "Mật khẩu cần tối thiểu 6 ký tự.";
      return;
    }

    submitBtn.disabled = true;
    try {
      const res = await fetch("/api/auth/register-owner", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ TenChuSan, SoDienThoai, Email, MST, MatKhau }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        feedback.textContent = data.detail || "Đăng ký chủ sân thất bại.";
        return;
      }
      const ownerUser = {
        fullname: data.fullname || TenChuSan,
        role: "chu_san",
        ma_chu_san: data.ma_chu_san || null,
      };
      localStorage.setItem("sportai_current_user", JSON.stringify(ownerUser));
      document.getElementById("ownerPassword").value = "";
      applyLoggedInUser(ownerUser, { clearHistory: true });
      closeAuthScreen();
    } catch (_) {
      feedback.textContent = "Không kết nối được tới máy chủ xác thực.";
    } finally {
      submitBtn.disabled = false;
    }
    return;
  }


  const phone = document.getElementById("authPhone").value.trim();
  const email = document.getElementById("authEmail").value.trim();
  const password = document.getElementById("authPassword").value;

  if (authMode === "forgot") {
    const identifier = authMethod === "phone" ? phone : email;
    if (!identifier) {
      feedback.textContent = authMethod === "phone" ? "Vui lòng nhập số điện thoại." : "Vui lòng nhập email.";
      return;
    }
    feedback.style.color = "#15803d";
    feedback.textContent = `Đã ghi nhận yêu cầu khôi phục cho ${identifier}.`;
    return;
  }

  if (authMode === "register") {
    const TenKhach = document.getElementById("authFullname").value.trim();
    const GioiTinh = document.getElementById("authGender").value;
    const NgaySinh = document.getElementById("authDob").value;
    const Diachi = document.getElementById("authAddress").value.trim();

    if (!TenKhach || !phone || !email || !password || !GioiTinh || !NgaySinh || !Diachi) {
      feedback.textContent = "Vui lòng nhập đủ Họ và tên, SĐT, Email, Mật khẩu, Giới tính, Ngày sinh và Địa chỉ.";
      return;
    }
    if (password.length < 6) {
      feedback.textContent = "Mật khẩu cần tối thiểu 6 ký tự.";
      return;
    }

    submitBtn.disabled = true;
    try {
      const res = await fetch("/api/auth/register", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          TenKhach,
          SoDienThoai: phone,
          Email: email,
          MatKhau: password,
          GioiTinh,
          NgaySinh,
          Diachi,
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        feedback.textContent = data.detail || "Đăng ký tài khoản thất bại.";
        return;
      }
      const createdUser = {
        fullname: data.fullname || TenKhach,
        role: "customer",
        customer_id: data.customer_id || null,
      };
      localStorage.setItem("sportai_current_user", JSON.stringify(createdUser));
      document.getElementById("authPassword").value = "";
      applyLoggedInUser(createdUser, { clearHistory: true });
      closeAuthScreen();
    } catch (_) {
      feedback.textContent = "Không kết nối được tới máy chủ xác thực.";
    } finally {
      submitBtn.disabled = false;
    }
    return;
  }

  const identifier = authMethod === "phone" ? phone : email;
  if (!identifier || !password) {
    feedback.textContent = "Vui lòng nhập đầy đủ thông tin và mật khẩu.";
    return;
  }

  submitBtn.disabled = true;
  try {
    const res = await fetch("/api/auth/user-login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        identifier,
        mat_khau: password,
        role: authRole === "owner" ? "chu_san" : "customer",
      }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      feedback.textContent = data.detail || "Đăng nhập thất bại.";
      return;
    }
    const loggedUser = {
      fullname: data.fullname,
      role: data.role || (authRole === "owner" ? "chu_san" : "customer"),
      customer_id: data.customer_id || null,
      ma_chu_san: data.ma_chu_san || null,
    };
    localStorage.setItem("sportai_current_user", JSON.stringify(loggedUser));
    document.getElementById("authPassword").value = "";
    applyLoggedInUser(loggedUser, { clearHistory: true });
    closeAuthScreen();
  } catch (_) {
    feedback.textContent = "Không kết nối được tới máy chủ xác thực.";
  } finally {
    submitBtn.disabled = false;
  }
}


function applyLoggedInUser(user, { clearHistory = false } = {}) {
  if (user && typeof roleSelect !== "undefined" && roleSelect) {
    const targetRole = user.role || "customer";
    roleSelect.value = targetRole;
    previousRole = targetRole;

    if (targetRole === "admin") {
      adminSession = {
        ma_admin: user.ma_admin || user.fullname || "Admin",
        quyen: user.quyen || "Admin",
        role: "admin",
      };
    } else {
      adminSession = null;
      if (targetRole === "customer" && user.customer_id) {
        customerIdInput.value = user.customer_id;
        lastCommittedCustomerId = user.customer_id;
      } else if (targetRole === "chu_san" && user.ma_chu_san) {
        ownerIdInput.value = user.ma_chu_san;
        lastCommittedOwnerId = user.ma_chu_san;
      }
    }
    if (typeof syncRoleUI === "function") syncRoleUI();
    if (clearHistory) {
      clearChat(`Đã đăng nhập ${getRoleDescription()} — lịch sử hội thoại đã được làm mới.`);
    }
  }
  syncHeaderAuthState();
}

async function logoutAuthUser() {
  try {
    await fetch("/api/auth/logout", { method: "POST" });
  } catch (_) {
    // Ignore network error during local logout cleanup
  }
  localStorage.removeItem("sportai_current_user");
  adminSession = null;
  if (typeof roleSelect !== "undefined" && roleSelect) {
    roleSelect.value = "guest";
    previousRole = "guest";
    if (typeof syncRoleUI === "function") syncRoleUI();
  }
  syncHeaderAuthState();
  clearChat("Đã đăng xuất — lịch sử hội thoại đã được làm mới.");
}

function syncHeaderAuthState() {
  const user = readSavedUser();
  const authActions = document.getElementById("authActions");
  const userBadge = document.getElementById("userBadge");
  if (!authActions || !userBadge) return;

  if (user) {
    authActions.classList.add("hidden");
    userBadge.classList.remove("hidden");
    const roleLabel = user.role === "admin" ? "Admin" : user.role === "chu_san" ? "Chủ sân" : "Khách";
    document.getElementById("userGreeting").textContent = `${roleLabel}: ${user.fullname}`;
  } else {
    authActions.classList.remove("hidden");
    userBadge.classList.add("hidden");
  }
}

async function initAuthState() {
  await restoreAdminSession();
  if (adminSession) {
    const adminUser = {
      fullname: adminSession.ma_admin,
      role: "admin",
      ma_admin: adminSession.ma_admin,
      quyen: adminSession.quyen,
    };
    localStorage.setItem("sportai_current_user", JSON.stringify(adminUser));
    applyLoggedInUser(adminUser, { clearHistory: false });
    return;
  }

  const saved = readSavedUser();
  if (saved && saved.role === "admin") {
    // Server session expired or logged out; never keep stale client-only admin state
    localStorage.removeItem("sportai_current_user");
    syncHeaderAuthState();
    return;
  }
  if (saved) {
    applyLoggedInUser(saved, { clearHistory: false });
  } else {
    syncHeaderAuthState();
  }
}

function initImageLightbox() {
  if (!chatBox) return;

  const overlay = document.createElement("div");
  overlay.className = "img-lightbox hidden";
  overlay.setAttribute("role", "dialog");
  overlay.setAttribute("aria-modal", "true");

  const toolbar = document.createElement("div");
  toolbar.className = "img-lightbox-toolbar";

  const titleEl = document.createElement("span");
  titleEl.className = "img-lightbox-title";

  const zoomOutBtn = document.createElement("button");
  zoomOutBtn.type = "button";
  zoomOutBtn.className = "img-lightbox-btn";
  zoomOutBtn.textContent = "−";
  zoomOutBtn.title = "Thu nhỏ";

  const resetBtn = document.createElement("button");
  resetBtn.type = "button";
  resetBtn.className = "img-lightbox-btn";
  resetBtn.textContent = "100%";
  resetBtn.title = "Kích thước mặc định";

  const zoomInBtn = document.createElement("button");
  zoomInBtn.type = "button";
  zoomInBtn.className = "img-lightbox-btn";
  zoomInBtn.textContent = "+";
  zoomInBtn.title = "Phóng to";

  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.className = "img-lightbox-btn";
  closeBtn.textContent = "✕ Đóng";

  toolbar.append(titleEl, zoomOutBtn, resetBtn, zoomInBtn, closeBtn);

  const stage = document.createElement("div");
  stage.className = "img-lightbox-stage";

  const previewImg = document.createElement("img");
  previewImg.className = "img-lightbox-img";
  stage.appendChild(previewImg);

  overlay.append(toolbar, stage);
  document.body.appendChild(overlay);

  let scale = 1;
  const applyScale = (next) => {
    scale = Math.min(3, Math.max(0.75, Math.round(next * 100) / 100));
    previewImg.style.transform = `scale(${scale})`;
    previewImg.style.cursor = scale > 1 ? "zoom-out" : "zoom-in";
    resetBtn.textContent = `${Math.round(scale * 100)}%`;
  };

  const openLightbox = (src, alt) => {
    previewImg.src = src;
    previewImg.alt = alt || "Ảnh hướng dẫn";
    titleEl.textContent = alt || "Ảnh hướng dẫn";
    applyScale(1);
    overlay.classList.remove("hidden");
  };

  const closeLightbox = () => {
    overlay.classList.add("hidden");
    previewImg.removeAttribute("src");
  };

  chatBox.addEventListener("click", (e) => {
    const target = e.target;
    if (
      target &&
      target.tagName === "IMG" &&
      target.closest(".assistant .bubble")
    ) {
      openLightbox(target.src, target.alt);
    }
  });

  zoomInBtn.addEventListener("click", () => applyScale(scale + 0.25));
  zoomOutBtn.addEventListener("click", () => applyScale(scale - 0.25));
  resetBtn.addEventListener("click", () => applyScale(1));
  closeBtn.addEventListener("click", closeLightbox);

  previewImg.addEventListener("click", (e) => {
    e.stopPropagation();
    applyScale(scale > 1 ? 1 : 1.75);
  });

  overlay.addEventListener("click", (e) => {
    if (e.target === overlay || e.target === stage) {
      closeLightbox();
    }
  });

  overlay.addEventListener(
    "wheel",
    (e) => {
      if (overlay.classList.contains("hidden")) return;
      e.preventDefault();
      applyScale(scale + (e.deltaY < 0 ? 0.15 : -0.15));
    },
    { passive: false }
  );

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !overlay.classList.contains("hidden")) {
      closeLightbox();
    }
  });
}

document.addEventListener("DOMContentLoaded", () => {
  initAuthState();
  initImageLightbox();
});
