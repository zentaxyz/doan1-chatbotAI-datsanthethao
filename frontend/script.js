const chatBox = document.getElementById("chatBox");
const userInput = document.getElementById("userInput");
const sendBtn = document.getElementById("sendBtn");
const sidebar = document.getElementById("sidebar");

let history = [];

function getCurrentTime() {
  const now = new Date();
  return now.toLocaleTimeString("vi-VN", { hour: "2-digit", minute: "2-digit" });
}

document.getElementById("initTime").textContent = getCurrentTime();

function toggleSidebar() {
  sidebar.classList.toggle("collapsed");
}

function appendMessage(text, role) {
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
  bubble.textContent = text;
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

function clearChat() {
  history = [];
  location.reload();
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

  appendMessage(text, "user");
  history.push({ role: "user", content: text });
  userInput.value = "";
  sendBtn.disabled = true;

  const loadingRow = appendTypingIndicator();

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages: history }),
    });

    const data = await res.json();
    loadingRow.remove();

    if (!res.ok) {
      appendMessage(data.detail || "Đã xảy ra lỗi khi gọi AI.", "error");
      history.pop();
    } else {
      appendMessage(data.reply, "assistant");
      history.push({ role: "assistant", content: data.reply });
    }
  } catch (err) {
    loadingRow.remove();
    appendMessage(
      "Không kết nối được tới Backend. Hãy kiểm tra server uvicorn đang chạy.",
      "error"
    );
    history.pop();
  } finally {
    sendBtn.disabled = false;
    userInput.focus();
  }
}