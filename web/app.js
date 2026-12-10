/* botbuddy web client: đăng nhập bằng username -> chọn quán -> chat với agent (SSE). */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const state = {
    customer: JSON.parse(localStorage.getItem("bb_customer") || "null"),
    restaurant: null,
    sending: false,
    cart: null,
  };

  // ---------------------------------------------------------------- API
  async function api(path, options = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });
    if (!res.ok) {
      let detail = res.statusText;
      try { detail = (await res.json()).detail || detail; } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }
  const qs = () =>
    `username=${encodeURIComponent(state.customer.username)}&restaurant_id=${encodeURIComponent(state.restaurant.id)}`;

  // ---------------------------------------------------------------- Utils
  const vnd = (n) => `${Math.round(n).toLocaleString("vi-VN")}đ`;
  const escapeHtml = (s) =>
    s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

  function inline(s) {
    return escapeHtml(s)
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>");
  }

  /** Markdown tối giản: đoạn văn, danh sách, tiêu đề, bảng, in đậm/nghiêng, code. */
  function renderMarkdown(text) {
    const lines = text.replace(/\r/g, "").split("\n");
    const out = [];
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      if (!line.trim()) { i++; continue; }
      if (/^\s*\|.*\|\s*$/.test(line)) {
        const rows = [];
        while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) rows.push(lines[i++]);
        const cells = (r) => r.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
        const body = rows.filter((r) => !/^\s*\|[\s:|-]+\|\s*$/.test(r));
        const [head, ...rest] = body;
        let html = "<table><thead><tr>" + cells(head).map((c) => `<th>${inline(c)}</th>`).join("") + "</tr></thead><tbody>";
        html += rest.map((r) => "<tr>" + cells(r).map((c) => `<td>${inline(c)}</td>`).join("") + "</tr>").join("");
        out.push(html + "</tbody></table>");
        continue;
      }
      if (/^\s*[-*•]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*[-*•]\s+/.test(lines[i])) items.push(lines[i++].replace(/^\s*[-*•]\s+/, ""));
        out.push("<ul>" + items.map((it) => `<li>${inline(it)}</li>`).join("") + "</ul>");
        continue;
      }
      if (/^\s*\d+[.)]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i])) items.push(lines[i++].replace(/^\s*\d+[.)]\s+/, ""));
        out.push("<ol>" + items.map((it) => `<li>${inline(it)}</li>`).join("") + "</ol>");
        continue;
      }
      const h = line.match(/^(#{1,6})\s+(.*)$/);
      if (h) { out.push(`<h4>${inline(h[2])}</h4>`); i++; continue; }
      const para = [];
      while (i < lines.length && lines[i].trim() && !/^\s*([-*•]|\d+[.)]|\||#)/.test(lines[i])) para.push(lines[i++]);
      if (!para.length) para.push(lines[i++]);
      out.push(`<p>${para.map(inline).join("<br>")}</p>`);
    }
    return out.join("");
  }

  function show(screen) {
    for (const id of ["screen-login", "screen-restaurants", "screen-chat"]) $(id).hidden = id !== screen;
  }

  // ---------------------------------------------------------------- Login
  $("login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const username = $("username").value.trim().toLowerCase();
    if (!username) return;
    $("login-error").hidden = true;
    try {
      state.customer = await api("/api/login", { method: "POST", body: JSON.stringify({ username }) });
      localStorage.setItem("bb_customer", JSON.stringify(state.customer));
      openRestaurants();
    } catch (err) {
      $("login-error").textContent = err.message;
      $("login-error").hidden = false;
    }
  });

  $("logout-btn").addEventListener("click", () => {
    localStorage.removeItem("bb_customer");
    state.customer = null;
    $("username").value = "";
    show("screen-login");
  });

  // ---------------------------------------------------------------- Restaurants
  async function openRestaurants() {
    $("customer-name").textContent = state.customer.name;
    show("screen-restaurants");
    const list = $("restaurant-list");
    list.innerHTML = '<li class="muted">Đang tải...</li>';
    try {
      const restaurants = await api("/api/restaurants");
      list.innerHTML = "";
      for (const r of restaurants) {
        const li = document.createElement("li");
        li.innerHTML = `
          <button class="restaurant">
            <div class="restaurant-avatar">${escapeHtml(r.name.charAt(0))}</div>
            <div class="restaurant-info">
              <strong>${escapeHtml(r.name)}</strong>
              <span class="restaurant-meta">${escapeHtml(r.cuisine)} · ${escapeHtml(r.opening_hours)}</span>
              <span class="restaurant-meta">${escapeHtml(r.address)}</span>
            </div>
            <svg viewBox="0 0 24 24"><path d="M9 6l6 6-6 6"/></svg>
          </button>`;
        li.querySelector("button").addEventListener("click", () => openChat(r));
        list.appendChild(li);
      }
    } catch (err) {
      list.innerHTML = `<li class="error">${escapeHtml(err.message)}</li>`;
    }
  }

  // ---------------------------------------------------------------- Chat
  const SUGGESTIONS = [
    "Quán có món gì ngon?",
    "Gợi ý món cho 2 người, ngân sách 500k",
    "Có món nào ngọt ngọt không?",
    "Tính tiền giúp mình",
  ];

  async function openChat(restaurant) {
    state.restaurant = restaurant;
    $("chat-title").textContent = restaurant.name;
    $("chat-subtitle").textContent = restaurant.cuisine;
    show("screen-chat");
    $("messages").innerHTML = "";
    updateBadge(0);
    try {
      const [history, cart] = await Promise.all([api(`/api/chat/history?${qs()}`), api(`/api/cart?${qs()}`)]);
      setCart(cart);
      if (!history.length) renderEmpty();
      for (const m of history) addMessage(m.role, m.content);
      scrollBottom();
    } catch (err) {
      addMessage("assistant", err.message, { error: true });
    }
    $("input").focus();
  }

  function renderEmpty() {
    const el = document.createElement("div");
    el.className = "empty";
    el.id = "empty";
    el.innerHTML = `<h3>${escapeHtml(state.restaurant.name)}</h3>
      <p class="muted">Hỏi mình về món ăn, gọi món hoặc tính tiền nhé.</p>
      <div class="suggestions">${SUGGESTIONS.map((s) => `<button class="suggestion">${escapeHtml(s)}</button>`).join("")}</div>`;
    el.querySelectorAll(".suggestion").forEach((b) => b.addEventListener("click", () => send(b.textContent)));
    $("messages").appendChild(el);
  }

  function addMessage(role, content, { error = false } = {}) {
    $("empty")?.remove();
    const wrap = document.createElement("div");
    wrap.className = `msg ${role}${error ? " error" : ""}`;
    const tools = document.createElement("div");
    tools.className = "tools";
    tools.hidden = true;
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    if (role === "user") bubble.textContent = content;
    else bubble.innerHTML = content ? renderMarkdown(content) : '<span class="typing"><span></span><span></span><span></span></span>';
    wrap.append(tools, bubble);
    $("messages").appendChild(wrap);
    scrollBottom();
    return { wrap, tools, bubble };
  }

  const scrollBottom = () => { const m = $("messages"); m.scrollTop = m.scrollHeight; };

  async function send(text) {
    text = text.trim();
    if (!text || state.sending) return;
    state.sending = true;
    $("send-btn").disabled = true;
    $("input").value = "";
    autosize();
    addMessage("user", text);
    const view = addMessage("assistant", "");
    let answer = "";
    const chips = {};

    const handle = (ev) => {
      if (ev.type === "token") {
        answer += ev.content;
        view.bubble.innerHTML = renderMarkdown(answer);
      } else if (ev.type === "tool_start") {
        view.tools.hidden = false;
        const chip = document.createElement("span");
        chip.className = "tool-chip running";
        chip.textContent = ev.label;
        view.tools.appendChild(chip);
        (chips[ev.name] ||= []).push(chip);
        if (answer) answer += "\n\n";
      } else if (ev.type === "tool_end") {
        const chip = (chips[ev.name] || []).shift();
        if (chip) chip.classList.remove("running");
      } else if (ev.type === "cart") {
        setCart(ev.cart);
      } else if (ev.type === "done") {
        view.bubble.innerHTML = renderMarkdown(ev.message || answer);
      } else if (ev.type === "error") {
        view.wrap.classList.add("error");
        view.bubble.textContent = ev.detail;
      }
      scrollBottom();
    };

    try {
      const res = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username: state.customer.username, restaurant_id: state.restaurant.id, message: text }),
      });
      if (!res.ok) {
        let detail = res.statusText;
        try { detail = (await res.json()).detail || detail; } catch (_) {}
        throw new Error(detail);
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let idx;
        while ((idx = buffer.indexOf("\n\n")) >= 0) {
          const raw = buffer.slice(0, idx);
          buffer = buffer.slice(idx + 2);
          const data = raw.split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5).trim()).join("");
          if (data) handle(JSON.parse(data));
        }
      }
    } catch (err) {
      handle({ type: "error", detail: `Không gửi được tin nhắn: ${err.message}` });
    } finally {
      state.sending = false;
      $("send-btn").disabled = false;
      $("input").focus();
    }
  }

  // ---------------------------------------------------------------- Composer
  function autosize() {
    const t = $("input");
    t.style.height = "auto";
    t.style.height = Math.min(t.scrollHeight, 140) + "px";
  }
  $("input").addEventListener("input", autosize);
  $("input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      send($("input").value);
    }
  });
  $("composer").addEventListener("submit", (e) => { e.preventDefault(); send($("input").value); });
  $("back-btn").addEventListener("click", openRestaurants);
  $("reset-btn").addEventListener("click", async () => {
    if (state.sending || !confirm("Xoá toàn bộ cuộc trò chuyện và giỏ hàng với quán này?")) return;
    await api(`/api/chat?${qs()}`, { method: "DELETE" });
    $("messages").innerHTML = "";
    setCart(await api(`/api/cart?${qs()}`));
    renderEmpty();
  });

  // ---------------------------------------------------------------- Cart & menu sheet
  function updateBadge(n) {
    $("cart-badge").textContent = n;
    $("cart-badge").hidden = !n;
  }
  function setCart(cart) {
    state.cart = cart;
    updateBadge(cart ? cart.item_count : 0);
    if (!$("sheet").hidden && $("sheet").dataset.kind === "cart") renderCart();
  }

  function openSheet(kind, title) {
    $("sheet").dataset.kind = kind;
    $("sheet-title").textContent = title;
    $("sheet").hidden = false;
    $("sheet-backdrop").hidden = false;
  }
  function closeSheet() { $("sheet").hidden = true; $("sheet-backdrop").hidden = true; }
  $("sheet-close").addEventListener("click", closeSheet);
  $("sheet-backdrop").addEventListener("click", closeSheet);

  function renderCart() {
    const c = state.cart;
    const body = $("sheet-body");
    if (!c || !c.lines.length) {
      body.innerHTML = '<p class="muted">Giỏ hàng đang trống. Hãy nhờ botbuddy gợi ý và gọi món nhé.</p>';
      return;
    }
    const rows = c.lines.map((l) => `
      <div class="cart-line">
        <div><div>${l.qty} × ${escapeHtml(l.name)}</div>${l.note ? `<div class="note">${escapeHtml(l.note)}</div>` : ""}</div>
        <div class="price">${vnd(l.amount)}</div>
      </div>`).join("");
    const bill = [
      ["Tạm tính", vnd(c.subtotal)],
      c.discount ? [`Giảm giá (${escapeHtml(c.voucher_code)})`, `-${vnd(c.discount)}`] : null,
      c.service_charge ? [`Phí phục vụ ${Math.round(c.service_charge_rate * 100)}%`, vnd(c.service_charge)] : null,
      c.vat ? [`VAT ${Math.round(c.vat_rate * 100)}%`, vnd(c.vat)] : null,
    ].filter(Boolean).map(([k, v]) => `<div class="bill-row"><span>${k}</span><span class="price">${v}</span></div>`).join("");
    const note = c.voucher_note ? `<p class="muted small" style="margin-top:6px">${escapeHtml(c.voucher_note)}</p>` : "";
    body.innerHTML = `${rows}<div style="margin-top:10px">${bill}
      <div class="bill-row total"><span>Tổng cộng</span><span class="price">${vnd(c.total)}</span></div></div>${note}
      <button class="btn btn-primary" id="checkout-btn">Thanh toán</button>`;
    $("checkout-btn").addEventListener("click", () => { closeSheet(); send("Mình muốn thanh toán"); });
  }

  $("cart-btn").addEventListener("click", () => { openSheet("cart", "Giỏ hàng"); renderCart(); });

  $("menu-btn").addEventListener("click", async () => {
    openSheet("menu", `Menu · ${state.restaurant.name}`);
    const body = $("sheet-body");
    body.innerHTML = '<p class="muted">Đang tải...</p>';
    try {
      const menu = await api(`/api/restaurants/${encodeURIComponent(state.restaurant.id)}/menu`);
      const groups = {};
      for (const d of menu) (groups[d.category] ||= []).push(d);
      body.innerHTML = Object.entries(groups).map(([cat, items]) => `
        <div class="menu-cat">${escapeHtml(cat)}</div>
        ${items.map((d) => `
          <button class="menu-item${d.is_available === false ? " off" : ""}" data-name="${escapeHtml(d.name)}">
            <div><div>${escapeHtml(d.name)}${d.is_available === false ? " · tạm hết" : ""}</div>
            <div class="desc">${escapeHtml(d.description)}</div></div>
            <div class="price">${vnd(d.price)}</div>
          </button>`).join("")}`).join("");
      body.querySelectorAll(".menu-item").forEach((b) => b.addEventListener("click", () => {
        closeSheet();
        $("input").value = `Cho mình hỏi về món ${b.dataset.name}`;
        autosize();
        $("input").focus();
      }));
    } catch (err) {
      body.innerHTML = `<p class="error">${escapeHtml(err.message)}</p>`;
    }
  });

  // ---------------------------------------------------------------- Start
  if (state.customer) openRestaurants();
  else show("screen-login");
})();
