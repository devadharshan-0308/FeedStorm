(function () {
  if (document.getElementById('fs-ai-widget') || document.getElementById('tab-ai')) return;

  function esc(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
  }

  function formatReply(text) {
    return esc(text)
      .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
      .replace(/\*(.+?)\*/g, '<em>$1</em>')
      .replace(/`([^`]+)`/g, '<code style="background:#efe5d8;padding:1px 4px;border-radius:4px;font-size:11px;">$1</code>')
      .replace(/\n/g, '<br>');
  }

  const wrap = document.createElement('div');
  wrap.id = 'fs-ai-widget';
  wrap.style.cssText = 'position:fixed;bottom:20px;right:20px;z-index:9999;font-family:"Plus Jakarta Sans",system-ui,sans-serif;';

  wrap.innerHTML = `
    <button id="fs-ai-toggle" type="button" style="display:flex;align-items:center;gap:8px;padding:12px 20px;border-radius:9999px;background:#f46b1a;color:#fff;border:2px solid #fff;box-shadow:0 14px 34px rgba(244,107,26,0.42);font-size:13px;font-weight:800;cursor:pointer;">
      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path></svg>
      Ask FeedStorm AI
    </button>

    <div id="fs-ai-panel" style="display:none;width:350px;max-width:calc(100vw - 32px);background:#faf4ec;border:1px solid rgba(22,22,24,0.12);border-radius:20px;box-shadow:0 24px 60px rgba(22,22,24,0.25);overflow:hidden;margin-bottom:10px;">
      <div style="display:flex;align-items:center;justify-content:space-between;padding:12px 16px;background:#161618;color:#fff;">
        <div>
          <div style="font-size:13px;font-weight:800;">FeedStorm AI</div>
          <div id="fs-ai-mode" style="font-size:10px;color:#f5ece2;opacity:0.75;">Gemini + MCP Energy Helper</div>
        </div>
        <button id="fs-ai-close" type="button" style="background:transparent;border:none;color:#fff;font-size:18px;cursor:pointer;line-height:1;">&times;</button>
      </div>

      <div id="fs-ai-messages" style="height:260px;overflow-y:auto;padding:12px;display:flex;flex-direction:column;gap:8px;font-size:12.5px;line-height:1.45;color:#161618;">
        <div style="background:#fff;border:1px solid rgba(22,22,24,0.08);border-radius:12px;padding:10px 12px;">
          Hi! Ask me anything about your electricity usage, units (kWh), waste alerts, or how to cut your bill in ₹.
        </div>
      </div>

      <div style="padding:0 12px 8px;display:flex;flex-wrap:wrap;gap:6px;">
        <button type="button" class="fs-ai-chip" data-q="How much ₹ can I save?" style="font-size:11px;padding:4px 9px;border-radius:9999px;background:#efe5d8;border:1px solid rgba(22,22,24,0.1);color:#161618;cursor:pointer;font-weight:600;">How much ₹ can I save?</button>
        <button type="button" class="fs-ai-chip" data-q="Show waste alerts" style="font-size:11px;padding:4px 9px;border-radius:9999px;background:#efe5d8;border:1px solid rgba(22,22,24,0.1);color:#161618;cursor:pointer;font-weight:600;">Show waste alerts</button>
        <button type="button" class="fs-ai-chip" data-q="Give me 5 power saving tips" style="font-size:11px;padding:4px 9px;border-radius:9999px;background:#efe5d8;border:1px solid rgba(22,22,24,0.1);color:#161618;cursor:pointer;font-weight:600;">5 saving tips</button>
      </div>

      <form id="fs-ai-form" style="display:flex;gap:6px;padding:10px 12px;border-top:1px solid rgba(22,22,24,0.08);background:#fff;">
        <input id="fs-ai-input" type="text" placeholder="Ask about your bill or AC..." required style="flex:1;padding:8px 11px;border-radius:9999px;border:1px solid rgba(22,22,24,0.16);font-size:12.5px;outline:none;color:#161618;background:#faf4ec;" />
        <button id="fs-ai-send" type="submit" style="padding:8px 14px;border-radius:9999px;border:none;background:#f46b1a;color:#fff;font-size:12px;font-weight:700;cursor:pointer;">Ask</button>
      </form>
    </div>
  `;

  document.body.appendChild(wrap);

  const toggleBtn = document.getElementById('fs-ai-toggle');
  const panel = document.getElementById('fs-ai-panel');
  const closeBtn = document.getElementById('fs-ai-close');
  const msgs = document.getElementById('fs-ai-messages');
  const form = document.getElementById('fs-ai-form');
  const input = document.getElementById('fs-ai-input');
  const modeLabel = document.getElementById('fs-ai-mode');

  function getActiveBuildingId() {
    const param = new URLSearchParams(window.location.search).get('building_id');
    if (param) return param;
    const simSel = document.getElementById('sim-building');
    if (simSel && simSel.value && simSel.value !== 'ALL') return simSel.value;
    return 'B004';
  }

  function addBubble(html, isUser) {
    const div = document.createElement('div');
    div.style.cssText = isUser
      ? 'align-self:flex-end;max-width:85%;background:#f46b1a;color:#fff;border-radius:12px;padding:8px 12px;'
      : 'align-self:flex-start;max-width:92%;background:#fff;border:1px solid rgba(22,22,24,0.08);border-radius:12px;padding:9px 12px;';
    div.innerHTML = html;
    msgs.appendChild(div);
    msgs.scrollTop = msgs.scrollHeight;
    return div;
  }

  async function sendQuestion(q) {
    const text = q.trim();
    if (!text) return;
    addBubble(esc(text), true);
    input.value = '';
    const loading = addBubble('Checking FeedStorm data...', false);
    try {
      const resp = await fetch('/api/ai/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: text, building_id: getActiveBuildingId() }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || 'Could not reach AI helper');
      const toolsNote = (data.tools_used && data.tools_used.length)
        ? `<div style="margin-top:6px;font-size:10px;color:#78716c;">MCP tools: ${esc(data.tools_used.join(', '))}</div>`
        : '';
      loading.innerHTML = formatReply(data.answer || 'No reply.') + toolsNote;
    } catch (err) {
      loading.innerHTML = `<span style="color:#dc2626;">${esc(err.message)}</span>`;
    }
  }

  async function openWidget() {
    panel.style.display = 'block';
    toggleBtn.style.display = 'none';
    try {
      const s = await (await fetch('/api/ai/status')).json();
      modeLabel.textContent = s.gemini_configured
        ? `Connected: ${s.model} + MCP`
        : 'MCP Live Mode (add GEMINI_API_KEY for Gemini)';
    } catch (_) {}
    input.focus();
  }

  window.openFeedStormAI = openWidget;

  toggleBtn.addEventListener('click', openWidget);

  closeBtn.addEventListener('click', () => {
    panel.style.display = 'none';
    toggleBtn.style.display = 'flex';
  });

  document.querySelectorAll('.fs-ai-chip').forEach((btn) => {
    btn.addEventListener('click', () => sendQuestion(btn.dataset.q || ''));
  });

  form.addEventListener('submit', (e) => {
    e.preventDefault();
    sendQuestion(input.value);
  });
})();
