const API = '';

// ─── State ──────────────────────────────────────────────

let chatSessionId = 'session_' + Date.now();
let chatStreaming = false;
let chatAbortController = null;

// ─── API helper ─────────────────────────────────────────

async function api(path, opts = {}) {
    const res = await fetch(API + path, {
        headers: { 'Content-Type': 'application/json', ...opts.headers },
        ...opts,
    });
    if (!res.ok) {
        let detail = res.statusText;
        try {
            const err = await res.json();
            detail = err.detail || detail;
        } catch (_) {}
        throw new Error(detail);
    }
    return res.json();
}

// ─── Chat ───────────────────────────────────────────────

function chatSuggest(text) {
    document.getElementById('chat-input').value = text;
    sendChat();
}

function newChat() {
    chatSessionId = 'session_' + Date.now();
    const container = document.getElementById('chat-messages');
    container.innerHTML = `
        <div class="chat-welcome">
            <h2>LocalPieces AI</h2>
            <p>Search, save, analyze, explain — just ask.</p>
            <div class="chat-suggestions">
                <button class="chat-suggestion" onclick="chatSuggest('List all my snippets')">List my snippets</button>
                <button class="chat-suggestion" onclick="chatSuggest('Explain my fibonacci code')">Explain fibonacci</button>
                <button class="chat-suggestion" onclick="chatSuggest('Find code related to authentication')">Find auth code</button>
                <button class="chat-suggestion" onclick="chatSuggest('What is the system status?')">System status</button>
            </div>
        </div>`;
    document.getElementById('chat-context-bar').style.display = 'none';
    toast('New conversation started');
}

async function loadChatModels() {
    try {
        const models = await api('/chat/models');
        const select = document.getElementById('chat-model');
        if (models.length === 0) {
            select.innerHTML = '<option value="">No models (LM Studio offline?)</option>';
            return;
        }
        select.innerHTML = models.map(m =>
            `<option value="${escapeHtml(m.id)}" ${m.id.includes('qwen3-vl') ? 'selected' : ''}>${escapeHtml(m.id)}</option>`
        ).join('');
    } catch (e) {
        console.error('Failed to load models:', e);
    }
}

async function sendChat() {
    const input = document.getElementById('chat-input');
    const message = input.value.trim();
    if (!message || chatStreaming) return;

    const container = document.getElementById('chat-messages');
    const welcome = container.querySelector('.chat-welcome');
    if (welcome) welcome.remove();

    // Add user message
    const userDiv = document.createElement('div');
    userDiv.className = 'chat-msg user';
    userDiv.innerHTML = escapeHtml(message);
    container.appendChild(userDiv);
    input.value = '';
    autoResizeInput(input);

    // Create AI message container
    const aiDiv = document.createElement('div');
    aiDiv.className = 'chat-msg ai';
    const contentDiv = document.createElement('div');
    contentDiv.className = 'chat-msg-content';
    const cursor = document.createElement('span');
    cursor.className = 'chat-cursor';
    contentDiv.appendChild(cursor);
    aiDiv.appendChild(contentDiv);
    container.appendChild(aiDiv);
    container.scrollTop = container.scrollHeight;

    const model = document.getElementById('chat-model').value;
    const sendBtn = document.getElementById('chat-send-btn');

    chatStreaming = true;
    sendBtn.classList.add('streaming');
    sendBtn.innerHTML = '<svg width="20" height="20" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>';

    let fullText = '';
    let tokenCount = 0;

    try {
        chatAbortController = new AbortController();
        const resp = await fetch(API + '/chat/stream', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message, use_context: true, session_id: chatSessionId, model }),
            signal: chatAbortController.signal,
        });

        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n');
            buffer = lines.pop() || '';

            for (const line of lines) {
                if (!line.startsWith('data: ')) continue;
                const dataStr = line.slice(6).trim();
                if (!dataStr) continue;

                try {
                    const data = JSON.parse(dataStr);

                    if (data.type === 'tools') {
                        showToolResults(data.results, container, aiDiv);
                    } else if (data.type === 'token') {
                        fullText += data.content;
                        tokenCount++;
                        renderStreamingMarkdown(contentDiv, fullText);
                        container.scrollTop = container.scrollHeight;
                    } else if (data.type === 'done') {
                        const stats = data.stats || {};
                        const statsDiv = document.createElement('div');
                        statsDiv.className = 'chat-stats';
                        statsDiv.textContent = `${stats.output_tokens || tokenCount} tokens | ${stats.tokens_per_second || 0} tok/s | ${stats.elapsed_ms || 0}ms`;
                        aiDiv.appendChild(statsDiv);
                    } else if (data.type === 'error') {
                        contentDiv.innerHTML = `<span style="color:var(--red);">Error: ${escapeHtml(data.message)}</span>`;
                    }
                } catch (e) { /* skip parse errors */ }
            }
        }
    } catch (e) {
        if (e.name !== 'AbortError') {
            contentDiv.innerHTML = `<span style="color:var(--red);">Connection error: ${escapeHtml(e.message)}</span>`;
        }
    }

    // Remove cursor, final render
    const cursorEl = contentDiv.querySelector('.chat-cursor');
    if (cursorEl) cursorEl.remove();
    if (fullText) renderStreamingMarkdown(contentDiv, fullText);

    chatStreaming = false;
    chatAbortController = null;
    sendBtn.classList.remove('streaming');
    sendBtn.innerHTML = '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 2L11 13"/><path d="M22 2L15 22L11 13L2 9L22 2Z"/></svg>';
    container.scrollTop = container.scrollHeight;
}

async function explainSnippet(id) {
    const container = document.getElementById('chat-messages');
    const welcome = container.querySelector('.chat-welcome');
    if (welcome) welcome.remove();

    const userDiv = document.createElement('div');
    userDiv.className = 'chat-msg user';
    userDiv.textContent = `Explain snippet ${id.substring(0, 8)}...`;
    container.appendChild(userDiv);

    const aiDiv = document.createElement('div');
    aiDiv.className = 'chat-msg ai';
    const contentDiv = document.createElement('div');
    contentDiv.className = 'chat-msg-content';
    const cursor = document.createElement('span');
    cursor.className = 'chat-cursor';
    contentDiv.appendChild(cursor);
    aiDiv.appendChild(contentDiv);
    container.appendChild(aiDiv);
    container.scrollTop = container.scrollHeight;

    const model = document.getElementById('chat-model')?.value || '';
    let fullText = '';

    try {
        const resp = await fetch(API + `/chat/explain/${id}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ session_id: chatSessionId, model }),
        });

        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split('\n');
            buffer = lines.pop() || '';

            for (const line of lines) {
                if (!line.startsWith('data: ')) continue;
                try {
                    const data = JSON.parse(line.slice(6).trim());
                    if (data.type === 'token') {
                        fullText += data.content;
                        renderStreamingMarkdown(contentDiv, fullText);
                        container.scrollTop = container.scrollHeight;
                    } else if (data.type === 'done') {
                        const stats = data.stats || {};
                        const statsDiv = document.createElement('div');
                        statsDiv.className = 'chat-stats';
                        statsDiv.textContent = `${stats.output_tokens || 0} tokens | ${stats.tokens_per_second || 0} tok/s | ${stats.elapsed_ms || 0}ms`;
                        aiDiv.appendChild(statsDiv);
                    }
                } catch (_) {}
            }
        }
    } catch (e) {
        contentDiv.innerHTML = `<span style="color:var(--red);">Error: ${escapeHtml(e.message)}</span>`;
    }

    const cursorEl = contentDiv.querySelector('.chat-cursor');
    if (cursorEl) cursorEl.remove();
    if (fullText) renderStreamingMarkdown(contentDiv, fullText);
    container.scrollTop = container.scrollHeight;
}

// ─── Tool Results Display ───────────────────────────────

function showToolResults(results, container, beforeEl) {
    if (!results || results.length === 0) return;
    const bar = document.getElementById('chat-context-bar');

    for (const r of results) {
        if (!r || !r.tool) continue;

        if (r.tool === 'search' && r.results) {
            bar.style.display = 'flex';
            bar.innerHTML = '<span class="context-label">Context:</span>' +
                r.results.map(s => {
                    const score = Math.round((s.score || 0) * 100);
                    return `<span class="context-chip" title="${escapeHtml(s.language)} | ${score}% match">${escapeHtml(s.title)}</span>`;
                }).join('');
            continue;
        }

        const card = document.createElement('div');
        card.className = 'tool-card';

        if (r.tool === 'save') {
            card.innerHTML = `<div class="tool-icon">+</div><div class="tool-body"><strong>Saved</strong> ${escapeHtml(r.title)} <span class="lang-tag">${escapeHtml(r.language)}</span>${r.definitions ? ` | ${r.definitions} defs` : ''}${r.security_issues ? ` | ${r.security_issues} issues` : ''}</div>`;
        } else if (r.tool === 'analyze') {
            const defs = (r.definitions || []).map(d => d.name).join(', ');
            const secCount = (r.security_issues || []).length;
            card.innerHTML = `<div class="tool-icon">A</div><div class="tool-body"><strong>Analysis</strong> <span class="lang-tag">${escapeHtml(r.language)}</span> | Complexity: ${r.complexity || 0}${defs ? ` | Defs: ${escapeHtml(defs)}` : ''}${secCount > 0 ? ` | <span style="color:var(--red)">${secCount} security issues</span>` : ''}</div>`;
        } else if (r.tool === 'security') {
            const color = r.high > 0 ? 'var(--red)' : r.medium > 0 ? 'var(--orange)' : 'var(--green)';
            card.innerHTML = `<div class="tool-icon" style="color:${color}">S</div><div class="tool-body"><strong>Security Scan</strong> ${r.total || 0} issues (${r.high || 0} high, ${r.medium || 0} medium)</div>`;
            if (r.issues && r.issues.length > 0) {
                card.innerHTML += '<div class="tool-details">' + r.issues.map(i =>
                    `<div class="tool-issue"><span style="color:${i.severity === 'high' ? 'var(--red)' : 'var(--orange)'}">${escapeHtml(i.severity || 'info')}</span> ${escapeHtml(i.label)}${i.line ? ` (line ${i.line})` : ''}</div>`
                ).join('') + '</div>';
            }
        } else if (r.tool === 'list') {
            const langs = Object.entries(r.by_language || {}).map(([k,v]) => `${k}: ${v}`).join(', ');
            card.innerHTML = `<div class="tool-icon">L</div><div class="tool-body"><strong>${r.total} snippets</strong> | ${langs}</div>`;
        } else if (r.tool === 'status') {
            card.innerHTML = `<div class="tool-icon">S</div><div class="tool-body"><strong>System</strong> ${r.assets || 0} assets, ${r.vectors || 0} vectors</div>`;
        } else if (r.tool === 'delete') {
            if (r.confirm_needed) {
                card.innerHTML = `<div class="tool-icon" style="color:var(--orange)">?</div><div class="tool-body">${escapeHtml(r.message)}</div>`;
            } else {
                card.innerHTML = `<div class="tool-icon" style="color:var(--red)">X</div><div class="tool-body"><strong>Deleted</strong> ${escapeHtml(r.id || '')}</div>`;
            }
        } else if (r.tool === 'explain' && r.snippet) {
            bar.style.display = 'flex';
            bar.innerHTML = `<span class="context-label">Explaining:</span><span class="context-chip">${escapeHtml(r.snippet.title)}</span>`;
            continue;
        } else if (r.error) {
            card.innerHTML = `<div class="tool-icon" style="color:var(--red)">!</div><div class="tool-body">${escapeHtml(r.error)}</div>`;
        } else {
            continue;
        }

        container.insertBefore(card, beforeEl);
    }
}

// ─── Markdown Rendering ─────────────────────────────────

function renderStreamingMarkdown(container, text) {
    const hadCursor = container.querySelector('.chat-cursor');
    container.innerHTML = formatMarkdown(text);
    if (hadCursor) {
        const cursor = document.createElement('span');
        cursor.className = 'chat-cursor';
        container.appendChild(cursor);
    }
}

function formatMarkdown(text) {
    text = escapeHtml(text);
    // Thinking tags
    text = text.replace(/&lt;think&gt;([\s\S]*?)&lt;\/think&gt;/g, (_, content) =>
        `<details class="chat-thinking-block"><summary>Thinking...</summary><div class="thinking-content">${content}</div></details>`
    );
    // Code blocks
    text = text.replace(/```(\w*)\n([\s\S]*?)```/g, (_, lang, code) => {
        const langLabel = lang ? `<span class="code-lang">${lang}</span>` : '';
        return `<div class="code-block-wrap">${langLabel}<pre><code>${code}</code></pre></div>`;
    });
    // Inline code
    text = text.replace(/`([^`]+)`/g, '<code>$1</code>');
    // Bold
    text = text.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
    // Italic
    text = text.replace(/(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)/g, '<em>$1</em>');
    // Headers
    text = text.replace(/^### (.+)$/gm, '<h4>$1</h4>');
    text = text.replace(/^## (.+)$/gm, '<h3>$1</h3>');
    // Bullet lists
    text = text.replace(/^- (.+)$/gm, '<li>$1</li>');
    text = text.replace(/(<li>.*<\/li>\n?)+/g, '<ul>$&</ul>');
    // Numbered lists
    text = text.replace(/^\d+\. (.+)$/gm, '<li>$1</li>');
    // Line breaks
    text = text.replace(/\n/g, '<br>');
    text = text.replace(/<br><br>/g, '<br>');
    return text;
}

// ─── Helpers ────────────────────────────────────────────

function autoResizeInput(el) {
    el.style.height = 'auto';
    el.style.height = Math.min(el.scrollHeight, 200) + 'px';
}

function escapeHtml(str) {
    if (str == null) return '';
    const div = document.createElement('div');
    div.textContent = String(str);
    return div.innerHTML;
}

function toast(msg) {
    const el = document.createElement('div');
    el.className = 'toast';
    el.textContent = msg;
    document.body.appendChild(el);
    setTimeout(() => el.remove(), 3000);
}

// ─── Input handlers ─────────────────────────────────────

document.addEventListener('keydown', e => {
    if (document.activeElement?.id === 'chat-input') {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            if (chatStreaming) {
                if (chatAbortController) chatAbortController.abort();
            } else {
                sendChat();
            }
        }
    }
});

document.addEventListener('input', e => {
    if (e.target.id === 'chat-input') autoResizeInput(e.target);
});

// ─── Init ───────────────────────────────────────────────

document.addEventListener('DOMContentLoaded', () => {
    loadChatModels();
});
