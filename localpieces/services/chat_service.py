"""Chat service - ONE interface for everything. Sees what you do, remembers everything.

The chat is context-aware:
- Knows what app you're using right now (focus monitor)
- Knows what you recently copied (clipboard history)
- Knows what's on your screen (screen monitor)
- Remembers facts about you across sessions (persistent memories in SQLite)
- Stores all conversation history in SQLite (survives restarts)

Tool auto-detection:
- Save code → creates asset through full pipeline
- Search → FAISS+FLANN semantic search
- Analyze → tree-sitter + pattern matcher
- Security scan → Aho-Corasick patterns
- List/browse → shows assets
- Delete → removes asset
- System → health/stats
- Explain → analyzes specific snippet
- General → answers from knowledge + RAG context
"""
from __future__ import annotations
import json
import logging
import re
import time
import urllib.request
from datetime import datetime, timezone
from typing import Generator
from localpieces.services.search_service import SearchService
from localpieces.db.engine import SQLiteEngine

logger = logging.getLogger(__name__)

LMSTUDIO_URL = "http://127.0.0.1:1234/v1/chat/completions"
LMSTUDIO_MODELS_URL = "http://127.0.0.1:1234/v1/models"
DEFAULT_MODEL = "qwen/qwen3-vl-30b"

SYSTEM_PROMPT = """You are LocalPieces AI — a local code assistant that sees what the user is doing and remembers everything.

You have full access to the user's snippet collection, clipboard, screen, and activity context. The system has already executed any relevant tools based on the user's request. Tool results are shown below when applicable.

Your capabilities:
- Search, explain, review, and improve code from the collection
- Save new snippets the user shares
- Analyze code complexity, security issues, and dependencies
- Write new code, debug, and refactor
- Show system status and statistics
- See what the user is currently working on (active app, window)
- Remember facts about the user across sessions

Guidelines:
- Be concise and practical
- Use markdown: **bold**, `code`, ```code blocks```
- Reference snippet titles when discussing them
- If tool results are provided, summarize and discuss them naturally
- Use the activity context to be proactively helpful
- When you learn something important about the user (name, preferences, projects, habits), include it in your response naturally
- Think step by step for complex questions"""

MEMORY_EXTRACT_PROMPT = """Extract key facts about the user from this conversation that are worth remembering long-term. Only extract genuinely useful facts like:
- User's name, role, preferences
- Projects they're working on
- Languages/tools they prefer
- Habits or workflow patterns
- Important decisions they made

Return a JSON array of objects with "key" and "value" fields. The key should be a short identifier (e.g. "name", "preferred_language", "current_project").
If there are no new facts worth remembering, return an empty array: []
Only return the JSON array, nothing else."""


def _detect_code_block(text: str) -> tuple[str, str]:
    m = re.search(r'```(\w*)\n([\s\S]+?)```', text)
    if m:
        return m.group(2).strip(), m.group(1) or ""
    return "", ""


def _detect_intent(message: str) -> list[str]:
    msg = message.lower().strip()
    intents = []

    save_words = ["save", "store", "add", "keep", "remember this code", "speicher"]
    if any(w in msg for w in save_words) and ("code" in msg or "snippet" in msg or "this" in msg or "```" in message):
        intents.append("save")

    if "```" in message and "save" not in msg:
        intents.append("analyze")

    if any(w in msg for w in ["security", "vulnerab", "scan", "safe", "unsafe", "exploit", "injection", "xss"]):
        intents.append("security")

    search_words = ["find", "search", "look for", "show me", "where", "which", "what snippet", "suche", "finde"]
    if any(w in msg for w in search_words):
        intents.append("search")

    list_words = ["list", "all snippet", "all asset", "browse", "show all", "what do i have", "how many"]
    if any(w in msg for w in list_words):
        intents.append("list")

    if any(w in msg for w in ["delete", "remove", "drop", "löschen"]):
        intents.append("delete")

    if any(w in msg for w in ["status", "health", "system", "stats", "cpu", "memory", "how is"]):
        intents.append("status")

    if any(w in msg for w in ["explain", "what does", "how does", "what is this", "erklär"]):
        intents.append("explain")

    # What am I doing / what's on screen
    if any(w in msg for w in ["what am i", "what's on", "whats on", "my screen", "see my", "what do you see"]):
        intents.append("screen")

    if not intents:
        intents.append("search")

    return intents


class ChatService:
    """One chat interface that sees everything and remembers everything."""

    def __init__(self, search_service: SearchService, engine: SQLiteEngine):
        self.search = search_service
        self.engine = engine
        self.default_model = DEFAULT_MODEL

        # Wired by main.py
        self.event_bus = None
        self.profiler = None
        self.tree_sitter = None
        self.pattern_matcher = None
        self.asset_service = None
        self.focus_monitor = None
        self.clipboard_monitor = None
        self.screen_monitor = None
        self.clipboard_service = None

        # In-memory cache (loaded from DB)
        self._conversations: dict[str, list[dict]] = {}
        self._memories: dict[str, str] = {}
        self._load_memories()

    # ─── Persistent Memory ───────────────────────────────

    def _load_memories(self):
        """Load all memories from SQLite into cache."""
        try:
            rows = self.engine.fetchall("SELECT key, value FROM chat_memories ORDER BY updated_at DESC")
            self._memories = {row["key"]: row["value"] for row in rows}
            if self._memories:
                logger.info(f"Loaded {len(self._memories)} memories")
        except Exception as e:
            logger.warning(f"Could not load memories: {e}")

    def _save_memory(self, key: str, value: str, source: str = "chat"):
        """Save or update a memory."""
        now = datetime.now(timezone.utc).isoformat()
        try:
            self.engine.execute(
                "INSERT INTO chat_memories (key, value, source, created_at, updated_at) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
                (key, value, source, now, now),
            )
            self.engine.commit()
            self._memories[key] = value
        except Exception as e:
            logger.error(f"Failed to save memory '{key}': {e}")

    def _extract_memories(self, user_msg: str, assistant_msg: str):
        """Ask LLM to extract memorable facts from the conversation."""
        try:
            payload = json.dumps({
                "model": self.default_model,
                "messages": [
                    {"role": "system", "content": MEMORY_EXTRACT_PROMPT},
                    {"role": "user", "content": f"User said: {user_msg}\n\nAssistant said: {assistant_msg[:500]}"},
                ],
                "max_tokens": 300,
                "temperature": 0.3,
                "stream": False,
            }).encode()

            req = urllib.request.Request(LMSTUDIO_URL, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read())

            text = data["choices"][0]["message"]["content"].strip()
            # Parse JSON from response (handle markdown wrapping)
            if "```" in text:
                m = re.search(r'```(?:json)?\s*([\s\S]*?)```', text)
                if m:
                    text = m.group(1).strip()

            facts = json.loads(text)
            if isinstance(facts, list):
                for fact in facts:
                    if isinstance(fact, dict) and "key" in fact and "value" in fact:
                        self._save_memory(fact["key"], fact["value"])
                        logger.info(f"Memory saved: {fact['key']} = {fact['value']}")
        except Exception as e:
            logger.debug(f"Memory extraction skipped: {e}")

    def get_memories(self) -> dict[str, str]:
        return dict(self._memories)

    # ─── Persistent Chat History ─────────────────────────

    def _save_message(self, session_id: str, role: str, content: str):
        """Save a chat message to SQLite."""
        try:
            self.engine.execute(
                "INSERT INTO chat_messages (session_id, role, content) VALUES (?, ?, ?)",
                (session_id, role, content),
            )
            self.engine.commit()
        except Exception as e:
            logger.error(f"Failed to save message: {e}")

    def _load_session(self, session_id: str) -> list[dict]:
        """Load conversation history from DB."""
        if session_id in self._conversations:
            return self._conversations[session_id]
        try:
            rows = self.engine.fetchall(
                "SELECT role, content FROM chat_messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            )
            msgs = [{"role": row["role"], "content": row["content"]} for row in rows]
            self._conversations[session_id] = msgs
            return msgs
        except Exception:
            return []

    def _get_recent_sessions(self, limit: int = 5) -> list[dict]:
        """Get recent session summaries for context."""
        try:
            rows = self.engine.fetchall(
                "SELECT session_id, COUNT(*) as msg_count, MAX(created_at) as last_msg "
                "FROM chat_messages GROUP BY session_id ORDER BY last_msg DESC LIMIT ?",
                (limit,),
            )
            return [{"session_id": row["session_id"], "msg_count": row["msg_count"], "last_msg": row["last_msg"]} for row in rows]
        except Exception:
            return []

    # ─── Real-time Activity Context ──────────────────────

    def _get_activity_context(self) -> str:
        """Build real-time context from all monitors."""
        parts = []

        # Current focus (what app/window is active)
        if self.focus_monitor:
            app = self.focus_monitor.current_app
            window = self.focus_monitor.current_window
            if app:
                parts.append(f"Currently active: {app}" + (f" — {window}" if window else ""))
            top_apps = self.focus_monitor.get_top_apps(3)
            if top_apps:
                app_list = ", ".join(f"{a['app']} ({a['total_minutes']}min)" for a in top_apps)
                parts.append(f"Top apps this session: {app_list}")

        # Recent clipboard (last 3 items)
        if self.clipboard_service:
            try:
                history = self.clipboard_service.get_history(limit=3)
                if history:
                    clips = []
                    for h in history:
                        preview = h.get("content", "")[:80].replace("\n", " ")
                        source = h.get("source_app", "")
                        clips.append(f"[{source}] {preview}")
                    parts.append("Recent clipboard:\n" + "\n".join(clips))
            except Exception:
                pass

        # Latest screen analysis
        if self.screen_monitor and self.screen_monitor.last_analysis:
            desc = self.screen_monitor.last_analysis.get("description", "")
            if desc:
                ts = self.screen_monitor.last_analysis.get("timestamp", "")
                parts.append(f"Screen ({ts}): {desc[:200]}")

        if not parts:
            return ""

        return "\n\n---\nActivity context (what the user is doing right now):\n" + "\n".join(parts)

    def _get_memory_context(self) -> str:
        """Build context from persistent memories."""
        if not self._memories:
            return ""
        mem_lines = [f"- {k}: {v}" for k, v in self._memories.items()]
        return "\n\n---\nWhat I remember about you:\n" + "\n".join(mem_lines)

    # ─── Models ──────────────────────────────────────────

    def _get_models(self) -> list[dict]:
        try:
            req = urllib.request.Request(LMSTUDIO_MODELS_URL, method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read())
            return [{"id": m["id"], "object": m.get("object", "model")} for m in data.get("data", [])]
        except Exception:
            return []

    # ─── Tool execution ──────────────────────────────────

    def _run_tools(self, message: str, intents: list[str]) -> tuple[str, list[dict]]:
        context_parts = []
        tool_results = []
        code_block, code_lang = _detect_code_block(message)

        for intent in intents:
            try:
                if intent == "save" and code_block:
                    result = self._tool_save(code_block, code_lang, message)
                    tool_results.append(result)
                    context_parts.append(f"[TOOL: Saved snippet]\n{json.dumps(result, indent=2)}")

                elif intent == "analyze" and code_block:
                    result = self._tool_analyze(code_block, code_lang)
                    tool_results.append(result)
                    context_parts.append(f"[TOOL: Code analysis]\n{json.dumps(result, indent=2)}")

                elif intent == "security":
                    code = code_block or self._get_last_code(message)
                    if code:
                        result = self._tool_security(code)
                        tool_results.append(result)
                        context_parts.append(f"[TOOL: Security scan]\n{json.dumps(result, indent=2)}")

                elif intent == "search":
                    results = self._tool_search(message)
                    if results:
                        tool_results.append({"tool": "search", "results": results})
                        for r in results:
                            context_parts.append(
                                f"### [{r['language']}] {r['title']} ({r['score']:.0%} match)\n"
                                f"```{r['language']}\n{r['content'][:600]}\n```"
                            )

                elif intent == "list":
                    result = self._tool_list()
                    tool_results.append(result)
                    context_parts.append(f"[TOOL: Asset list]\n{json.dumps(result, indent=2)}")

                elif intent == "delete":
                    result = self._tool_delete(message)
                    if result:
                        tool_results.append(result)
                        context_parts.append(f"[TOOL: Delete]\n{json.dumps(result, indent=2)}")

                elif intent == "status":
                    result = self._tool_status()
                    tool_results.append(result)
                    context_parts.append(f"[TOOL: System status]\n{json.dumps(result, indent=2)}")

                elif intent == "explain":
                    results = self._tool_search(message, top_k=1)
                    if results:
                        snippet = results[0]
                        tool_results.append({"tool": "explain", "snippet": snippet})
                        context_parts.append(
                            f"[TOOL: Explaining snippet]\n"
                            f"### {snippet['title']} ({snippet['language']})\n"
                            f"```{snippet['language']}\n{snippet['content']}\n```"
                        )

                elif intent == "screen":
                    result = self._tool_screen()
                    if result:
                        tool_results.append(result)
                        context_parts.append(f"[TOOL: Screen context]\n{json.dumps(result, indent=2)}")

            except Exception as e:
                logger.error(f"Tool {intent} failed: {e}")
                tool_results.append({"tool": intent, "error": str(e)})

        context_text = ""
        if context_parts:
            context_text = "\n\n---\nTool results:\n\n" + "\n\n".join(context_parts)

        return context_text, tool_results

    def _tool_save(self, code: str, language: str, message: str) -> dict:
        if not self.asset_service:
            return {"tool": "save", "error": "Asset service not available"}
        title_match = re.search(r'(?:as|title|called|named)\s+["\']?([^"\']+)["\']?', message, re.I)
        title = title_match.group(1).strip() if title_match else code.split('\n')[0][:60]
        asset = self.asset_service.create_asset(content=code, title=title, language=language, tags=["from-chat"])
        return {
            "tool": "save", "id": asset["id"], "title": asset["title"],
            "language": asset["language"],
            "definitions": asset.get("definition_count", 0),
            "security_issues": len(asset.get("security_issues") or []),
        }

    def _tool_analyze(self, code: str, language: str) -> dict:
        result = {"tool": "analyze", "language": language}
        if self.tree_sitter and self.tree_sitter.available:
            defs = self.tree_sitter.extract_definitions(code, language)
            imports = self.tree_sitter.extract_imports(code, language)
            result["definitions"] = [{"name": d["name"], "type": d["type"], "line": d["start_line"]} for d in defs]
            result["imports"] = imports
        if self.pattern_matcher:
            matches = self.pattern_matcher.detect(code)
            result["patterns"] = len(matches)
            security = [m for m in matches if m.get("category") == "security"]
            result["security_issues"] = [{"label": m["label"], "severity": m.get("severity"), "line": m.get("line")} for m in security]
        from localpieces.core.code_intel import CodeIntelligence
        ci = CodeIntelligence()
        if not language:
            language = ci.detect_language(code)
            result["language"] = language
        complexity = ci.analyze_complexity(code, language)
        result["complexity"] = complexity.get("complexity_score", 0)
        return result

    def _tool_security(self, code: str) -> dict:
        result = {"tool": "security", "issues": []}
        if self.pattern_matcher:
            matches = self.pattern_matcher.detect(code, categories=["security"])
            result["issues"] = [{"label": m["label"], "severity": m.get("severity"), "pattern": m.get("pattern"), "line": m.get("line")} for m in matches]
            result["total"] = len(matches)
            result["high"] = sum(1 for m in matches if m.get("severity") == "high")
            result["medium"] = sum(1 for m in matches if m.get("severity") == "medium")
        return result

    def _tool_search(self, query: str, top_k: int = 5) -> list[dict]:
        try:
            results = self.search.search(query, top_k=top_k, threshold=0.3)
            return [{
                "id": r["id"], "title": r["title"],
                "language": r.get("language", ""), "content": r["content"],
                "score": round(r.get("score", 0), 3),
                "definitions": r.get("definition_names") or [],
            } for r in results]
        except Exception:
            return []

    def _tool_list(self) -> dict:
        if not self.asset_service:
            return {"tool": "list", "error": "Asset service not available"}
        assets = self.asset_service.list_assets(limit=50)
        by_lang = {}
        for a in assets:
            lang = a.get("language", "unknown")
            by_lang[lang] = by_lang.get(lang, 0) + 1
        return {
            "tool": "list", "total": len(assets), "by_language": by_lang,
            "assets": [{"id": a["id"], "title": a["title"], "language": a.get("language", ""), "created": a.get("created_at", "")} for a in assets],
        }

    def _tool_delete(self, message: str) -> dict | None:
        if not self.asset_service:
            return {"tool": "delete", "error": "Asset service not available"}
        id_match = re.search(r'([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})', message)
        if id_match:
            aid = id_match.group(1)
            success = self.asset_service.delete_asset(aid)
            return {"tool": "delete", "id": aid, "deleted": success}
        title_match = re.search(r'(?:delete|remove)\s+["\']?(.+?)["\']?\s*$', message, re.I)
        if title_match:
            query = title_match.group(1).strip()
            results = self._tool_search(query, top_k=1)
            if results:
                return {"tool": "delete", "match": results[0]["title"], "id": results[0]["id"],
                        "confirm_needed": True, "message": f"Found '{results[0]['title']}'. Say 'yes delete' to confirm."}
        return None

    def _tool_status(self) -> dict:
        result = {"tool": "status"}
        if self.asset_service:
            stats = self.asset_service.get_stats()
            result["assets"] = stats.get("total_assets", 0)
            result["vectors"] = stats.get("total_vectors", 0)
            result["by_type"] = stats.get("by_type", {})
        if self.profiler:
            report = self.profiler.get_report()
            result["profiler"] = {k: {"avg_ms": v["avg_ms"], "count": v["count"]} for k, v in report.items()}
        if self.event_bus:
            result["events"] = self.event_bus.get_event_counts()
        result["memories"] = len(self._memories)
        return result

    def _tool_screen(self) -> dict | None:
        """Capture and analyze current screen."""
        if not self.screen_monitor:
            return {"tool": "screen", "error": "Screen monitor not available"}
        try:
            result = self.screen_monitor.capture_and_analyze()
            return {
                "tool": "screen",
                "description": result.get("description", ""),
                "timestamp": result.get("timestamp", ""),
            }
        except Exception as e:
            return {"tool": "screen", "error": str(e)}

    def _get_last_code(self, message: str) -> str:
        code_block, _ = _detect_code_block(message)
        return code_block

    # ─── Message building ────────────────────────────────

    def _build_messages(self, session_id: str, message: str, tool_context: str) -> list[dict]:
        system = SYSTEM_PROMPT

        # Add memories
        system += self._get_memory_context()

        # Add real-time activity
        system += self._get_activity_context()

        # Add tool results
        if tool_context:
            system += tool_context

        messages = [{"role": "system", "content": system}]

        # Load history (from DB or cache)
        history = self._load_session(session_id)
        for msg in history[-20:]:
            messages.append({"role": msg["role"], "content": msg["content"]})

        messages.append({"role": "user", "content": message})
        return messages

    # ─── Streaming chat ──────────────────────────────────

    def chat_stream(self, message: str, session_id: str = "default",
                    use_context: bool = True, model: str = "") -> Generator[str, None, None]:
        t0 = time.perf_counter()
        model = model or self.default_model

        # 1. Detect intent and run tools
        tool_context = ""
        tool_results = []
        if use_context:
            intents = _detect_intent(message)
            tool_context, tool_results = self._run_tools(message, intents)

        # 2. Send tool results to UI
        yield f"data: {json.dumps({'type': 'tools', 'results': tool_results})}\n\n"

        # 3. Build messages with all context (memories + activity + tools)
        messages = self._build_messages(session_id, message, tool_context)

        # 4. Stream from LLM
        payload = json.dumps({
            "model": model, "messages": messages,
            "max_tokens": 4096, "temperature": 0.7, "stream": True,
        }).encode()

        full_response = ""
        token_count = 0

        try:
            req = urllib.request.Request(LMSTUDIO_URL, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                buffer = ""
                while True:
                    chunk = resp.read(1024)
                    if not chunk:
                        break
                    buffer += chunk.decode("utf-8", errors="replace")

                    while "\n" in buffer:
                        line, buffer = buffer.split("\n", 1)
                        line = line.strip()
                        if not line or not line.startswith("data: "):
                            continue
                        data_str = line[6:]
                        if data_str == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                            delta = data["choices"][0].get("delta", {})
                            content = delta.get("content", "")
                            finish = data["choices"][0].get("finish_reason")
                            if content:
                                full_response += content
                                token_count += 1
                                yield f"data: {json.dumps({'type': 'token', 'content': content})}\n\n"
                            if finish == "stop":
                                break
                        except (json.JSONDecodeError, KeyError, IndexError):
                            continue

        except Exception as e:
            logger.error(f"Stream failed: {e}")
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

        # 5. Persist to DB + cache
        if full_response:
            self._save_message(session_id, "user", message)
            self._save_message(session_id, "assistant", full_response)
            self._conversations.setdefault(session_id, [])
            self._conversations[session_id].append({"role": "user", "content": message})
            self._conversations[session_id].append({"role": "assistant", "content": full_response})

            # 6. Extract memories in background (non-blocking, best effort)
            try:
                import threading
                threading.Thread(
                    target=self._extract_memories,
                    args=(message, full_response),
                    daemon=True,
                ).start()
            except Exception:
                pass

        elapsed_ms = (time.perf_counter() - t0) * 1000
        tps = round(token_count / (elapsed_ms / 1000), 1) if elapsed_ms > 0 else 0

        yield f"data: {json.dumps({'type': 'done', 'stats': {'output_tokens': token_count, 'tokens_per_second': tps, 'elapsed_ms': round(elapsed_ms)}})}\n\n"

        if self.event_bus:
            self.event_bus.emit("chat_stream", {
                "session_id": session_id, "model": model,
                "tools": [t.get("tool", "") for t in tool_results],
                "output_tokens": token_count, "elapsed_ms": round(elapsed_ms),
            })
        if self.profiler:
            self.profiler.record("chat_stream", elapsed_ms, {"model": model, "tokens": token_count})

    # ─── Non-streaming chat ──────────────────────────────

    def chat(self, message: str, session_id: str = "default",
             use_context: bool = True, model: str = "") -> dict:
        t0 = time.perf_counter()
        model = model or self.default_model

        tool_context = ""
        tool_results = []
        if use_context:
            intents = _detect_intent(message)
            tool_context, tool_results = self._run_tools(message, intents)

        messages = self._build_messages(session_id, message, tool_context)

        payload = json.dumps({
            "model": model, "messages": messages,
            "max_tokens": 4096, "temperature": 0.7, "stream": False,
        }).encode()

        try:
            req = urllib.request.Request(LMSTUDIO_URL, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.loads(resp.read())

            response_text = data["choices"][0]["message"]["content"]
            usage = data.get("usage", {})

            self._save_message(session_id, "user", message)
            self._save_message(session_id, "assistant", response_text)
            self._conversations.setdefault(session_id, [])
            self._conversations[session_id].append({"role": "user", "content": message})
            self._conversations[session_id].append({"role": "assistant", "content": response_text})

            elapsed_ms = (time.perf_counter() - t0) * 1000
            output_tokens = usage.get("completion_tokens", 0)
            tps = round(output_tokens / (elapsed_ms / 1000), 1) if elapsed_ms > 0 else 0

            return {
                "response": response_text, "model": model,
                "session_id": session_id, "tool_results": tool_results,
                "stats": {"input_tokens": usage.get("prompt_tokens", 0), "output_tokens": output_tokens,
                          "tokens_per_second": tps, "elapsed_ms": round(elapsed_ms)},
            }
        except Exception as e:
            return {"response": f"Error: {e}", "model": model, "session_id": session_id,
                    "tool_results": tool_results, "stats": {}}

    # ─── Explain ─────────────────────────────────────────

    def explain_snippet(self, snippet_id: str, session_id: str = "default",
                        model: str = "") -> Generator[str, None, None]:
        snippet = self.search.snippets.get(snippet_id)
        if not snippet:
            yield f"data: {json.dumps({'type': 'error', 'message': 'Snippet not found'})}\n\n"
            return
        message = (
            f"Explain this {snippet['language']} code in detail.\n\n"
            f"**{snippet['title']}**\n```{snippet['language']}\n{snippet['content']}\n```"
        )
        yield from self.chat_stream(message, session_id=session_id, use_context=False, model=model)

    # ─── History / Sessions ──────────────────────────────

    def get_history(self, session_id: str = "default") -> list[dict]:
        return self._load_session(session_id)

    def clear_history(self, session_id: str = "default"):
        try:
            self.engine.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
            self.engine.commit()
        except Exception as e:
            logger.error(f"Failed to clear history: {e}")
        if session_id in self._conversations:
            del self._conversations[session_id]

    def list_sessions(self) -> list[dict]:
        return self._get_recent_sessions(limit=20)

    def get_models(self) -> list[dict]:
        return self._get_models()
