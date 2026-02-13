"""Aho-Corasick multi-pattern matching and regex automata.

Mirrors libdiscovery.dylib - aho_corasick and regex_automata modules.
"""
from __future__ import annotations
import logging
import re
from typing import Iterator

logger = logging.getLogger(__name__)

try:
    import ahocorasick
    AC_AVAILABLE = True
except ImportError:
    AC_AVAILABLE = False


class AhoCorasickMatcher:
    """Multi-pattern string matching using Aho-Corasick automaton.

    Efficient for searching many patterns simultaneously in text.
    O(n + m + z) where n=text length, m=total pattern length, z=matches.
    """

    def __init__(self):
        self.available = AC_AVAILABLE
        self._automaton = None
        self._patterns: dict[str, dict] = {}

    def add_patterns(self, patterns: dict[str, str | dict]):
        """Add patterns to the automaton.

        Args:
            patterns: {pattern_string: label_or_metadata}
        """
        if not self.available:
            return
        self._automaton = ahocorasick.Automaton()
        for pattern, meta in patterns.items():
            if isinstance(meta, str):
                meta = {"label": meta}
            self._patterns[pattern] = meta
            self._automaton.add_word(pattern, (pattern, meta))
        self._automaton.make_automaton()

    def search(self, text: str) -> list[dict]:
        """Search text for all patterns.

        Returns list of {position, pattern, label, ...metadata}
        """
        if not self._automaton:
            return []
        results = []
        for end_pos, (pattern, meta) in self._automaton.iter(text):
            start_pos = end_pos - len(pattern) + 1
            results.append({
                "start": start_pos,
                "end": end_pos + 1,
                "pattern": pattern,
                **meta,
            })
        return results

    def search_with_context(self, text: str, context_chars: int = 30) -> list[dict]:
        """Search with surrounding context."""
        matches = self.search(text)
        for m in matches:
            start = max(0, m["start"] - context_chars)
            end = min(len(text), m["end"] + context_chars)
            m["context"] = text[start:end]
            m["line"] = text.count("\n", 0, m["start"]) + 1
        return matches

    @property
    def pattern_count(self) -> int:
        return len(self._patterns)


class CodePatternDetector:
    """Detect common code patterns using Aho-Corasick + regex.

    Pre-built pattern sets for security issues, anti-patterns, etc.
    """

    def __init__(self):
        self._matchers: dict[str, AhoCorasickMatcher] = {}
        self._regex_patterns: dict[str, list[tuple[str, re.Pattern]]] = {}
        self._init_builtin_patterns()

    def _init_builtin_patterns(self):
        if not AC_AVAILABLE:
            return

        # Security patterns
        security = AhoCorasickMatcher()
        security.add_patterns({
            "eval(": {"label": "eval_usage", "severity": "high", "category": "security"},
            "exec(": {"label": "exec_usage", "severity": "high", "category": "security"},
            "os.system(": {"label": "os_system", "severity": "high", "category": "security"},
            "subprocess.call(": {"label": "subprocess_call", "severity": "medium", "category": "security"},
            "pickle.loads(": {"label": "pickle_loads", "severity": "high", "category": "security"},
            "__import__(": {"label": "dynamic_import", "severity": "medium", "category": "security"},
            "password": {"label": "password_literal", "severity": "medium", "category": "security"},
            "secret": {"label": "secret_literal", "severity": "medium", "category": "security"},
            "api_key": {"label": "api_key_literal", "severity": "medium", "category": "security"},
            "SELECT * FROM": {"label": "sql_select_star", "severity": "low", "category": "quality"},
            "TODO": {"label": "todo", "severity": "info", "category": "quality"},
            "FIXME": {"label": "fixme", "severity": "info", "category": "quality"},
            "HACK": {"label": "hack", "severity": "info", "category": "quality"},
        })
        self._matchers["security"] = security

        # Complexity patterns
        complexity = AhoCorasickMatcher()
        complexity.add_patterns({
            "if ": {"label": "conditional", "category": "complexity"},
            "elif ": {"label": "conditional", "category": "complexity"},
            "else:": {"label": "conditional", "category": "complexity"},
            "for ": {"label": "loop", "category": "complexity"},
            "while ": {"label": "loop", "category": "complexity"},
            "try:": {"label": "exception", "category": "complexity"},
            "except": {"label": "exception", "category": "complexity"},
            "lambda ": {"label": "lambda", "category": "complexity"},
        })
        self._matchers["complexity"] = complexity

        # Regex patterns for more complex matching
        self._regex_patterns["security"] = [
            ("hardcoded_ip", re.compile(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b')),
            ("long_string", re.compile(r'["\'][A-Za-z0-9+/=]{40,}["\']')),
            ("sql_injection", re.compile(r'f["\'].*(?:SELECT|INSERT|UPDATE|DELETE).*\{', re.IGNORECASE)),
        ]

    def detect(self, code: str, categories: list[str] | None = None) -> list[dict]:
        """Run pattern detection on code.

        Args:
            code: Source code to analyze
            categories: Which pattern categories to check (default: all)
        """
        results = []
        cats = categories or list(self._matchers.keys())

        for cat in cats:
            matcher = self._matchers.get(cat)
            if matcher:
                matches = matcher.search_with_context(code)
                results.extend(matches)

            regex_pats = self._regex_patterns.get(cat, [])
            for label, pattern in regex_pats:
                for match in pattern.finditer(code):
                    line = code.count("\n", 0, match.start()) + 1
                    results.append({
                        "start": match.start(),
                        "end": match.end(),
                        "pattern": match.group(),
                        "label": label,
                        "category": cat,
                        "line": line,
                    })

        # Sort by position
        results.sort(key=lambda x: x.get("start", 0))
        return results

    def detect_summary(self, code: str) -> dict:
        """Get a summary of detected patterns."""
        matches = self.detect(code)
        by_category: dict[str, int] = {}
        by_severity: dict[str, int] = {}
        for m in matches:
            cat = m.get("category", "unknown")
            sev = m.get("severity", "info")
            by_category[cat] = by_category.get(cat, 0) + 1
            by_severity[sev] = by_severity.get(sev, 0) + 1
        return {
            "total_matches": len(matches),
            "by_category": by_category,
            "by_severity": by_severity,
            "matches": matches[:50],  # limit output
        }

    def get_status(self) -> dict:
        return {
            "available": AC_AVAILABLE,
            "matchers": list(self._matchers.keys()),
            "total_patterns": sum(m.pattern_count for m in self._matchers.values()),
        }
