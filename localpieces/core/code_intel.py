"""Code intelligence - language detection, AST extraction, complexity analysis."""
from __future__ import annotations
import ast
import re
import logging
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)

# Language detection heuristics
LANGUAGE_PATTERNS = {
    "python": [
        (r"^(import |from \w+ import |def |class |if __name__)", 0.8),
        (r"(print\(|\.append\(|\.items\(\)|lambda )", 0.5),
        (r"(elif |except |raise |yield |async def )", 0.9),
    ],
    "javascript": [
        (r"(const |let |var |=>|function\s)", 0.7),
        (r"(console\.log|document\.|require\(|module\.exports)", 0.8),
        (r"(async |await |Promise|\.then\()", 0.6),
    ],
    "typescript": [
        (r"(interface |type |:\s*(string|number|boolean|any)\b)", 0.8),
        (r"(import .+ from ['\"]|export (default |const |function ))", 0.6),
        (r"<[A-Z]\w+>", 0.4),
    ],
    "java": [
        (r"(public |private |protected |static |void |class )", 0.7),
        (r"(System\.out|@Override|@Autowired|throws )", 0.8),
        (r"(new \w+\(|\.stream\(\)|\.collect\()", 0.5),
    ],
    "go": [
        (r"(func |package |import \(|:= |go |chan |defer )", 0.8),
        (r"(fmt\.|log\.|err != nil|interface\{\})", 0.7),
    ],
    "rust": [
        (r"(fn |let mut |impl |pub |use |mod |match )", 0.8),
        (r"(Vec<|Option<|Result<|&str|&self|println!)", 0.7),
    ],
    "c": [
        (r"(#include|int main|printf\(|malloc\(|sizeof\()", 0.8),
        (r"(\*\w+|->|struct \w+ \{)", 0.6),
    ],
    "cpp": [
        (r"(#include <|std::|cout|cin|nullptr|template<)", 0.8),
        (r"(class \w+\s*:|virtual |override |unique_ptr)", 0.7),
    ],
    "html": [
        (r"(<html|<div|<span|<body|<head|<!DOCTYPE)", 0.9),
        (r"(<script|<style|<link|<meta|<form)", 0.7),
    ],
    "css": [
        (r"(\{[^}]*:\s*[^}]+\}|@media|@keyframes)", 0.7),
        (r"(display:\s*|margin:\s*|padding:\s*|color:\s*)", 0.6),
    ],
    "sql": [
        (r"(SELECT |INSERT |UPDATE |DELETE |CREATE TABLE|ALTER TABLE)", 0.9),
        (r"(WHERE |JOIN |GROUP BY|ORDER BY|HAVING )", 0.7),
    ],
    "bash": [
        (r"(#!/bin/(ba)?sh|echo |export |if \[|fi$|done$)", 0.8),
        (r"(\$\{|\$\(|&&|\|\||grep |awk |sed )", 0.6),
    ],
    "swift": [
        (r"(func |var |let |guard |import (Foundation|UIKit|SwiftUI))", 0.8),
        (r"(@objc|@IBAction|protocol |extension )", 0.7),
    ],
    "ruby": [
        (r"(def |end$|require ['\"]|class \w+ < )", 0.8),
        (r"(puts |\.each |do \||\|$|attr_accessor)", 0.7),
    ],
    "json": [
        (r'^\s*[\{\[]', 0.5),
        (r'"[\w]+":\s*', 0.6),
    ],
    "yaml": [
        (r"^\w+:\s*$", 0.5),
        (r"(^\s*-\s+\w|^\s+\w+:\s)", 0.6),
    ],
    "markdown": [
        (r"(^#{1,6} |^\*\*|^\- \[|```)", 0.7),
    ],
}

EXT_MAP = {
    ".py": "python", ".js": "javascript", ".ts": "typescript", ".jsx": "javascript",
    ".tsx": "typescript", ".java": "java", ".go": "go", ".rs": "rust",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".hpp": "cpp", ".cc": "cpp",
    ".html": "html", ".htm": "html", ".css": "css", ".scss": "css",
    ".sql": "sql", ".sh": "bash", ".bash": "bash", ".zsh": "bash",
    ".swift": "swift", ".rb": "ruby", ".json": "json", ".yaml": "yaml",
    ".yml": "yaml", ".md": "markdown", ".txt": "plain_text",
}

# Regex patterns for extracting functions in non-Python languages
GENERIC_FUNCTION_PATTERNS = {
    "javascript": r'(?:function\s+(\w+)|(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?(?:function|\([^)]*\)\s*=>))',
    "typescript": r'(?:function\s+(\w+)|(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s+)?(?:function|\([^)]*\)\s*=>))',
    "java": r'(?:public|private|protected|static|\s)+[\w<>\[\]]+\s+(\w+)\s*\([^)]*\)\s*(?:throws\s+[\w,\s]+)?\s*\{',
    "go": r'func\s+(?:\(\w+\s+\*?\w+\)\s+)?(\w+)\s*\(',
    "rust": r'(?:pub\s+)?fn\s+(\w+)',
    "c": r'(?:\w+[\s*]+)+(\w+)\s*\([^)]*\)\s*\{',
    "cpp": r'(?:\w+[\s*]+)+(\w+)\s*\([^)]*\)\s*(?:const\s*)?\{',
    "swift": r'func\s+(\w+)',
    "ruby": r'def\s+(\w+)',
}


@dataclass
class ExtractedSnippet:
    """A code snippet extracted via AST or regex."""
    name: str
    content: str
    language: str
    start_line: int
    end_line: int
    node_type: str  # "function", "class", "method", "async_function"
    dependencies: list
    complexity: dict


class CodeIntelligence:
    """Language detection, AST extraction, and code analysis."""

    def detect_language(self, text: str, filename: str = "") -> str:
        """Detect programming language from content and optional filename."""
        if filename:
            for ext, lang in EXT_MAP.items():
                if filename.endswith(ext):
                    return lang

        scores: dict[str, float] = {}
        for lang, patterns in LANGUAGE_PATTERNS.items():
            score = 0.0
            for pattern, weight in patterns:
                if re.search(pattern, text, re.MULTILINE):
                    score += weight
            if score > 0:
                scores[lang] = score

        if not scores:
            return "plain_text"
        return max(scores, key=scores.get)

    def detect_asset_type(self, content: str, language: str) -> str:
        """Infer asset type from content and language."""
        if language in ("html", "css", "markdown"):
            return "document"
        if language in ("json", "yaml"):
            return "text"
        if language == "sql":
            return "snippet"
        if language == "plain_text":
            return "text"
        return "code"

    def extract_snippets(self, code: str, language: str = "python") -> list[dict]:
        """Extract code snippets (functions, classes) from source code."""
        if language == "python":
            return self._extract_python_snippets(code)
        return self._extract_generic_snippets(code, language)

    def _extract_python_snippets(self, code: str) -> list[dict]:
        """Extract functions and classes from Python code using AST."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return []

        lines = code.split('\n')
        snippets = []

        for node in ast.iter_child_nodes(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                start = node.lineno
                end = self._get_end_line(node)
                content = '\n'.join(lines[start - 1:end])
                deps = self._extract_python_deps(content)
                complexity = self.analyze_complexity(content, "python")
                node_type = "class" if isinstance(node, ast.ClassDef) else \
                    "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function"

                snippets.append(asdict(ExtractedSnippet(
                    name=node.name,
                    content=content,
                    language="python",
                    start_line=start,
                    end_line=end,
                    node_type=node_type,
                    dependencies=deps,
                    complexity=complexity,
                )))

                # Extract methods from classes
                if isinstance(node, ast.ClassDef):
                    for child in ast.iter_child_nodes(node):
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            m_start = child.lineno
                            m_end = self._get_end_line(child)
                            m_content = '\n'.join(lines[m_start - 1:m_end])
                            m_type = "async_function" if isinstance(child, ast.AsyncFunctionDef) else "method"
                            snippets.append(asdict(ExtractedSnippet(
                                name=f"{node.name}.{child.name}",
                                content=m_content,
                                language="python",
                                start_line=m_start,
                                end_line=m_end,
                                node_type=m_type,
                                dependencies=self._extract_python_deps(m_content),
                                complexity=self.analyze_complexity(m_content, "python"),
                            )))

        return snippets

    def _extract_generic_snippets(self, code: str, language: str) -> list[dict]:
        """Extract functions from non-Python code using regex."""
        pattern = GENERIC_FUNCTION_PATTERNS.get(language)
        if not pattern:
            return []

        snippets = []
        for match in re.finditer(pattern, code, re.MULTILINE):
            # Get the function name from whichever group matched
            name = next((g for g in match.groups() if g), "unknown")
            start_pos = match.start()
            start_line = code.count('\n', 0, start_pos) + 1

            # Try to find the matching closing brace
            brace_pos = code.find('{', match.end())
            if brace_pos >= 0:
                end_pos = self._find_matching_brace(code, brace_pos)
                end_line = code.count('\n', 0, end_pos) + 1
                content = code[start_pos:end_pos + 1]
            else:
                # For languages without braces (Ruby)
                end_line = start_line + 5
                lines = code.split('\n')
                content = '\n'.join(lines[start_line - 1:min(end_line, len(lines))])

            complexity = self.analyze_complexity(content, language)
            snippets.append(asdict(ExtractedSnippet(
                name=name,
                content=content,
                language=language,
                start_line=start_line,
                end_line=end_line,
                node_type="function",
                dependencies=[],
                complexity=complexity,
            )))

        return snippets

    def _find_matching_brace(self, code: str, start: int) -> int:
        """Find the position of the matching closing brace."""
        depth = 0
        for i in range(start, len(code)):
            if code[i] == '{':
                depth += 1
            elif code[i] == '}':
                depth -= 1
                if depth == 0:
                    return i
        return len(code) - 1

    def _get_end_line(self, node: ast.AST) -> int:
        """Get the ending line of an AST node."""
        if hasattr(node, 'end_lineno') and node.end_lineno:
            return node.end_lineno
        max_line = node.lineno
        for child in ast.walk(node):
            if hasattr(child, 'lineno') and child.lineno > max_line:
                max_line = child.lineno
        return max_line

    def _extract_python_deps(self, code: str) -> list[str]:
        """Extract import dependencies from Python code."""
        deps = []
        try:
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        deps.append(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    for alias in node.names:
                        deps.append(f"{module}.{alias.name}")
        except SyntaxError:
            # Fallback: regex
            for m in re.finditer(r'^(?:from\s+(\S+)\s+)?import\s+(.+)', code, re.MULTILINE):
                if m.group(1):
                    deps.append(m.group(1))
                else:
                    deps.extend(n.strip().split(' as ')[0] for n in m.group(2).split(','))
        return deps

    def find_variables(self, code: str, language: str = "python") -> list[str]:
        """Find variable names in code."""
        if language == "python":
            try:
                tree = ast.parse(code)
                variables = set()
                for node in ast.walk(tree):
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                        variables.add(node.id)
                    elif isinstance(node, ast.arg):
                        variables.add(node.arg)
                return sorted(variables)
            except SyntaxError:
                pass
        # Fallback: regex
        matches = re.findall(r'\b([a-zA-Z_][a-zA-Z0-9_]*)\s*=', code)
        return sorted(set(matches))

    def analyze_complexity(self, code: str, language: str = "python") -> dict:
        """Analyze code complexity: loops, conditionals, logical lines, score."""
        lines = code.split('\n')
        code_lines = [l for l in lines if l.strip() and not l.strip().startswith(('#', '//', '/*', '*'))]
        logical_lines = len(code_lines)
        loops = 0
        conditionals = 0
        functions = 0
        classes = 0

        for line in code_lines:
            stripped = line.strip().lower()
            # Loops
            if re.match(r'(for |while |\.foreach|\.map\(|\.filter\()', stripped):
                loops += 1
            # Conditionals
            if re.match(r'(if |elif |else:|else if|switch |case )', stripped):
                conditionals += 1
            # Functions
            if re.match(r'(def |function |fn |func |async def )', stripped):
                functions += 1
            # Classes
            if re.match(r'(class )', stripped):
                classes += 1

        score = logical_lines + loops * 2 + conditionals + functions
        return {
            "logical_lines": logical_lines,
            "loops": loops,
            "conditionals": conditionals,
            "functions": functions,
            "classes": classes,
            "complexity_score": score,
        }

    def extract_metadata(self, text: str, language: str) -> dict:
        """Extract metadata from code."""
        complexity = self.analyze_complexity(text, language)
        deps = self._extract_python_deps(text) if language == "python" else []
        variables = self.find_variables(text, language)
        return {
            "line_count": len(text.split("\n")),
            "char_count": len(text),
            "language": language,
            "complexity": complexity,
            "dependencies": deps,
            "variables": variables,
        }
