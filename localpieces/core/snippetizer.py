"""Code tiling tokenizer with multiple tokenization strategies.

Includes syntax-aware code tiling and HuggingFace tokenizer integration.
"""
from __future__ import annotations
import ast
import logging
import re
from collections import Counter

logger = logging.getLogger(__name__)

try:
    import tokenizers as hf_tokenizers
    HF_TOKENIZERS_AVAILABLE = True
except ImportError:
    HF_TOKENIZERS_AVAILABLE = False


class CodeTilingTokenizer:
    """Splits code into overlapping tiles for embedding."""

    def __init__(self, max_tokens: int = 256, overlap: int = 64):
        self.max_tokens = max_tokens
        self.overlap = overlap

    def tile(self, text: str) -> list[str]:
        """Split text into overlapping word-based chunks."""
        words = text.split()
        if len(words) <= self.max_tokens:
            return [text]

        tiles = []
        start = 0
        while start < len(words):
            end = start + self.max_tokens
            chunk = " ".join(words[start:end])
            tiles.append(chunk)
            start += self.max_tokens - self.overlap
        return tiles

    def tile_by_lines(self, text: str, max_lines: int = 30, overlap_lines: int = 5) -> list[str]:
        """Split by lines instead of words - better for code."""
        lines = text.split("\n")
        if len(lines) <= max_lines:
            return [text]

        tiles = []
        start = 0
        while start < len(lines):
            end = start + max_lines
            chunk = "\n".join(lines[start:end])
            tiles.append(chunk)
            start += max_lines - overlap_lines
        return tiles


class SimpleTokenizer:
    """Splits on whitespace and punctuation."""
    def tokenize(self, text: str) -> list[str]:
        return [t for t in re.findall(r"\b\w+\b|[^\w\s]", text) if t.strip()]

    def detokenize(self, tokens: list[str]) -> str:
        return " ".join(tokens)


class WordTokenizer:
    """Word-focused tokenizer (alphanumeric sequences)."""
    def tokenize(self, text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text)

    def detokenize(self, tokens: list[str]) -> str:
        return " ".join(tokens)


class SentenceTokenizer:
    """Splits text into sentences."""
    def tokenize(self, text: str) -> list[str]:
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]

    def detokenize(self, tokens: list[str]) -> str:
        return ". ".join(tokens) + "."


class SubwordTokenizer:
    """Basic subword tokenizer using character n-grams."""
    def __init__(self, vocab_size: int = 10000):
        self.vocab_size = vocab_size
        self.vocab: dict[str, int] = {}

    def train(self, texts: list[str]):
        """Build vocabulary from texts."""
        all_chars = set()
        for text in texts:
            all_chars.update(text)
        self.vocab = {char: idx for idx, char in enumerate(sorted(all_chars))}
        self.vocab['<UNK>'] = len(self.vocab)
        self.vocab['<PAD>'] = len(self.vocab)

    def tokenize(self, text: str) -> list[str]:
        return [c if c in self.vocab else '<UNK>' for c in text]

    def detokenize(self, tokens: list[str]) -> str:
        return "".join(t for t in tokens if t != '<UNK>' and t != '<PAD>')


class HFTokenizerWrapper:
    """HuggingFace tokenizers (BPE, Unigram, WordPiece) wrapper."""

    def __init__(self, model_name: str = "bert-base-uncased"):
        self.available = HF_TOKENIZERS_AVAILABLE
        self._tokenizer = None
        self._model_name = model_name
        if self.available:
            try:
                self._tokenizer = hf_tokenizers.Tokenizer.from_pretrained(model_name)
            except Exception as e:
                logger.warning(f"Failed to load HF tokenizer '{model_name}': {e}")
                self.available = False

    def tokenize(self, text: str) -> list[str]:
        if not self._tokenizer:
            return text.split()
        encoded = self._tokenizer.encode(text)
        return encoded.tokens

    def encode(self, text: str) -> list[int]:
        if not self._tokenizer:
            return []
        return self._tokenizer.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        if not self._tokenizer:
            return ""
        return self._tokenizer.decode(ids)

    def detokenize(self, tokens: list[str]) -> str:
        return " ".join(tokens).replace(" ##", "")


# Regex patterns that match the START of a top-level construct per language
_BLOCK_START_PATTERNS = {
    "javascript": re.compile(
        r"^(?:export\s+)?(?:async\s+)?(?:function\s+\w+|(?:const|let|var)\s+\w+\s*=\s*(?:async\s*)?\(|class\s+\w+)",
        re.MULTILINE,
    ),
    "typescript": re.compile(
        r"^(?:export\s+)?(?:async\s+)?(?:function\s+\w+|(?:const|let|var)\s+\w+\s*[=:]|class\s+\w+|interface\s+\w+|type\s+\w+|enum\s+\w+)",
        re.MULTILINE,
    ),
    "java": re.compile(
        r"^(?:\s*)(?:public|private|protected|static|\s)+(?:class|interface|enum|[\w<>\[\]]+\s+\w+\s*\()",
        re.MULTILINE,
    ),
    "go": re.compile(r"^(?:func\s|type\s+\w+\s+(?:struct|interface))", re.MULTILINE),
    "rust": re.compile(
        r"^(?:pub\s+)?(?:fn\s|struct\s|enum\s|impl\s|trait\s|mod\s|const\s|static\s)",
        re.MULTILINE,
    ),
    "c": re.compile(r"^(?:\w[\w\s\*]+\s+\w+\s*\([^)]*\)\s*\{|struct\s+\w+\s*\{|typedef\s)", re.MULTILINE),
    "cpp": re.compile(
        r"^(?:\w[\w\s\*:&<>]+\s+\w+\s*\([^)]*\)\s*(?:const\s*)?\{|class\s+\w+|namespace\s+\w+|template\s*<)",
        re.MULTILINE,
    ),
    "swift": re.compile(
        r"^(?:public\s+|private\s+|internal\s+|open\s+)?(?:func\s|class\s|struct\s|enum\s|protocol\s|extension\s)",
        re.MULTILINE,
    ),
    "ruby": re.compile(r"^(?:def\s+\w+|class\s+\w+|module\s+\w+)", re.MULTILINE),
}


class SyntaxAwareTiler:
    """Splits code at AST/syntax boundaries for better embeddings.

    Uses Python AST for Python, and regex-based boundary detection
    for JavaScript, TypeScript, Go, Rust, Java, C, C++, Swift, Ruby.
    Falls back to line-based tiling for other languages or on parse failure.
    """

    def __init__(self, max_lines: int = 50, overlap_lines: int = 5):
        self.max_lines = max_lines
        self.overlap_lines = overlap_lines

    def tile(self, code: str, language: str = "python") -> list[dict]:
        """Split code into tiles at syntax boundaries.

        Returns list of {text, start_line, end_line, node_type}
        """
        if language == "python":
            tiles = self._tile_python(code)
            if tiles:
                return tiles
        elif language in _BLOCK_START_PATTERNS:
            tiles = self._tile_brace_language(code, language)
            if tiles:
                return tiles
        return self._tile_by_lines(code)

    def _tile_brace_language(self, code: str, language: str) -> list[dict]:
        """Tile brace-delimited languages using regex boundary detection."""
        pattern = _BLOCK_START_PATTERNS.get(language)
        if not pattern:
            return []

        lines = code.split("\n")
        # Find all top-level block starts
        boundaries = []
        for match in pattern.finditer(code):
            line_num = code.count("\n", 0, match.start())
            boundaries.append(line_num)

        if not boundaries:
            return self._tile_by_lines(code)

        # Add implicit end boundary
        boundaries.append(len(lines))

        tiles = []
        for i in range(len(boundaries) - 1):
            start = boundaries[i]
            end = boundaries[i + 1]

            # Include any preamble before first block
            if i == 0 and start > 0:
                preamble = "\n".join(lines[0:start])
                if preamble.strip():
                    tiles.append({
                        "text": preamble,
                        "start_line": 1,
                        "end_line": start,
                        "node_type": "preamble",
                    })

            chunk = "\n".join(lines[start:end])
            if not chunk.strip():
                continue

            # Determine node type from first line
            first_line = lines[start].strip().lower() if start < len(lines) else ""
            node_type = "block"
            if "class " in first_line or "struct " in first_line:
                node_type = "class"
            elif "func " in first_line or "function " in first_line or "fn " in first_line or "def " in first_line:
                node_type = "function"
            elif "interface " in first_line or "trait " in first_line or "protocol " in first_line:
                node_type = "interface"
            elif "import " in first_line or "use " in first_line or "#include" in first_line:
                node_type = "import"
            elif "type " in first_line or "enum " in first_line:
                node_type = "type"

            # If chunk is too big, sub-tile it
            if (end - start) > self.max_lines:
                sub_tiles = self._tile_by_lines(chunk)
                for t in sub_tiles:
                    t["start_line"] += start
                    t["end_line"] += start
                tiles.extend(sub_tiles)
            else:
                tiles.append({
                    "text": chunk,
                    "start_line": start + 1,
                    "end_line": end,
                    "node_type": node_type,
                })

        return tiles

    def _tile_python(self, code: str) -> list[dict]:
        """Tile Python code using AST boundaries."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return []

        lines = code.split("\n")
        tiles = []
        last_end = 0

        for node in ast.iter_child_nodes(tree):
            if not hasattr(node, "lineno"):
                continue

            start = node.lineno - 1  # 0-indexed
            end = getattr(node, "end_lineno", start + 1)

            # Include any gap before this node (imports, comments)
            if start > last_end:
                gap_text = "\n".join(lines[last_end:start])
                if gap_text.strip():
                    tiles.append({
                        "text": gap_text,
                        "start_line": last_end + 1,
                        "end_line": start,
                        "node_type": "preamble",
                    })

            chunk = "\n".join(lines[start:end])
            chunk_lines = end - start

            if chunk_lines <= self.max_lines:
                node_type = "function"
                if isinstance(node, ast.ClassDef):
                    node_type = "class"
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    node_type = "import"
                elif isinstance(node, ast.Assign):
                    node_type = "assignment"
                tiles.append({
                    "text": chunk,
                    "start_line": start + 1,
                    "end_line": end,
                    "node_type": node_type,
                })
            else:
                # Large node (e.g., big class) — sub-tile by methods
                sub_tiles = self._subtile_large_node(node, lines)
                tiles.extend(sub_tiles)

            last_end = end

        # Trailing code
        if last_end < len(lines):
            trailing = "\n".join(lines[last_end:])
            if trailing.strip():
                tiles.append({
                    "text": trailing,
                    "start_line": last_end + 1,
                    "end_line": len(lines),
                    "node_type": "trailing",
                })

        return tiles

    def _subtile_large_node(self, node, lines: list[str]) -> list[dict]:
        """Split a large AST node (e.g., class) into sub-tiles."""
        tiles = []
        for child in ast.iter_child_nodes(node):
            if hasattr(child, "lineno"):
                start = child.lineno - 1
                end = getattr(child, "end_lineno", start + 1)
                chunk = "\n".join(lines[start:end])
                node_type = "method" if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else "block"
                tiles.append({
                    "text": chunk,
                    "start_line": start + 1,
                    "end_line": end,
                    "node_type": node_type,
                })
        if not tiles:
            # No parseable children, fall back to line-based
            start = node.lineno - 1
            end = getattr(node, "end_lineno", start + self.max_lines)
            chunk = "\n".join(lines[start:end])
            tiles.append({
                "text": chunk,
                "start_line": start + 1,
                "end_line": end,
                "node_type": "block",
            })
        return tiles

    def _tile_by_lines(self, code: str) -> list[dict]:
        """Fallback: split by lines with overlap."""
        lines = code.split("\n")
        if len(lines) <= self.max_lines:
            return [{"text": code, "start_line": 1, "end_line": len(lines), "node_type": "full"}]

        tiles = []
        start = 0
        while start < len(lines):
            end = min(start + self.max_lines, len(lines))
            chunk = "\n".join(lines[start:end])
            tiles.append({
                "text": chunk,
                "start_line": start + 1,
                "end_line": end,
                "node_type": "chunk",
            })
            start += self.max_lines - self.overlap_lines
        return tiles


class TokenizerManager:
    """Manages multiple tokenizer types including HuggingFace."""
    def __init__(self):
        self.tokenizers = {
            "simple": SimpleTokenizer(),
            "word": WordTokenizer(),
            "sentence": SentenceTokenizer(),
            "subword": SubwordTokenizer(),
        }
        self.default = "word"

        # Try to add HF tokenizer
        if HF_TOKENIZERS_AVAILABLE:
            try:
                self.tokenizers["bpe"] = HFTokenizerWrapper("bert-base-uncased")
            except Exception:
                pass

    def tokenize(self, text: str, tokenizer_name: str | None = None) -> list[str]:
        name = tokenizer_name or self.default
        tok = self.tokenizers.get(name)
        if not tok:
            raise ValueError(f"Unknown tokenizer: {name}")
        return tok.tokenize(text)

    def available(self) -> list[str]:
        return list(self.tokenizers.keys())


class TextAnalyzer:
    """Statistics and analysis on tokenized text."""

    @staticmethod
    def word_frequency(tokens: list[str]) -> dict[str, int]:
        return dict(Counter(tokens))

    @staticmethod
    def ngrams(tokens: list[str], n: int) -> list[tuple]:
        if len(tokens) < n:
            return []
        return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]

    @staticmethod
    def statistics(tokens: list[str]) -> dict:
        unique = set(tokens)
        freq = Counter(tokens)
        return {
            "total_tokens": len(tokens),
            "unique_tokens": len(unique),
            "most_common": freq.most_common(1)[0] if freq else None,
            "avg_token_length": sum(len(t) for t in tokens) / max(len(tokens), 1),
            "vocabulary_richness": len(unique) / max(len(tokens), 1),
        }
