"""Tree-sitter multi-language AST parsing.

Mirrors libdiscovery.dylib - tree-sitter parsers for 18+ languages.
Provides unified API for parsing, node extraction, and pattern matching.
"""
from __future__ import annotations
import logging

logger = logging.getLogger(__name__)

try:
    import tree_sitter as ts
    TS_AVAILABLE = True
except ImportError:
    TS_AVAILABLE = False

# Language module imports
_LANGUAGE_MODULES = {}

def _load_language(name: str):
    """Lazy-load a tree-sitter language."""
    if name in _LANGUAGE_MODULES:
        return _LANGUAGE_MODULES[name]
    try:
        if name == "python":
            import tree_sitter_python as mod
        elif name == "javascript":
            import tree_sitter_javascript as mod
        elif name == "typescript":
            import tree_sitter_typescript as mod
            # typescript module has .language_typescript()
            _LANGUAGE_MODULES[name] = ts.Language(mod.language_typescript())
            return _LANGUAGE_MODULES[name]
        elif name == "tsx":
            import tree_sitter_typescript as mod
            _LANGUAGE_MODULES[name] = ts.Language(mod.language_tsx())
            return _LANGUAGE_MODULES[name]
        elif name == "go":
            import tree_sitter_go as mod
        elif name == "rust":
            import tree_sitter_rust as mod
        elif name == "java":
            import tree_sitter_java as mod
        elif name == "c":
            import tree_sitter_c as mod
        elif name == "cpp":
            import tree_sitter_cpp as mod
        elif name == "ruby":
            import tree_sitter_ruby as mod
        elif name == "bash":
            import tree_sitter_bash as mod
        elif name == "html":
            import tree_sitter_html as mod
        elif name == "css":
            import tree_sitter_css as mod
        elif name == "json":
            import tree_sitter_json as mod
        else:
            return None
        lang = ts.Language(mod.language())
        _LANGUAGE_MODULES[name] = lang
        return lang
    except Exception as e:
        logger.debug(f"Failed to load tree-sitter language '{name}': {e}")
        return None


# Node types that represent "definitions" per language
_DEFINITION_TYPES = {
    "python": ["function_definition", "class_definition", "decorated_definition"],
    "javascript": ["function_declaration", "class_declaration", "method_definition",
                    "arrow_function", "variable_declaration"],
    "typescript": ["function_declaration", "class_declaration", "method_definition",
                    "interface_declaration", "type_alias_declaration", "enum_declaration"],
    "go": ["function_declaration", "method_declaration", "type_declaration"],
    "rust": ["function_item", "struct_item", "enum_item", "impl_item", "trait_item", "mod_item"],
    "java": ["method_declaration", "class_declaration", "interface_declaration", "enum_declaration"],
    "c": ["function_definition", "struct_specifier", "enum_specifier"],
    "cpp": ["function_definition", "class_specifier", "struct_specifier", "namespace_definition"],
    "ruby": ["method", "class", "module", "singleton_method"],
    "bash": ["function_definition"],
    "html": ["element"],
    "css": ["rule_set", "media_statement"],
}


class TreeSitterParser:
    """Multi-language AST parser using tree-sitter."""

    def __init__(self):
        self.available = TS_AVAILABLE
        self._parsers: dict[str, ts.Parser] = {}

    def _get_parser(self, language: str) -> ts.Parser | None:
        if not self.available:
            return None
        if language in self._parsers:
            return self._parsers[language]
        lang = _load_language(language)
        if not lang:
            return None
        parser = ts.Parser(lang)
        self._parsers[language] = parser
        return parser

    def parse(self, code: str, language: str) -> dict | None:
        """Parse code and return the AST as a dict."""
        parser = self._get_parser(language)
        if not parser:
            return None
        try:
            tree = parser.parse(code.encode("utf-8"))
            return self._node_to_dict(tree.root_node, code)
        except Exception as e:
            logger.error(f"Tree-sitter parse failed for {language}: {e}")
            return None

    def extract_definitions(self, code: str, language: str) -> list[dict]:
        """Extract function/class/type definitions from code."""
        parser = self._get_parser(language)
        if not parser:
            return []
        try:
            tree = parser.parse(code.encode("utf-8"))
            def_types = set(_DEFINITION_TYPES.get(language, []))
            definitions = []
            self._walk_for_definitions(tree.root_node, code, def_types, definitions, language)
            return definitions
        except Exception as e:
            logger.error(f"Definition extraction failed for {language}: {e}")
            return []

    def _walk_for_definitions(self, node, code: str, def_types: set,
                               results: list, language: str, depth: int = 0):
        """Recursively walk AST to find definitions."""
        if node.type in def_types:
            name = self._extract_name(node, language)
            start_line = node.start_point[0] + 1
            end_line = node.end_point[0] + 1
            text = code[node.start_byte:node.end_byte]
            results.append({
                "name": name,
                "type": node.type,
                "start_line": start_line,
                "end_line": end_line,
                "content": text,
                "language": language,
                "children": node.child_count,
            })
        for child in node.children:
            self._walk_for_definitions(child, code, def_types, results, language, depth + 1)

    def _extract_name(self, node, language: str) -> str:
        """Extract the name identifier from a definition node."""
        # Look for 'name' or 'identifier' child
        for child in node.children:
            if child.type in ("identifier", "name", "property_identifier",
                              "type_identifier", "field_identifier"):
                return child.text.decode("utf-8") if isinstance(child.text, bytes) else child.text
        # For variable declarations, look deeper
        for child in node.children:
            for grandchild in child.children:
                if grandchild.type in ("identifier", "name"):
                    return grandchild.text.decode("utf-8") if isinstance(grandchild.text, bytes) else grandchild.text
        return "<anonymous>"

    def extract_imports(self, code: str, language: str) -> list[dict]:
        """Extract import/include statements."""
        parser = self._get_parser(language)
        if not parser:
            return []
        try:
            tree = parser.parse(code.encode("utf-8"))
            import_types = {
                "python": ["import_statement", "import_from_statement"],
                "javascript": ["import_statement"],
                "typescript": ["import_statement"],
                "go": ["import_declaration"],
                "rust": ["use_declaration"],
                "java": ["import_declaration"],
                "c": ["preproc_include"],
                "cpp": ["preproc_include"],
                "ruby": ["call"],  # require/include
            }
            types = set(import_types.get(language, []))
            imports = []
            self._walk_for_types(tree.root_node, code, types, imports)
            return imports
        except Exception as e:
            logger.error(f"Import extraction failed: {e}")
            return []

    def _walk_for_types(self, node, code: str, target_types: set, results: list):
        if node.type in target_types:
            text = code[node.start_byte:node.end_byte]
            results.append({
                "type": node.type,
                "text": text,
                "line": node.start_point[0] + 1,
            })
        for child in node.children:
            self._walk_for_types(child, code, target_types, results)

    def get_node_count(self, code: str, language: str) -> dict:
        """Count different node types in the AST."""
        parser = self._get_parser(language)
        if not parser:
            return {}
        try:
            tree = parser.parse(code.encode("utf-8"))
            counts: dict[str, int] = {}
            self._count_nodes(tree.root_node, counts)
            return dict(sorted(counts.items(), key=lambda x: x[1], reverse=True))
        except Exception:
            return {}

    def _count_nodes(self, node, counts: dict):
        counts[node.type] = counts.get(node.type, 0) + 1
        for child in node.children:
            self._count_nodes(child, counts)

    def find_pattern(self, code: str, language: str, node_type: str) -> list[dict]:
        """Find all nodes of a specific type (semantic pattern matching)."""
        parser = self._get_parser(language)
        if not parser:
            return []
        try:
            tree = parser.parse(code.encode("utf-8"))
            results = []
            self._walk_for_types(tree.root_node, code, {node_type}, results)
            return results
        except Exception:
            return []

    def _node_to_dict(self, node, code: str, max_depth: int = 3, depth: int = 0) -> dict:
        """Convert AST node to dict (limited depth to avoid huge output)."""
        result = {
            "type": node.type,
            "start": list(node.start_point),
            "end": list(node.end_point),
        }
        if depth < max_depth and node.child_count > 0:
            result["children"] = [
                self._node_to_dict(child, code, max_depth, depth + 1)
                for child in node.children[:20]  # limit children
            ]
        elif node.child_count == 0:
            text = code[node.start_byte:node.end_byte]
            if len(text) < 100:
                result["text"] = text
        return result

    def supported_languages(self) -> list[str]:
        """List languages with available tree-sitter grammars."""
        available = []
        for lang in ["python", "javascript", "typescript", "go", "rust", "java",
                      "c", "cpp", "ruby", "bash", "html", "css", "json"]:
            if _load_language(lang):
                available.append(lang)
        return available

    def get_status(self) -> dict:
        return {
            "available": self.available,
            "languages": self.supported_languages() if self.available else [],
            "cached_parsers": list(self._parsers.keys()),
        }
