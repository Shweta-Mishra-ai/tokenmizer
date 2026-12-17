"""
File Intelligence Layer — tokenmizer/filters/file_intelligence.py

The biggest hidden token drain in LLM apps:
  - A 50,000-row CSV dumped as text = ~400,000 tokens
  - A 200-page PDF sent verbatim = ~150,000 tokens
  - An Excel file with 10 sheets = ~500,000 tokens

This module intercepts file content BEFORE it reaches the LLM and applies
the correct extraction strategy per file type:

  CSV/Excel  → schema + sample rows + statistical summary
  PDF        → structure-aware chunked extraction
  JSON       → schema inference + value sampling
  Text/MD    → smart truncation with boundary preservation
  Images     → passthrough (let vision model handle it)

Every strategy has a token_budget parameter. Quality is preserved by
sending the RIGHT information, not ALL information.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from tokenmizer.core.tokenizer import count_tokens

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

# Format token costs: JSON is expensive, TSV is cheap
# ref: TSV uses ~50% fewer tokens than JSON for tabular data
_FORMAT_OVERHEAD = {
    "json": 1.0,   # baseline
    "tsv": 0.45,   # ~55% cheaper than JSON
    "csv": 0.55,
    "text": 0.40,
}

_FILE_EXTENSIONS = {
    # Tabular
    ".csv": "csv", ".tsv": "tsv",
    ".xlsx": "excel", ".xls": "excel", ".ods": "excel",
    # Document
    ".pdf": "pdf",
    ".docx": "docx", ".doc": "docx",
    # Data
    ".json": "json", ".jsonl": "jsonl", ".ndjson": "jsonl",
    ".xml": "xml", ".yaml": "yaml", ".yml": "yaml", ".toml": "toml",
    # Text
    ".txt": "text", ".md": "text", ".rst": "text", ".log": "text",
    # Code
    ".py": "code", ".js": "code", ".ts": "code", ".go": "code",
    ".java": "code", ".cpp": "code", ".c": "code", ".rs": "code",
    ".rb": "code", ".php": "code", ".sh": "code", ".sql": "code",
}


# Code-fence language tags -> the extension detect_file_type() knows.
_FENCE_LANG_EXT = {
    "python": "py", "py3": "py", "python3": "py",
    "javascript": "js", "jsx": "js", "node": "js", "mjs": "js",
    "typescript": "ts", "tsx": "ts",
    "golang": "go", "rust": "rs", "ruby": "rb",
    "bash": "sh", "shell": "sh", "zsh": "sh", "console": "sh",
    "c++": "cpp", "cxx": "cpp", "cc": "cpp", "h": "c", "hpp": "cpp",
    "postgres": "sql", "postgresql": "sql", "mysql": "sql", "sqlite": "sql",
    "yml": "yaml", "markdown": "md", "plaintext": "text", "txt": "text",
}


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class FileExtractionResult:
    file_type: str
    original_size_bytes: int
    original_tokens: int          # estimated tokens if sent raw
    extracted_tokens: int         # actual tokens after extraction
    tokens_saved: int
    savings_pct: float
    content: str                  # what to actually send to LLM
    summary: str                  # one-line description for logging
    strategy_used: str
    was_truncated: bool = False


# ── Utility ───────────────────────────────────────────────────────────────────

def detect_file_type(filename: str, content_bytes: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext in _FILE_EXTENSIONS:
        return _FILE_EXTENSIONS[ext]
    # Sniff by content
    try:
        head = content_bytes[:512].decode("utf-8", errors="ignore")
        if head.strip().startswith("{") or head.strip().startswith("["):
            return "json"
        if head.strip().startswith("<?xml") or head.strip().startswith("<"):
            return "xml"
        if "\t" in head and "\n" in head:
            return "tsv"
        if "," in head and "\n" in head:
            return "csv"
    except Exception as e:
        # Warning, not debug: falling back to the generic text extractor
        # materially degrades extraction quality and must be visible.
        logger.warning(f"File type sniff failed, defaulting to 'text' "
                       f"(extraction quality degraded): {type(e).__name__}: {e}")
    return "text"


def _truncate_to_budget(text: str, token_budget: int) -> tuple[str, bool]:
    """Truncate text to token budget, preserving sentence/line boundaries."""
    if count_tokens(text) <= token_budget:
        return text, False

    lines = text.split("\n")
    result_lines = []
    running = 0
    for line in lines:
        line_tokens = count_tokens(line)
        if running + line_tokens > token_budget:
            # The line that does not fit used to be dropped whole, with
            # everything after it. One long line (the column list of a
            # 50,000-column CSV, a single huge field) then left a digest of
            # a few tokens out of a budget of hundreds. Keep as much of it
            # as fits, cut at a separator, and mark the cut.
            head = _prefix_within(line, token_budget - running - 1)
            if head:
                result_lines.append(head + "…")
            break
        result_lines.append(line)
        running += line_tokens

    truncated = "\n".join(result_lines)
    return truncated, True


def _prefix_within(line: str, budget: int) -> str:
    """The longest start of `line` within `budget` tokens, ending at a
    separator where there is one in its last fifth."""
    if budget < 8:
        return ""
    lo, hi = 0, min(len(line), budget * 8)   # no token is longer than ~8 chars
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count_tokens(line[:mid]) <= budget:
            lo = mid
        else:
            hi = mid - 1
    head = line[:lo]
    cut = max(head.rfind(c) for c in (" ", ",", "\t", ";"))
    if cut > len(head) * 4 // 5:
        head = head[:cut]
    return head.rstrip(" ,\t;")


# ── CSV / TSV extractor ───────────────────────────────────────────────────────

class CSVExtractor:
    """
    Strategy for CSV/TSV files.

    Instead of: 50,000 rows × 10 columns = 500,000 tokens
    We send:
      1. Schema (column names + inferred types)     ~20 tokens
      2. Statistical summary (min/max/mean/unique)  ~80 tokens
      3. Representative sample rows (stratified)    ~200 tokens
      4. Shape information                          ~10 tokens

    Total: ~310 tokens instead of 500,000. Quality: preserved for
    analysis tasks. If user needs specific rows, they can ask and
    we do a targeted query.
    """

    def extract(
        self,
        content: str,
        filename: str,
        token_budget: int = 400,
        sample_rows: int = 5,
        delimiter: str = ",",
        query: str = "",
        rows_in_source: int | None = None,
    ) -> FileExtractionResult:
        original_tokens = count_tokens(content)

        try:
            reader = csv.DictReader(io.StringIO(content), delimiter=delimiter)
            rows = list(reader)
            columns = list(reader.fieldnames or [])
        except Exception as e:
            logger.warning(f"CSV parse failed for {filename}: {e}")
            truncated, was_cut = _truncate_to_budget(content, token_budget)
            return FileExtractionResult(
                file_type="csv", original_size_bytes=len(content.encode("utf-8", "surrogatepass")),
                original_tokens=original_tokens,
                extracted_tokens=count_tokens(truncated),
                tokens_saved=original_tokens - count_tokens(truncated),
                savings_pct=0.0, content=truncated,
                summary=f"CSV parse failed, truncated to {token_budget} tokens",
                strategy_used="fallback_truncation", was_truncated=was_cut,
            )

        if not rows or not columns:
            return self._empty_result(filename, content, original_tokens)

        total_rows = len(rows)
        parts: list[str] = []

        # 1. Shape. When the caller could only hand over part of the source
        # (a capped Excel sheet), say so: a model told "1,000 rows" about a
        # 50,000-row sheet reasons about the wrong dataset, confidently.
        if rows_in_source and rows_in_source > total_rows:
            parts.append(f"File: {filename} | {rows_in_source:,} rows × {len(columns)} "
                         f"columns (first {total_rows:,} summarised)")
        else:
            parts.append(f"File: {filename} | {total_rows:,} rows × {len(columns)} columns")

        # 2. Schema with inferred types
        type_map = self._infer_types(rows, columns)
        schema_line = "Columns: " + ", ".join(
            f"{col} ({type_map.get(col, 'text')})" for col in columns
        )
        parts.append(schema_line)

        # 3. Statistical summary (numeric columns)
        stats = self._compute_stats(rows, columns, type_map)
        if stats:
            parts.append("Stats:\n" + stats)

        # 4. Per-group breakdown: every low-cardinality text column against
        # the numeric columns. Global stats cannot answer "which region is
        # underperforming" — the east region can sit 40% below the rest
        # while the overall mean looks ordinary — and that question is most
        # of what anyone asks of a table. Placed before the samples because
        # the budget truncates from the end.
        breakdown, broken_down = self._compute_breakdown(
            rows, columns, type_map, query, token_budget=token_budget)
        if breakdown:
            parts.append(breakdown)

        # 5. Categorical summary for text columns the breakdown did not cover
        cats = self._compute_categoricals(rows, columns, type_map,
                                          skip=broken_down)
        if cats:
            parts.append("Categories:\n" + cats)

        # 6. Sample rows — use TSV format (fewer tokens than CSV/JSON)
        sampled = self._stratified_sample(rows, sample_rows, columns=columns, type_map=type_map)
        header = "\t".join(columns)
        sample_lines = [header] + [
            "\t".join(str(r.get(c, "")) for c in columns) for r in sampled
        ]
        parts.append("Sample rows (TSV):\n" + "\n".join(sample_lines))

        # 7. Missing value note
        missing = self._missing_summary(rows, columns)
        if missing:
            parts.append("Missing values: " + missing)

        extracted = "\n\n".join(parts)
        extracted, was_truncated = _truncate_to_budget(extracted, token_budget)
        extracted_tokens = count_tokens(extracted)

        return FileExtractionResult(
            file_type="csv",
            original_size_bytes=len(content.encode("utf-8", "surrogatepass")),
            original_tokens=original_tokens,
            extracted_tokens=extracted_tokens,
            tokens_saved=original_tokens - extracted_tokens,
            savings_pct=round((1 - extracted_tokens / max(1, original_tokens)) * 100, 1),
            content=extracted,
            summary=f"CSV: {total_rows:,} rows × {len(columns)} cols → {extracted_tokens} tokens",
            strategy_used="schema+stats+sample",
            was_truncated=was_truncated,
        )

    def _infer_types(self, rows: list[dict], columns: list[str]) -> dict[str, str]:
        types = {}
        for col in columns:
            values = [r.get(col, "") for r in rows[:100] if r.get(col)]
            numeric = sum(1 for v in values if self._is_numeric(v))
            if numeric > len(values) * 0.8:
                types[col] = "number"
            elif any(self._looks_like_date(v) for v in values[:20]):
                types[col] = "date"
            else:
                types[col] = "text"
        return types

    def _is_numeric(self, v: str) -> bool:
        try:
            float(str(v).replace(",", "").replace("$", "").replace("%", ""))
            return True
        except ValueError:
            return False

    def _looks_like_date(self, v: str) -> bool:
        patterns = [
            r"\d{4}-\d{2}-\d{2}",
            r"\d{2}/\d{2}/\d{4}",
            r"\d{2}-\d{2}-\d{4}",
        ]
        return any(re.match(p, str(v)) for p in patterns)

    def _compute_stats(self, rows: list[dict], columns: list[str],
                       type_map: dict) -> str:
        lines = []
        for col in columns:
            if type_map.get(col) != "number":
                continue
            vals = []
            for r in rows:
                try:
                    vals.append(float(str(r.get(col, "")).replace(",", "").replace("$", "")))
                except (ValueError, TypeError):
                    pass  # intentional: skip non-numeric cells during stats scan
            if not vals:
                continue
            mn, mx, avg = min(vals), max(vals), sum(vals) / len(vals)
            lines.append(f"  {col}: min={mn:.2f} max={mx:.2f} mean={avg:.2f} n={len(vals)}")
        return "\n".join(lines)

    @staticmethod
    def _number(v) -> float | None:
        try:
            return float(str(v).replace(",", "").replace("$", "").replace("%", ""))
        except (ValueError, TypeError):
            return None

    # Share of the token budget the breakdown may take. The rest keeps the
    # sample rows, which are the only raw data the model sees.
    BREAKDOWN_SHARE = 0.4

    def _is_identifier(self, rows: list[dict], col: str) -> bool:
        """A key, not a quantity: its sum and mean mean nothing.

        Named like one, or a run of consecutive distinct integers — a row
        number. Distinct integers alone are not enough: prices in cents or
        scores can all differ and are still quantities.
        """
        if re.search(r"(^|[_\s-])id$", col.strip().lower()):
            return True
        raw = [self._number(r.get(col)) for r in rows if r.get(col)]
        nums = [n for n in raw if n is not None]
        if len(nums) < 2 or len(nums) != len(raw) or any(not n.is_integer() for n in nums):
            return False
        distinct = set(nums)
        return len(distinct) == len(nums) and max(nums) - min(nums) + 1 == len(nums)

    def _compute_breakdown(self, rows: list[dict], columns: list[str],
                           type_map: dict, query: str = "",
                           token_budget: int = 400,
                           max_groups: int = 12, max_dims: int = 3,
                           max_measures: int = 4) -> tuple[str, set]:
        """Count, sum and mean of each numeric column per group.

        A grouping column has 2..max_groups distinct values and at least
        three rows per group on average: fewer, and each group is a row
        the samples already show. Identifier columns are not measures.
        Columns the query names come first, and the whole breakdown is
        held to BREAKDOWN_SHARE of the budget — dropping measures, then
        whole groupings, rather than crowding out the sample rows.
        """
        words = {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", query.lower())}

        def named(col: str) -> bool:
            return any(w and w in words
                       for w in (p.rstrip("s") for p in re.findall(r"[a-z0-9]+", col.lower())))

        total = len(rows)
        dims = []
        for col in columns:
            if type_map.get(col) != "text":
                continue
            groups = {r.get(col) for r in rows if r.get(col)}
            if 2 <= len(groups) <= max_groups and total >= 3 * len(groups):
                dims.append(col)
        measures = [c for c in columns
                    if type_map.get(c) == "number" and not self._is_identifier(rows, c)]
        if not dims or not measures:
            return "", set()
        dims = sorted(dims, key=lambda c: not named(c))[:max_dims]
        # Ranked per grouping below, by how far apart the groups are.

        # group -> measure -> that group's values of the measure
        Groups = dict[str, dict[str, list[float]]]

        def tally(dim: str) -> tuple[Groups, dict[str, int]]:
            acc: Groups = {}
            count: dict[str, int] = {}
            for r in rows:
                g = r.get(dim)
                if not g:
                    continue
                count[g] = count.get(g, 0) + 1
                slot = acc.setdefault(g, {})
                for m in measures:
                    v = self._number(r.get(m))
                    if v is not None:
                        slot.setdefault(m, []).append(v)
            return acc, count

        def spread(acc: Groups, m: str) -> float:
            """How far apart the groups are on m, relative to its scale.
            The measure that separates the groups is the one a question
            about them is asking about, whether or not it names it."""
            means = [sum(v) / len(v) for v in (acc[g].get(m) for g in acc) if v]
            if len(means) < 2:
                return 0.0
            scale = abs(sum(means) / len(means)) or 1.0
            return (max(means) - min(means)) / scale

        def render(dim: str, acc: Groups, count: dict[str, int], ms: list[str],
                   with_sum: bool) -> str:
            lead = ms[0]

            def mean(g, m):
                vals = acc[g].get(m) or []
                return sum(vals) / len(vals) if vals else float("-inf")

            what = "sum and mean" if with_sum else "mean"
            lines = [f"By {dim} (rows · {what} per column, highest {lead} mean first):"]
            for g in sorted(count, key=lambda g: -mean(g, lead)):
                cells = []
                for m in ms:
                    vals = acc[g].get(m)
                    if not vals:
                        continue
                    # float(): sum() of an empty list is the int 0, so its
                    # type includes int, whose is_integer() only exists from
                    # Python 3.12. vals is never empty here, but say so.
                    t = float(sum(vals))
                    if with_sum:
                        shown = f"{t:,.0f}" if t.is_integer() else f"{t:,.2f}"
                        cells.append(f"{m} sum={shown} mean={t / len(vals):,.2f}")
                    else:
                        cells.append(f"{m} mean={t / len(vals):,.2f}")
                lines.append(f"  {g}: n={count[g]:,} · " + " · ".join(cells))
            return "\n".join(lines)

        cap = int(token_budget * self.BREAKDOWN_SHARE)
        blocks: list[str] = []
        kept: set = set()
        for dim in dims:
            acc, count = tally(dim)
            ranked = sorted(measures, key=lambda m: (not named(m), -spread(acc, m)))
            for ms, with_sum in ((ranked[:max_measures], True), (ranked[:2], False),
                                 (ranked[:1], False)):
                block = render(dim, acc, count, ms, with_sum)
                if count_tokens("\n\n".join(blocks + [block])) <= cap:
                    blocks.append(block)
                    kept.add(dim)
                    break
        return "\n\n".join(blocks), kept

    def _compute_categoricals(self, rows: list[dict], columns: list[str],
                              type_map: dict, max_unique: int = 10,
                              skip: set | None = None) -> str:
        lines = []
        for col in columns:
            if type_map.get(col) != "text" or (skip and col in skip):
                continue
            unique = {r.get(col, "") for r in rows if r.get(col)}
            if 2 <= len(unique) <= max_unique:
                lines.append(f"  {col}: {', '.join(sorted(unique)[:max_unique])}")
        return "\n".join(lines)

    def _stratified_sample(
        self, rows: list[dict], n: int,
        columns: list[str] | None = None,
        type_map: dict | None = None,
    ) -> list[dict]:
        """
        Genuinely stratified sample — not just evenly-spaced indices.

        Guarantees inclusion of:
        1. First and last row (temporal/sequence boundaries)
        2. Rows containing the MIN and MAX of the first numeric column
           (outliers are otherwise invisible to the LLM — it would see
           "max=50000" in stats but never the row that has it)
        3. One row per rare value of the first low-cardinality categorical
           column (e.g. status="cancelled" appearing once in 10,000 rows)

        Remaining budget filled with evenly-spaced rows for general coverage.

        This directly prevents the failure mode where evenly-spaced sampling
        silently drops the one row that actually matters (an error row, an
        outlier transaction, a rare status value).
        """
        if len(rows) <= n:
            return rows

        selected_indices: set[int] = set()
        columns = columns or (list(rows[0].keys()) if rows else [])
        type_map = type_map or {}

        # 1. Boundaries
        selected_indices.add(0)
        selected_indices.add(len(rows) - 1)

        # 2. Outliers — min/max rows across ALL numeric columns.
        # (Checking only the first numeric column is wrong: it's often a
        # sequential ID/index whose min/max are just row 0 and row N-1,
        # already covered by boundaries — the REAL outlier in e.g. an
        # "amount" column would be missed entirely.)
        numeric_cols = [c for c in columns if type_map.get(c) == "number"]
        for col in numeric_cols:
            if len(selected_indices) >= n:
                break
            best_min_idx = best_max_idx = None
            best_min_val = best_max_val = None
            for i, r in enumerate(rows):
                try:
                    v = float(str(r.get(col, "")).replace(",", "").replace("$", ""))
                except (ValueError, TypeError):
                    continue
                if best_min_val is None or v < best_min_val:
                    best_min_val, best_min_idx = v, i
                if best_max_val is None or v > best_max_val:
                    best_max_val, best_max_idx = v, i
            if best_min_idx is not None:
                selected_indices.add(best_min_idx)
            if best_max_idx is not None and len(selected_indices) < n:
                selected_indices.add(best_max_idx)

        # 3. Rare categorical values — one row per rare value (≤3 occurrences)
        # in the first low-cardinality text column
        text_cols = [c for c in columns if type_map.get(c) == "text"]
        if text_cols and len(selected_indices) < n:
            col = text_cols[0]
            value_counts: dict[str, list[int]] = {}
            for i, r in enumerate(rows):
                category = str(r.get(col, ""))
                if category:
                    value_counts.setdefault(category, []).append(i)
            # Rare = appears <=3 times in the dataset
            for idxs in value_counts.values():
                if len(idxs) <= 3 and len(selected_indices) < n:
                    selected_indices.add(idxs[0])

        # 4. Fill remaining budget with evenly-spaced rows for general coverage
        remaining = n - len(selected_indices)
        if remaining > 0:
            step = max(1, len(rows) // (remaining + 1))
            for i in range(1, remaining + 1):
                idx = min(i * step, len(rows) - 1)
                if len(selected_indices) < n:
                    selected_indices.add(idx)
                else:
                    break

        # Return in original row order
        ordered = sorted(selected_indices)[:n]
        return [rows[i] for i in ordered]

    def _missing_summary(self, rows: list[dict], columns: list[str]) -> str:
        parts = []
        for col in columns:
            empty = sum(1 for r in rows if not r.get(col))
            if empty > 0:
                pct = empty / len(rows) * 100
                if pct > 5:
                    parts.append(f"{col}: {pct:.0f}% missing")
        return ", ".join(parts)

    def _empty_result(self, filename, content, original_tokens):
        return FileExtractionResult(
            file_type="csv", original_size_bytes=len(content.encode("utf-8", "surrogatepass")),
            original_tokens=original_tokens, extracted_tokens=0,
            tokens_saved=original_tokens, savings_pct=100.0,
            content=f"File: {filename} (empty or unreadable)",
            summary="Empty CSV", strategy_used="empty", was_truncated=False,
        )


# ── JSON extractor ────────────────────────────────────────────────────────────

class JSONExtractor:
    """
    Strategy for JSON files.

    Instead of: raw JSON with all values = huge tokens
    We send:
      1. Schema (key paths + value types)
      2. Array stats (length, sample items)
      3. Value samples for leaf nodes

    <ref: TSV format uses ~50% fewer tokens than JSON for structured data>
    """

    def extract(
        self,
        content: str,
        filename: str,
        token_budget: int = 500,
    ) -> FileExtractionResult:
        original_tokens = count_tokens(content)
        if original_tokens <= token_budget:
            # It fits. A schema in place of the document would drop every
            # value to save nothing — the other extractors already pass
            # through; this one did not.
            return FileExtractionResult(
                file_type="json", original_size_bytes=len(content.encode("utf-8", "surrogatepass")),
                original_tokens=original_tokens, extracted_tokens=original_tokens,
                tokens_saved=0, savings_pct=0.0, content=content,
                summary=f"JSON: fits in budget ({original_tokens} tokens)",
                strategy_used="passthrough", was_truncated=False,
            )

        jsonl_total = None
        try:
            data = json.loads(content)
        except (json.JSONDecodeError, RecursionError):
            # RecursionError: nesting deeper than the interpreter's stack
            # ("[" * 200_000) escaped this handler and failed the request.
            # Try JSONL
            lines = [line.strip() for line in content.splitlines() if line.strip()]
            jsonl_total = len(lines)
            try:
                data = [json.loads(line) for line in lines[:1000]]
            except Exception as jsonl_err:
                # Not a bare `except Exception:` with no log
                # line at all — inconsistent with this file's other
                # fallback paths (CSV parse failure, file-type sniff
                # failure), which do log a warning. An operator watching
                # server logs had zero visibility into this degradation.
                logger.warning(
                    f"JSON/JSONL parse failed for {filename}, falling back "
                    f"to raw truncation: {type(jsonl_err).__name__}: {jsonl_err}"
                )
                truncated, was_cut = _truncate_to_budget(content, token_budget)
                return FileExtractionResult(
                    file_type="json", original_size_bytes=len(content.encode("utf-8", "surrogatepass")),
                    original_tokens=original_tokens,
                    extracted_tokens=count_tokens(truncated),
                    tokens_saved=original_tokens - count_tokens(truncated),
                    savings_pct=0.0, content=truncated,
                    summary="JSON parse failed, truncated",
                    strategy_used="fallback_truncation", was_truncated=was_cut,
                )

        parts = [f"File: {filename}"]
        schema = self._extract_schema(data, max_depth=4)
        parts.append("Schema:\n" + schema)

        if isinstance(data, list):
            if jsonl_total is not None and jsonl_total > len(data):
                # Only the first 1,000 lines are parsed. Reporting their
                # count as the file's length understated it silently.
                parts.append(f"Records: {jsonl_total:,} lines (first {len(data):,} analysed)")
            else:
                parts.append(f"Array length: {len(data):,} items")
            sample = data[:3]
            parts.append("First 3 items:\n" + json.dumps(sample, indent=2)[:800])
        elif isinstance(data, dict):
            parts.append(f"Top-level keys: {', '.join(list(data.keys())[:20])}")

        extracted = "\n\n".join(parts)
        extracted, was_truncated = _truncate_to_budget(extracted, token_budget)
        extracted_tokens = count_tokens(extracted)

        return FileExtractionResult(
            file_type="json",
            original_size_bytes=len(content.encode("utf-8", "surrogatepass")),
            original_tokens=original_tokens,
            extracted_tokens=extracted_tokens,
            tokens_saved=original_tokens - extracted_tokens,
            savings_pct=round((1 - extracted_tokens / max(1, original_tokens)) * 100, 1),
            content=extracted,
            summary=f"JSON: schema+sample → {extracted_tokens} tokens",
            strategy_used="schema+sample",
            was_truncated=was_truncated,
        )

    def _extract_schema(self, data, prefix="", max_depth=4, depth=0) -> str:
        if depth >= max_depth:
            return ""
        lines = []
        if isinstance(data, dict):
            for k, v in list(data.items())[:20]:
                path = f"{prefix}.{k}" if prefix else k
                type_name = type(v).__name__
                if isinstance(v, (dict, list)) and depth < max_depth - 1:
                    lines.append(f"  {path}: {type_name}")
                    lines.append(self._extract_schema(v, path, max_depth, depth + 1))
                else:
                    sample = str(v)[:40] if not isinstance(v, (dict, list)) else f"[{type_name}]"
                    lines.append(f"  {path}: {type_name} = {sample}")
        elif isinstance(data, list) and data:
            lines.append(f"  {prefix}[]: array({len(data)})")
            lines.append(self._extract_schema(data[0], f"{prefix}[]", max_depth, depth + 1))
        return "\n".join(line for line in lines if line)


# ── PDF extractor ─────────────────────────────────────────────────────────────

class PDFExtractor:
    """
    Strategy for PDF files.

    <ref: page-level chunking won NVIDIA's 2024 benchmarks with 0.648 accuracy>
    <ref: adaptive chunking aligned to logical topic boundaries hit 87% accuracy>

    We extract:
      1. Document metadata (title, author, page count)
      2. Table of contents / heading structure
      3. First N pages verbatim (usually has context + objectives)
      4. Last page (often has conclusions/next steps)
      5. Query-relevant pages if a query is provided
    """

    def extract(
        self,
        content_bytes: bytes,
        filename: str,
        token_budget: int = 2000,
        query: str = "",
    ) -> FileExtractionResult:
        original_tokens = count_tokens(content_bytes.decode("utf-8", errors="ignore"))

        def text_fallback(why: str) -> FileExtractionResult:
            text = content_bytes.decode("utf-8", errors="ignore")
            truncated, was_cut = _truncate_to_budget(text, token_budget)
            return FileExtractionResult(
                file_type="pdf", original_size_bytes=len(content_bytes),
                original_tokens=original_tokens,
                extracted_tokens=count_tokens(truncated),
                tokens_saved=original_tokens - count_tokens(truncated),
                savings_pct=0.0, content=truncated,
                summary=f"PDF ({why}, text fallback)",
                strategy_used="text_fallback", was_truncated=was_cut,
            )

        try:
            import pypdf  # type: ignore
        except ImportError:
            # No fallback to PyPDF2: it is unmaintained and carries the
            # crafted-PDF denial-of-service bugs pypdf has since fixed.
            # Without pypdf the bytes are read as text.
            return text_fallback("no parser")
        try:
            reader = pypdf.PdfReader(io.BytesIO(content_bytes))
            num_pages = len(reader.pages)
        except Exception as e:
            # A truncated or mislabelled file ("Stream has ended
            # unexpectedly") is the caller's input, not a server fault:
            # it used to fail /api/analyze with a 500. Read it as text.
            logger.warning("%s is not a readable PDF (%s: %s); reading it as text",
                           filename, type(e).__name__, e)
            return text_fallback("unreadable")

        parts = [f"File: {filename} | {num_pages} pages"]

        # Metadata
        meta: Mapping[str, object] = reader.metadata or {}
        if meta.get("/Title"):
            parts.append(f"Title: {meta['/Title']}")
        if meta.get("/Author"):
            parts.append(f"Author: {meta['/Author']}")

        # Extract page texts
        page_texts: list[str] = []
        for i, page in enumerate(reader.pages):
            try:
                page_texts.append(page.extract_text() or "")
            except Exception as e:
                # Non-fatal: one corrupted page shouldn't block extracting
                # the rest of the document. Logged (not silent) so a
                # document with many failing pages is at least visible —
                # Deliberately not a bare `except: pass`.
                logger.debug(f"Failed to extract text from page {i} of {filename}: {e}")
                page_texts.append("")

        # Per-page failures stay at debug (expected degradation), but a PDF
        # yielding no text at all produces an empty analysis and must be
        # visible at default log levels.
        if page_texts and not any(t.strip() for t in page_texts):
            logger.warning(
                f"No text extracted from ANY of {len(page_texts)} pages of "
                f"{filename} (scanned/image-only PDF, or extraction failing "
                f"on every page) — analysis will be near-empty"
            )

        # Heading structure (lines that look like headings)
        headings = self._extract_headings(page_texts)
        if headings:
            parts.append("Structure:\n" + "\n".join(headings[:20]))

        # Budget allocation
        budget_per_section = token_budget // 3

        # First 2 pages (intro/context)
        first_pages = "\n\n".join(page_texts[:2])
        first_trimmed, _ = _truncate_to_budget(first_pages, budget_per_section)
        if first_trimmed.strip():
            parts.append(f"[Pages 1-2]\n{first_trimmed}")

        # Query-relevant pages (if query provided)
        if query and len(page_texts) > 3:
            relevant = self._find_relevant_pages(page_texts, query, top_k=2)
            for page_num, page_text in relevant:
                trimmed, _ = _truncate_to_budget(page_text, budget_per_section // 2)
                if trimmed.strip():
                    parts.append(f"[Page {page_num + 1} — relevant to query]\n{trimmed}")

        # Last page (conclusions/next steps)
        if num_pages > 2:
            last_trimmed, _ = _truncate_to_budget(page_texts[-1], budget_per_section // 2)
            if last_trimmed.strip():
                parts.append(f"[Last page]\n{last_trimmed}")

        extracted = "\n\n".join(parts)
        extracted, was_truncated = _truncate_to_budget(extracted, token_budget)
        extracted_tokens = count_tokens(extracted)

        return FileExtractionResult(
            file_type="pdf",
            original_size_bytes=len(content_bytes),
            original_tokens=original_tokens,
            extracted_tokens=extracted_tokens,
            tokens_saved=original_tokens - extracted_tokens,
            savings_pct=round((1 - extracted_tokens / max(1, original_tokens)) * 100, 1),
            content=extracted,
            summary=f"PDF: {num_pages}pp → {extracted_tokens} tokens (structure+key pages)",
            strategy_used="structure+key_pages",
            was_truncated=was_truncated,
        )

    def _extract_headings(self, page_texts: list[str]) -> list[str]:
        headings = []
        heading_pattern = re.compile(
            r"^(?:\d+\.?\s+)?([A-Z][A-Z\s]{3,50}|[A-Z][a-z].{5,60})$", re.MULTILINE
        )
        for i, text in enumerate(page_texts[:50]):
            for m in heading_pattern.finditer(text):
                h = m.group(0).strip()
                if 10 < len(h) < 80:
                    headings.append(f"  p{i+1}: {h}")
        return headings[:25]

    def _find_relevant_pages(self, page_texts: list[str], query: str,
                             top_k: int = 2) -> list[tuple[int, str]]:
        query_words = set(query.lower().split())
        scored = []
        for i, text in enumerate(page_texts):
            if not text.strip():
                continue
            text_words = set(text.lower().split())
            overlap = len(query_words & text_words)
            scored.append((overlap, i, text))
        scored.sort(reverse=True)
        return [(i, text) for _, i, text in scored[:top_k]]


# ── Excel extractor ───────────────────────────────────────────────────────────

class ExcelExtractor:
    """
    Strategy for Excel files (.xlsx/.xls).

    Excel files have multiple sheets — each can be a separate dataset.
    We extract per-sheet summaries using the same CSV strategy.
    """

    # Rows per sheet handed to the CSV strategy; when the cap applies the
    # summary says so. Rows past it are counted, not kept.
    MAX_ROWS_PER_SHEET = 100_000
    # An .xlsx is a zip of XML. A few MB of it can inflate to gigabytes;
    # past this the workbook is refused before openpyxl expands anything.
    MAX_UNCOMPRESSED_BYTES = 1 << 30

    def extract(
        self,
        content_bytes: bytes,
        filename: str,
        token_budget: int = 800,
        query: str = "",
    ) -> FileExtractionResult:
        original_tokens = len(content_bytes) // 3  # rough estimate for binary

        try:
            import zipfile
            with zipfile.ZipFile(io.BytesIO(content_bytes)) as zf:
                inflated = sum(i.file_size for i in zf.infolist())
            if inflated > self.MAX_UNCOMPRESSED_BYTES:
                return FileExtractionResult(
                    file_type="excel", original_size_bytes=len(content_bytes),
                    original_tokens=original_tokens, extracted_tokens=30,
                    tokens_saved=max(0, original_tokens - 30), savings_pct=99.0,
                    content=(f"File: {filename}\nNot read: the workbook expands to "
                             f"{inflated / (1 << 30):.1f} GiB, over the "
                             f"{self.MAX_UNCOMPRESSED_BYTES >> 30} GiB limit."),
                    summary="Excel too large when expanded",
                    strategy_used="refused_oversize", was_truncated=True,
                )
        except zipfile.BadZipFile:
            pass  # openpyxl below reports the parse error
        try:
            import openpyxl  # type: ignore
            wb = openpyxl.load_workbook(io.BytesIO(content_bytes), read_only=True, data_only=True)
            sheet_names = wb.sheetnames
        except ImportError:
            return FileExtractionResult(
                file_type="excel", original_size_bytes=len(content_bytes),
                original_tokens=original_tokens, extracted_tokens=50,
                tokens_saved=original_tokens - 50, savings_pct=99.0,
                content=f"File: {filename}\nInstall openpyxl to extract Excel: pip install openpyxl",
                summary="Excel (openpyxl not installed)",
                strategy_used="install_hint", was_truncated=False,
            )
        except Exception as e:
            # Must not return a degraded result with no
            # server-side log line at all — the failure was visible only
            # to whoever read the API response's content/summary field,
            # not to an operator watching production logs.
            logger.warning(f"Excel parse failed for {filename}: {type(e).__name__}: {e}")
            return FileExtractionResult(
                file_type="excel", original_size_bytes=len(content_bytes),
                original_tokens=original_tokens, extracted_tokens=30,
                tokens_saved=original_tokens - 30, savings_pct=99.0,
                content=f"File: {filename}\nExcel parse error: {e}",
                summary="Excel parse error",
                strategy_used="error", was_truncated=False,
            )

        csv_extractor = CSVExtractor()
        parts = [f"File: {filename} | {len(sheet_names)} sheets: {', '.join(sheet_names)}"]
        budget_per_sheet = token_budget // max(1, len(sheet_names))

        all_results = []
        for sheet_name in sheet_names[:8]:  # max 8 sheets
            ws = wb[sheet_name]
            # Keep the header and the rows the CSV strategy will see; count
            # the rest so the summary can still give the sheet's true size.
            # list() held every row of a 400,000-row sheet in memory.
            rows_data: list = []
            extra_rows = 0
            for row in ws.iter_rows(values_only=True):
                if len(rows_data) <= self.MAX_ROWS_PER_SHEET:
                    rows_data.append(row)
                else:
                    extra_rows += 1
            if not rows_data or len(rows_data) < 2:
                parts.append(f"\n[Sheet: {sheet_name}] — empty")
                continue

            headers = [str(h) if h is not None else f"col_{i}"
                      for i, h in enumerate(rows_data[0])]
            csv_io = io.StringIO()
            writer = csv.writer(csv_io)
            writer.writerow(headers)
            for row in rows_data[1:1 + self.MAX_ROWS_PER_SHEET]:
                writer.writerow([str(c) if c is not None else "" for c in row])

            result = csv_extractor.extract(
                csv_io.getvalue(),
                f"{filename}[{sheet_name}]",
                token_budget=budget_per_sheet,
                sample_rows=3,
                query=query,
                rows_in_source=len(rows_data) - 1 + extra_rows,
            )
            parts.append(f"\n[Sheet: {sheet_name}]\n{result.content}")
            all_results.append(result)

        extracted = "\n".join(parts)
        extracted, was_truncated = _truncate_to_budget(extracted, token_budget)
        extracted_tokens = count_tokens(extracted)
        total_saved = original_tokens - extracted_tokens

        return FileExtractionResult(
            file_type="excel",
            original_size_bytes=len(content_bytes),
            original_tokens=original_tokens,
            extracted_tokens=extracted_tokens,
            tokens_saved=total_saved,
            savings_pct=round((1 - extracted_tokens / max(1, original_tokens)) * 100, 1),
            content=extracted,
            summary=f"Excel: {len(sheet_names)} sheets → {extracted_tokens} tokens",
            strategy_used="per_sheet_csv_strategy",
            was_truncated=was_truncated,
        )


# ── Text / Code extractor ─────────────────────────────────────────────────────

# Lines worth keeping from the middle of a long log.
_SIGNAL_LINE = re.compile(
    r"\b(?:error|exception|traceback|fatal|panic|fail(?:ed|ure)?|critical|"
    r"warn(?:ing)?|denied|refused|timed? ?out)\b", re.IGNORECASE)


class TextExtractor:
    """
    Strategy for plain text, markdown, and code files.

    For code: preserve structure (imports, class/function signatures, key logic)
    For text: preserve beginning + section headers + end
    """

    def extract(
        self,
        content: str,
        filename: str,
        token_budget: int = 2000,
        file_type: str = "text",
    ) -> FileExtractionResult:
        original_tokens = count_tokens(content)

        if original_tokens <= token_budget:
            return FileExtractionResult(
                file_type=file_type, original_size_bytes=len(content.encode("utf-8", "surrogatepass")),
                original_tokens=original_tokens, extracted_tokens=original_tokens,
                tokens_saved=0, savings_pct=0.0, content=content,
                summary=f"Text: fits in budget ({original_tokens} tokens)",
                strategy_used="passthrough", was_truncated=False,
            )

        if file_type == "code":
            extracted = self._extract_code_structure(content, token_budget)
        else:
            extracted = self._extract_text_structure(content, token_budget)

        extracted, was_truncated = _truncate_to_budget(extracted, token_budget)
        extracted_tokens = count_tokens(extracted)

        return FileExtractionResult(
            file_type=file_type, original_size_bytes=len(content.encode("utf-8", "surrogatepass")),
            original_tokens=original_tokens, extracted_tokens=extracted_tokens,
            tokens_saved=original_tokens - extracted_tokens,
            savings_pct=round((1 - extracted_tokens / max(1, original_tokens)) * 100, 1),
            content=extracted,
            summary=f"{file_type}: {original_tokens}→{extracted_tokens} tokens (structure-aware)",
            strategy_used="structure_aware_truncation",
            was_truncated=was_truncated,
        )

    def _extract_code_structure(self, content: str, budget: int) -> str:
        lines = content.split("\n")
        important: list[str] = []
        in_important = False

        for i, line in enumerate(lines):
            stripped = line.strip()
            # Always keep: imports, class/function defs, constants, decorators
            if (stripped.startswith(("import ", "from ", "def ", "class ", "async def ",
                                     "@", "const ", "let ", "var ", "function ",
                                     "export ", "module.exports", "type ", "interface "))
                    or re.match(r"^[A-Z_]{3,}\s*=", stripped)):
                important.append(line)
                in_important = True
            elif in_important and (stripped.startswith(('"""', "'''", "#")) or not stripped):
                important.append(line)
            else:
                in_important = False
                if i < 30 or i >= len(lines) - 10:  # always keep top + bottom
                    important.append(line)

        skeleton = "\n".join(important)
        if count_tokens(skeleton) < budget * 0.7:
            # Have room — add more content
            full_trimmed, _ = _truncate_to_budget(content, budget)
            return full_trimmed
        return skeleton

    def _extract_text_structure(self, content: str, budget: int) -> str:
        lines = content.split("\n")
        # Keep headings + first paragraph of each section
        result: list[str] = []
        heading_pattern = re.compile(r"^#{1,4}\s|^[A-Z].{0,60}:\s*$")

        # Always keep first 20 lines
        result.extend(lines[:20])

        # From the middle: headings, and the lines a reader of a log is
        # looking for. Keeping only the first 20 and last 10 lines dropped
        # every error in between — usually the one being asked about. The
        # middle excludes the tail, which used to be scanned here AND
        # appended below, and a file under 30 lines, whose head and tail
        # overlapped and came out twice.
        for line in lines[20:max(20, len(lines) - 10)]:
            if heading_pattern.match(line.strip()) or _SIGNAL_LINE.search(line):
                result.append(line)

        result.extend(lines[max(20, len(lines) - 10):])

        skeleton = "\n".join(result)
        if count_tokens(skeleton) > budget:
            skeleton, _ = _truncate_to_budget(skeleton, budget)
        return skeleton


# ── Master dispatcher ─────────────────────────────────────────────────────────

class FileIntelligence:
    """
    Main entry point. Auto-detects file type and applies correct strategy.

    Usage in app.py:
        fi = FileIntelligence()
        result = fi.process(content, filename, token_budget=500, query=user_query)
        # inject result.content into messages instead of raw content
        # log result.tokens_saved
    """

    def __init__(self):
        self._csv = CSVExtractor()
        self._json = JSONExtractor()
        self._pdf = PDFExtractor()
        self._excel = ExcelExtractor()
        self._text = TextExtractor()

    def process(
        self,
        content: bytes | str,
        filename: str,
        token_budget: int = 1000,
        query: str = "",
    ) -> FileExtractionResult:
        """
        Process any file. Returns extracted content within token_budget.

        Args:
            content: raw file bytes or text string
            filename: original filename (used for type detection)
            token_budget: max tokens to use for this file's content
            query: current user query (used for relevance-based extraction)
        """
        # surrogatepass: a lone surrogate is legal in the JSON a file arrives
        # in, and a plain encode raised on it before any extractor ran. The
        # decode below drops its bytes.
        content_bytes = (content if isinstance(content, bytes)
                         else content.encode("utf-8", "surrogatepass"))
        content_str = content_bytes.decode("utf-8", errors="ignore")

        file_type = detect_file_type(filename, content_bytes)

        logger.info(f"FileIntelligence: {filename} ({file_type}, "
                   f"{len(content_bytes):,} bytes, budget={token_budget})")

        if file_type == "csv":
            result = self._csv.extract(content_str, filename, token_budget, query=query)
        elif file_type == "tsv":
            result = self._csv.extract(content_str, filename, token_budget,
                                       delimiter="\t", query=query)
        elif file_type in ("json", "jsonl"):
            result = self._json.extract(content_str, filename, token_budget)
        elif file_type == "pdf":
            result = self._pdf.extract(content_bytes, filename, token_budget, query)
        elif file_type == "excel":
            result = self._excel.extract(content_bytes, filename, token_budget, query)
        elif file_type == "code":
            result = self._text.extract(content_str, filename, token_budget, "code")
        else:
            result = self._text.extract(content_str, filename, token_budget, "text")

        return self._enforce_budget(result, token_budget)

    @staticmethod
    def _enforce_budget(result: FileExtractionResult, token_budget: int) -> FileExtractionResult:
        """Final guarantee that the returned content fits token_budget.

        Each per-type extractor decides its own layout and sizes itself
        against the budget independently, and the log and code paths
        overshoot: they assemble a fixed set of sections (head lines, tail
        lines, signatures) and only then measure. Measured overshoot was
        ~5% at budget=200 and up to 5% at 500 — small per file, but
        `token_budget` is the entire contract of this module (the
        analyze_file MCP tool documents it as "Max tokens for the
        summary"), and several files in one request compound it.

        Enforcing it once here covers every strategy, including any added
        later, instead of relying on each extractor to re-derive the
        clamp correctly.
        """
        if token_budget <= 0 or result.extracted_tokens <= token_budget:
            return result

        # The trim marker is part of the returned content, so its own cost
        # comes out of the budget — appending it after trimming to exactly
        # the budget is what left the result marginally over.
        marker = "\n… [trimmed to fit token budget]"
        target = max(1, token_budget - count_tokens(marker))

        # Trim by characters proportionally, then re-measure; the
        # chars-per-token ratio varies by content, so re-check and shave
        # again rather than trusting a single estimate.
        content = result.content
        for _ in range(6):
            if count_tokens(content) <= target:
                break
            ratio = target / max(1, count_tokens(content))
            keep = max(1, int(len(content) * ratio * 0.95))
            content = content[:keep]
        content = content.rstrip() + marker

        actual = count_tokens(content)
        result.content = content
        result.extracted_tokens = actual
        result.tokens_saved = max(0, result.original_tokens - actual)
        result.savings_pct = round(
            result.tokens_saved / max(1, result.original_tokens) * 100, 1
        )
        result.was_truncated = True
        return result

    # A fence's language tag, as the file type it names. Anything not here is
    # read as text: the tag was turned into a filename extension, and
    # ```python became "attachment.python" — an unknown extension, so the
    # content was SNIFFED, found to contain commas, and summarised as a CSV
    # table. The code a user pasted to have fixed never reached the model.
    _FENCE_TYPES: ClassVar[dict[str, str]] = {
        "csv": "csv", "tsv": "tsv", "json": "json", "jsonl": "jsonl",
        "ndjson": "jsonl", "log": "text", "logs": "text", "text": "text",
        "txt": "text", "plaintext": "text", "md": "text", "markdown": "text",
        "xml": "text", "html": "text", "yaml": "text", "yml": "text", "toml": "text",
    }

    # Kinds of block that may be replaced by a summary. Code is not one of
    # them: a model asked about code needs the code, and a list of
    # signatures in its place is a different program. /api/analyze still
    # summarises code on request.
    _SUMMARISABLE = frozenset({"csv", "tsv", "json", "jsonl", "text"})

    # Replace a block only when the summary is at most this share of it.
    # Swapping 300 tokens of real rows for 250 tokens of statistics saves
    # almost nothing and loses every value the user might ask about.
    _MIN_SAVING_RATIO = 0.7

    def process_message_files(
        self,
        messages: list[dict],
        token_budget_per_file: int = 800,
        query: str = "",
        digest_current_turn: bool = False,
    ) -> tuple[list[dict], int]:
        """
        Replace large data blocks embedded in messages — a pasted CSV, a JSON
        dump, a long log — with a token-budgeted digest.

        A block is replaced only when all of these hold:
          - it is data or text, never code (see _SUMMARISABLE);
          - it is larger than the budget;
          - the digest is no more than _MIN_SAVING_RATIO of it.
        Otherwise the message goes through byte-identical. Every fenced block
        in a message is considered, not just the first.

        Returns (processed_messages, total_tokens_saved)
        """
        total_saved = 0
        processed = []
        # The new input — every message after the last assistant turn — is
        # what the question is ABOUT. Digesting it replaced code the user
        # asked about with a sample of it, and the model answered without
        # the line in question. Only older turns are digested.
        protect_from = len(messages)
        for idx in range(len(messages) - 1, -1, -1) if not digest_current_turn else ():
            if messages[idx].get("role") == "assistant":
                break
            protect_from = idx

        for idx, msg in enumerate(messages):
            content = msg.get("content", "")
            if idx >= protect_from:
                processed.append(msg)
                continue
            if (not isinstance(content, str) or len(content) < 500
                    or msg.get("role") == "tool" or msg.get("tool_calls")):
                processed.append(msg)
                continue

            new_content, saved = self._replace_blocks(content, token_budget_per_file, query)
            total_saved += saved
            processed.append(msg if saved <= 0 else {**msg, "content": new_content})

        return processed, total_saved

    def _replace_blocks(self, content: str, budget: int, query: str) -> tuple[str, int]:
        saved = 0
        pieces: list[str] = []
        pos = 0
        for m in re.finditer(r"```([\w+.-]*)[^\n]*\n([\s\S]*?)\n```", content):
            lang = (m.group(1) or "").lower()
            kind = self._FENCE_TYPES.get(lang, "code" if lang else "text")
            replacement, gained = self._digest(m.group(2), kind, budget, query,
                                               f"attachment.{lang or 'txt'}")
            pieces.append(content[pos:m.start()])
            pieces.append(replacement if gained > 0 else m.group(0))
            saved += max(0, gained)
            pos = m.end()
        if pieces:
            pieces.append(content[pos:])
            return "".join(pieces), saved

        # No fences: the whole message may be a pasted table.
        if self._looks_tabular(content):
            delim = "\t" if content.count("\t") > content.count(",") else ","
            kind = "tsv" if delim == "\t" else "csv"
            start = self._table_start(content, delim)
            pre, table = content[:start].rstrip("\n"), content[start:]
            replacement, gained = self._digest(table, kind, budget, query, f"inline_data.{kind}")
            if gained > 0:
                return (pre + "\n" if pre else "") + replacement, gained
        return content, 0

    def _digest(self, block: str, kind: str, budget: int, query: str,
                filename: str) -> tuple[str, int]:
        """(replacement text, tokens saved), or (block, 0) when the block
        must stay as it is."""
        if kind not in self._SUMMARISABLE:
            return block, 0
        original = count_tokens(block)
        if original <= budget:
            return block, 0
        name = {"csv": "data.csv", "tsv": "data.tsv", "json": "data.json",
                "jsonl": "data.jsonl"}.get(kind, filename if kind != "text" else "data.log")
        result = self.process(block, name, budget, query)
        if result.extracted_tokens > original * self._MIN_SAVING_RATIO:
            return block, 0
        text = f"[File: {filename} — {result.summary}]\n{result.content}"
        return text, original - count_tokens(text)

    @staticmethod
    def _table_start(content: str, delim: str) -> int:
        """Offset of the first line of the table, skipping a short intro."""
        offset = 0
        for line in content.split("\n")[:3]:
            if line.count(delim) >= (1 if delim == "\t" else 2):
                return offset
            offset += len(line) + 1
        return 0

    @staticmethod
    def _looks_tabular(content: str) -> bool:
        """A message that is a delimited table, not prose or code with
        commas in it.

        Requires 50+ lines and, over the first 20 table lines, one field
        count shared by at least 80% of them, with three or more fields.
        The old test was "two commas per line on average", which a page of
        function calls or of instructions ("open the file, edit it, then
        restart") passed, and both were summarised as CSV.
        """
        lines = [line for line in content.split("\n") if line.strip()]
        if len(lines) < 50:
            return False
        for delim in (",", "\t"):
            body = [line for line in lines[:23] if line.count(delim) >= 1][:20]
            if len(body) < 15:
                continue
            try:
                widths = [len(row) for row in csv.reader(body, delimiter=delim)]
            except csv.Error:
                continue
            common = max(set(widths), key=widths.count)
            if common < 3 or widths.count(common) < 0.8 * len(widths):
                continue
            # Fields of a table are values, not clauses. A numbered list of
            # instructions ("Step 4: open the file, edit the config, then
            # restart.") has a perfectly regular comma count too.
            fields = [f.strip() for row in csv.reader(body, delimiter=delim) for f in row]
            wordy = sum(1 for f in fields if len(f.split()) > 3)
            sentences = sum(1 for line in body if line.rstrip().endswith((".", "!", "?", ";")))
            if wordy <= 0.25 * len(fields) and sentences <= 0.5 * len(body):
                return True
        return False
