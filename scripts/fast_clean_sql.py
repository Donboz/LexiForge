#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LexiForge Deterministic SQL Fast-Clean Engine (Zero-API)
========================================================
Batch-safe, --dry-run safe PostgreSQL cleanup across all 12 Glossa languages:
  Phase 1A: Example metadata sync (BEFORE dedup/delete)
  Phase 1B: Example garbage removal
  Phase 1C: Context + language-aware Example dedup & stratified cap
  Phase 1D: Definition dedup (preserving votes/examples), junk cleanup & qualityScore
  Phase 1E: Term cross-field repair, TR phonology, Slavic transliteration,
            dirty headword cleanup/merge (with JSONL backup), orphan purge & slug backfill
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any
import uuid

import psycopg2
from psycopg2.extras import execute_values

LEXIFORGE_ROOT = Path(__file__).resolve().parent.parent
if str(LEXIFORGE_ROOT) not in sys.path:
    sys.path.insert(0, str(LEXIFORGE_ROOT))

from handlers.lexical_filter import (
    VALID_LANGS,
    VALID_REGISTER,
    compute_tr_vowel_harmony,
    extract_headword_metadata,
    normalize_conjugation_class,
    slugify_term,
    transliterate_cyrillic,
)

CYRILLIC_RE = "[\u0400-\u04FF]"
LATIN_RE = "[A-Za-z]"
PURE_PUNCT_NUM_RE = r"^[0-9[:punct:][:space:]]+$"
WHITESPACE_RUN_RE = r"\s+"
DIRTY_HEADWORD_RE = r"[|=()\[\]{}<>_*#@$%\\/~`]"
DIRTY_WS_RE = r"[\r\n\t]| {2,}"
EDGE_PUNCT_WS_RE = r"^[[:space:][:punct:]]|[[:space:][:punct:]]$"
ISBN_RE = r"\yisbn\y"

VALID_POS_ENUMS = {
    "NOUN",
    "VERB",
    "ADJECTIVE",
    "ADVERB",
    "PRONOUN",
    "PREPOSITION",
    "CONJUNCTION",
    "INTERJECTION",
    "ARTICLE",
    "NUMERAL",
    "PARTICLE",
    "PHRASE",
    "IDIOM",
    "PREFIX",
    "SUFFIX",
}

_EXAMPLE_QUALITY_ORDER = """
    (e."definitionId" IS NOT NULL) DESC,
    (e.translation IS NOT NULL AND char_length(btrim(e.translation)) >= 4) DESC,
    (position(lower(t.text) in lower(e.sentence)) > 0) DESC,
    (char_length(e.sentence) BETWEEN 18 AND 160) DESC,
    e."isAiGenerated" ASC,
    e."createdAt" ASC,
    e.id ASC
"""


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _maybe_commit(conn: psycopg2.extensions.connection, dry_run: bool) -> None:
    if not dry_run:
        conn.commit()


def _vacuum_table_safe(
    conn: Any,
    table_sql: str,
    dry_run: bool,
) -> None:
    """Run non-blocking VACUUM on real psycopg2 connections between heavy phases to keep disk flat."""
    if dry_run:
        return
    if not (hasattr(conn, "autocommit") and hasattr(conn, "set_session")):
        return
    try:
        conn.commit()
        prev_autocommit = conn.autocommit
        conn.autocommit = True
        try:
            with conn.cursor() as vcur:
                vcur.execute(f'VACUUM "{table_sql}"')
        finally:
            conn.autocommit = prev_autocommit
    except Exception as exc:
        print(f"[Fast Clean] Warning: VACUUM {table_sql} skipped: {exc}", flush=True)


def _iter_ctid_ranges(
    cur: psycopg2.extensions.cursor,
    table_sql: str,
    pages_per_chunk: int = 5000,
):
    """Yield sequential PostgreSQL Tid Range Scan windows covering the physical heap."""
    cur.execute(
        "SELECT GREATEST(relpages, (pg_relation_size(oid) / 8192)::int, 1) "
        "FROM pg_class WHERE relname = %s AND relkind = 'r'",
        (table_sql,),
    )
    row = cur.fetchone()
    if row is None:
        return
    max_pages = int(row[0] or 1)
    for p in range(0, max_pages + pages_per_chunk, pages_per_chunk):
        yield (f"({p},1)", f"({p + pages_per_chunk},1)")


def _iter_pk_chunks(
    cur: psycopg2.extensions.cursor,
    table_sql: str,
    chunk_size: int = 15000,
):
    """Linear O(N) primary-key cursor pagination over a table's B-tree pkey."""
    last_id = ""
    while True:
        cur.execute(
            f'SELECT id FROM "{table_sql}" WHERE id > %s ORDER BY id LIMIT %s',
            (last_id, chunk_size),
        )
        rows = cur.fetchall()
        if not rows:
            break
        ids = [row[0] for row in rows]
        last_id = ids[-1]
        yield ids


def _run_batched_update(
    cur: psycopg2.extensions.cursor,
    conn: psycopg2.extensions.connection,
    sql: str,
    params: tuple[Any, ...],
    dry_run: bool,
) -> int:
    total = 0
    while True:
        cur.execute(sql, params)
        rc = cur.rowcount or 0
        total += rc
        _maybe_commit(conn, dry_run)
        if rc == 0:
            break
    return total


def _delete_ids_in_batches(
    cur: psycopg2.extensions.cursor,
    conn: psycopg2.extensions.connection,
    table_sql: str,
    ids: list[str],
    batch_size: int,
    dry_run: bool,
) -> int:
    total = 0
    for i in range(0, len(ids), batch_size):
        chunk = ids[i : i + batch_size]
        cur.execute(f'DELETE FROM "{table_sql}" WHERE id = ANY(%s)', (chunk,))
        total += cur.rowcount or 0
        _maybe_commit(conn, dry_run)
    return total


def _load_database_url(env_path: Path | None = None) -> str:
    if os.environ.get("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    candidates: list[Path] = []
    if env_path:
        candidates.append(env_path)
    candidates.extend([
        Path("/root/Glossa/.env"),
        LEXIFORGE_ROOT / ".env",
        Path.cwd() / ".env",
    ])
    for path in candidates:
        if path.exists():
            for raw_line in path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == "DATABASE_URL":
                    val = v.strip()
                    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                        val = val[1:-1]
                    if val:
                        return val
    raise RuntimeError("DATABASE_URL not found in environment or .env files.")


def _backup_terms_jsonl(
    cur: psycopg2.extensions.cursor,
    term_ids: list[str],
    backup_fh: Any,
    reason: str,
) -> None:
    if not backup_fh or not term_ids:
        return
    cur.execute(
        'SELECT id, to_jsonb(t) FROM "Term" t WHERE id = ANY(%s)',
        (term_ids,),
    )
    terms_by_id = {row[0]: row[1] for row in cur.fetchall()}

    defs_by_term: dict[str, list[Any]] = {tid: [] for tid in term_ids}
    cur.execute(
        'SELECT "termId", to_jsonb(d) FROM "Definition" d WHERE "termId" = ANY(%s)',
        (term_ids,),
    )
    for tid, payload in cur.fetchall():
        defs_by_term.setdefault(tid, []).append(payload)

    exs_by_term: dict[str, list[Any]] = {tid: [] for tid in term_ids}
    cur.execute(
        'SELECT "termId", to_jsonb(e) FROM "Example" e WHERE "termId" = ANY(%s)',
        (term_ids,),
    )
    for tid, payload in cur.fetchall():
        exs_by_term.setdefault(tid, []).append(payload)

    glos_by_term: dict[str, list[Any]] = {tid: [] for tid in term_ids}
    cur.execute(
        'SELECT "termId", to_jsonb(g) FROM "GlossaryEntry" g WHERE "termId" = ANY(%s)',
        (term_ids,),
    )
    for tid, payload in cur.fetchall():
        glos_by_term.setdefault(tid, []).append(payload)

    for tid in term_ids:
        term_payload = terms_by_id.get(tid)
        if term_payload is None:
            continue
        record = {
            "reason": reason,
            "term": term_payload,
            "definitions": defs_by_term.get(tid, []),
            "examples": exs_by_term.get(tid, []),
            "glossaryEntries": glos_by_term.get(tid, []),
        }
        backup_fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    backup_fh.flush()


def _purge_term_tx(cur: psycopg2.extensions.cursor, term_id: str) -> None:
    cur.execute('UPDATE "Term" SET "parentTermId" = NULL WHERE "parentTermId" = %s', (term_id,))
    cur.execute('DELETE FROM "GlossaryEntry" WHERE "termId" = %s', (term_id,))
    cur.execute('DELETE FROM "Example" WHERE "termId" = %s', (term_id,))
    cur.execute('DELETE FROM "Definition" WHERE "termId" = %s', (term_id,))
    cur.execute('DELETE FROM "Term" WHERE id = %s', (term_id,))


def build_unique_slug_tx(
    cur: psycopg2.extensions.cursor,
    lang: str,
    text: str,
    exclude_id: str | None = None,
) -> str:
    """Build a collision-free SEO slug within (lang, slug) using slugify_term."""
    base = slugify_term(text, lang) or "term"
    like_prefix = f"{_escape_like(base)}-%"
    if exclude_id is not None:
        cur.execute(
            """
            SELECT slug FROM "Term"
            WHERE lang = %s
              AND (slug = %s OR slug LIKE %s ESCAPE '\\')
              AND id <> %s
            """,
            (lang, base, like_prefix, exclude_id),
        )
    else:
        cur.execute(
            """
            SELECT slug FROM "Term"
            WHERE lang = %s
              AND (slug = %s OR slug LIKE %s ESCAPE '\\')
            """,
            (lang, base, like_prefix),
        )
    existing: set[str] = set()
    for row in cur.fetchall():
        val = row["slug"] if isinstance(row, dict) else row[0]
        if val:
            existing.add(val)
    if base not in existing:
        return base
    suffix = 2
    while True:
        candidate = f"{base}-{suffix}"
        if candidate not in existing:
            return candidate
        suffix += 1


def merge_term_into_tx(
    cur: psycopg2.extensions.cursor,
    source_id: str,
    target_id: str,
    target_lang: str | None = None,
) -> None:
    """Safely merge source_id into target_id and delete source_id."""
    if source_id == target_id:
        return

    cur.execute(
        'UPDATE "Definition" SET "termId" = %s, "updatedAt" = NOW() WHERE "termId" = %s',
        (target_id, source_id),
    )
    if target_lang:
        cur.execute(
            'UPDATE "Example" SET "termId" = %s, "sourceLang" = %s WHERE "termId" = %s',
            (target_id, target_lang, source_id),
        )
    else:
        cur.execute(
            'UPDATE "Example" SET "termId" = %s WHERE "termId" = %s',
            (target_id, source_id),
        )
    cur.execute(
        'UPDATE "GlossaryEntry" SET "termId" = %s WHERE "termId" = %s',
        (target_id, source_id),
    )
    # Reassign child compound terms while avoiding self-cycles on target_id
    cur.execute(
        'UPDATE "Term" SET "parentTermId" = %s WHERE "parentTermId" = %s AND id <> %s',
        (target_id, source_id, target_id),
    )
    cur.execute(
        'UPDATE "Term" SET "parentTermId" = NULL WHERE "parentTermId" = %s AND id = %s',
        (source_id, target_id),
    )
    # Post.termId is @unique: reassign only when target does not already own a Post
    cur.execute('SELECT 1 FROM "Post" WHERE "termId" = %s LIMIT 1', (target_id,))
    target_has_post = cur.fetchone() is not None
    if not target_has_post:
        cur.execute(
            'UPDATE "Post" SET "termId" = %s WHERE "termId" = %s',
            (target_id, source_id),
        )
    else:
        cur.execute(
            'UPDATE "Post" SET "termId" = NULL WHERE "termId" = %s',
            (source_id,),
        )
    cur.execute('DELETE FROM "Term" WHERE id = %s', (source_id,))


def _phase_1a_example_metadata_sync(
    cur: psycopg2.extensions.cursor,
    conn: psycopg2.extensions.connection,
    *,
    batch_size: int,
    dry_run: bool,
    stats: dict[str, int],
) -> None:
    print("[Fast Clean] Phase 1a: syncing Example metadata & aligning MEDICINE -> MEDICAL...", flush=True)
    sync_src = 0
    sync_dom = 0
    align_med_ex = 0
    sync_lvl = 0
    chunks_done = 0
    updated_since_vacuum = 0

    for tid_start, tid_end in _iter_ctid_ranges(cur, "Example", pages_per_chunk=5000):
        chunks_done += 1
        cur.execute(
            """
            WITH calc AS (
                SELECT e.id,
                       (e."sourceLang" IS NULL OR e."sourceLang" <> t.lang) AS chg_src,
                       t.lang AS new_src,
                       (e.domain = 'GENERAL'::"Domain" AND d.domain IS NOT NULL AND d.domain <> 'GENERAL'::"Domain") AS chg_dom,
                       (e.domain = 'MEDICINE'::"Domain" OR (e.domain = 'GENERAL'::"Domain" AND d.domain = 'MEDICINE'::"Domain")) AS chg_med,
                       CASE
                           WHEN e.domain = 'MEDICINE'::"Domain" THEN 'MEDICAL'::"Domain"
                           WHEN e.domain = 'GENERAL'::"Domain" AND d.domain IS NOT NULL AND d.domain <> 'GENERAL'::"Domain"
                               THEN CASE WHEN d.domain = 'MEDICINE'::"Domain" THEN 'MEDICAL'::"Domain" ELSE d.domain END
                           ELSE e.domain
                       END AS new_dom,
                       (e.level = 'UNKNOWN'::"LanguageLevel" AND t.level <> 'UNKNOWN'::"LanguageLevel") AS chg_lvl,
                       CASE
                           WHEN e.level = 'UNKNOWN'::"LanguageLevel" AND t.level <> 'UNKNOWN'::"LanguageLevel"
                               THEN t.level
                           ELSE e.level
                       END AS new_lvl
                FROM "Example" e
                JOIN "Term" t ON t.id = e."termId"
                LEFT JOIN "Definition" d ON d.id = e."definitionId"
                WHERE e.ctid >= %s::tid AND e.ctid < %s::tid
            ),
            upd AS (
                UPDATE "Example" e
                SET "sourceLang" = c.new_src,
                    domain = c.new_dom,
                    level = c.new_lvl
                FROM calc c
                WHERE e.id = c.id
                  AND (c.chg_src OR c.chg_dom OR c.chg_med OR c.chg_lvl)
                RETURNING c.chg_src, c.chg_dom, c.chg_med, c.chg_lvl
            )
            SELECT COUNT(*) FILTER (WHERE chg_src),
                   COUNT(*) FILTER (WHERE chg_dom),
                   COUNT(*) FILTER (WHERE chg_med),
                   COUNT(*) FILTER (WHERE chg_lvl),
                   COUNT(*)
            FROM upd
            """,
            (tid_start, tid_end),
        )
        row = cur.fetchone()
        if row:
            sync_src += int(row[0] or 0)
            sync_dom += int(row[1] or 0)
            align_med_ex += int(row[2] or 0)
            sync_lvl += int(row[3] or 0)
            updated_since_vacuum += int(row[4] or 0)
        _maybe_commit(conn, dry_run)
        if updated_since_vacuum >= 1_000_000:
            _vacuum_table_safe(conn, "Example", dry_run)
            updated_since_vacuum = 0
        if chunks_done % 10 == 0:
            print(
                f"[Fast Clean] Phase 1a progress: chunks={chunks_done} src={sync_src} dom={sync_dom} med={align_med_ex} lvl={sync_lvl}",
                flush=True,
            )

    if updated_since_vacuum > 0:
        _vacuum_table_safe(conn, "Example", dry_run)

    stats["1a_sync_example_source_lang"] = sync_src
    stats["1a_sync_example_domain_from_def"] = sync_dom
    stats["1a_align_medicine_example"] = align_med_ex
    stats["1a_sync_example_level_from_term"] = sync_lvl

    # Align MEDICINE -> MEDICAL across Definition and Term (indexed by domain)
    stats["1a_align_medicine_definition"] = _run_batched_update(
        cur,
        conn,
        """
        UPDATE "Definition"
        SET domain = 'MEDICAL'::"Domain",
            "updatedAt" = NOW()
        WHERE id IN (
            SELECT id FROM "Definition"
            WHERE domain = 'MEDICINE'::"Domain"
            LIMIT %s
        )
        """,
        (batch_size,),
        dry_run,
    )
    stats["1a_align_medicine_term"] = _run_batched_update(
        cur,
        conn,
        """
        UPDATE "Term"
        SET "primaryDomain" = 'MEDICAL'::"Domain",
            "updatedAt" = NOW()
        WHERE id IN (
            SELECT id FROM "Term"
            WHERE "primaryDomain" = 'MEDICINE'::"Domain"
            LIMIT %s
        )
        """,
        (batch_size,),
        dry_run,
    )
    print(
        f"[Fast Clean] Phase 1a done: src={sync_src} dom={sync_dom} med_ex={align_med_ex} "
        f"med_def={stats['1a_align_medicine_definition']} med_term={stats['1a_align_medicine_term']} lvl={sync_lvl}",
        flush=True,
    )


def _phase_1b_example_garbage_removal(
    cur: psycopg2.extensions.cursor,
    conn: psycopg2.extensions.connection,
    *,
    batch_size: int,
    dry_run: bool,
    stats: dict[str, int],
) -> None:
    print("[Fast Clean] Phase 1b: removing garbage Examples...", flush=True)
    del_self = 0
    del_same_lang = 0
    del_short = 0
    chunks_done = 0

    for tid_start, tid_end in _iter_ctid_ranges(cur, "Example", pages_per_chunk=5000):
        chunks_done += 1
        cur.execute(
            """
            WITH targets AS (
                SELECT id,
                       CASE
                           WHEN lower(btrim(sentence)) = lower(btrim(COALESCE(translation, ''))) THEN 'self'
                           WHEN "sourceLang" IS NOT NULL
                                AND "translationLang" IS NOT NULL
                                AND "sourceLang" = "translationLang" THEN 'same_lang'
                           WHEN char_length(btrim(sentence)) < 4 OR btrim(sentence) ~ %s THEN 'short'
                           ELSE NULL
                       END AS reason
                FROM "Example"
                WHERE ctid >= %s::tid AND ctid < %s::tid
            ),
            del AS (
                DELETE FROM "Example" e
                USING targets t
                WHERE e.id = t.id
                  AND t.reason IS NOT NULL
                RETURNING t.reason
            )
            SELECT COUNT(*) FILTER (WHERE reason = 'self'),
                   COUNT(*) FILTER (WHERE reason = 'same_lang'),
                   COUNT(*) FILTER (WHERE reason = 'short')
            FROM del
            """,
            (PURE_PUNCT_NUM_RE, tid_start, tid_end),
        )
        row = cur.fetchone()
        if row:
            del_self += int(row[0] or 0)
            del_same_lang += int(row[1] or 0)
            del_short += int(row[2] or 0)
        _maybe_commit(conn, dry_run)
        if chunks_done % 10 == 0:
            print(
                f"[Fast Clean] Phase 1b scan progress: chunks={chunks_done} self={del_self} same_lang={del_same_lang} short={del_short}",
                flush=True,
            )

    # 4. Untranslated row when a translated row exists for same (termId, norm_sentence) — Term-chunked
    del_untrans_dup = 0
    for term_ids in _iter_pk_chunks(cur, "Term", 15000):
        cur.execute(
            """
            DELETE FROM "Example" e
            WHERE e."termId" = ANY(%s)
              AND (e.translation IS NULL OR btrim(e.translation) = '')
              AND EXISTS (
                SELECT 1
                FROM "Example" e2
                WHERE e2."termId" = e."termId"
                  AND lower(btrim(regexp_replace(e2.sentence, %s, ' ', 'g')))
                      = lower(btrim(regexp_replace(e.sentence, %s, ' ', 'g')))
                  AND e2.translation IS NOT NULL
                  AND btrim(e2.translation) <> ''
              )
            """,
            (term_ids, WHITESPACE_RUN_RE, WHITESPACE_RUN_RE),
        )
        del_untrans_dup += cur.rowcount or 0
        _maybe_commit(conn, dry_run)

    stats["1b_del_example_self_translation"] = del_self
    stats["1b_del_example_same_lang"] = del_same_lang
    stats["1b_del_example_short_or_punct"] = del_short
    stats["1b_del_example_untranslated_dup"] = del_untrans_dup
    _vacuum_table_safe(conn, "Example", dry_run)
    print(
        f"[Fast Clean] Phase 1b done: self={del_self} same_lang={del_same_lang} short={del_short} untrans_dup={del_untrans_dup}",
        flush=True,
    )


def _phase_1c_example_dedup_and_cap(
    cur: psycopg2.extensions.cursor,
    conn: psycopg2.extensions.connection,
    *,
    max_examples_domain: int,
    max_examples_general: int,
    batch_size: int,
    dry_run: bool,
    stats: dict[str, int],
) -> None:
    print("[Fast Clean] Phase 1c: deduplicating and capping Examples per Term chunk...", flush=True)
    del_exact = 0
    del_gen_shadow = 0
    del_over_cap = 0
    chunk_num = 0
    terms_done = 0

    for term_ids in _iter_pk_chunks(cur, "Term", 15000):
        chunk_num += 1
        terms_done += len(term_ids)

        # 1. Dedup within (termId, COALESCE(translationLang, ''), domain, norm_sentence)
        cur.execute(
            f"""
            WITH ranked AS (
                SELECT e.id,
                       ROW_NUMBER() OVER (
                           PARTITION BY e."termId",
                                        COALESCE(e."translationLang", ''),
                                        e.domain,
                                        lower(btrim(regexp_replace(e.sentence, %s, ' ', 'g')))
                           ORDER BY {_EXAMPLE_QUALITY_ORDER}
                       ) AS rn
                FROM "Example" e
                JOIN "Term" t ON t.id = e."termId"
                WHERE e."termId" = ANY(%s)
            )
            DELETE FROM "Example"
            WHERE id IN (SELECT id FROM ranked WHERE rn > 1)
            """,
            (WHITESPACE_RUN_RE, term_ids),
        )
        del_exact += cur.rowcount or 0

        # 2. Specialized Domain > GENERAL for same (termId, COALESCE(translationLang, ''), norm_sentence)
        cur.execute(
            """
            DELETE FROM "Example" e
            WHERE e."termId" = ANY(%s)
              AND e.domain = 'GENERAL'::"Domain"
              AND EXISTS (
                  SELECT 1
                  FROM "Example" e2
                  WHERE e2."termId" = e."termId"
                    AND COALESCE(e2."translationLang", '') = COALESCE(e."translationLang", '')
                    AND e2.domain <> 'GENERAL'::"Domain"
                    AND lower(btrim(regexp_replace(e2.sentence, %s, ' ', 'g')))
                        = lower(btrim(regexp_replace(e.sentence, %s, ' ', 'g')))
              )
            """,
            (term_ids, WHITESPACE_RUN_RE, WHITESPACE_RUN_RE),
        )
        del_gen_shadow += cur.rowcount or 0

        # 3. Stratified cap per (termId, COALESCE(translationLang, ''), domain)
        cur.execute(
            f"""
            WITH with_def_rn AS (
                SELECT e.id,
                       e."termId",
                       COALESCE(e."translationLang", '') AS tlang,
                       e.domain,
                       CASE
                           WHEN e."definitionId" IS NOT NULL THEN
                               ROW_NUMBER() OVER (
                                   PARTITION BY e."termId",
                                                COALESCE(e."translationLang", ''),
                                                e.domain,
                                                e."definitionId"
                                   ORDER BY {_EXAMPLE_QUALITY_ORDER}
                               )
                           ELSE 999999
                       END AS def_rn,
                       (e."definitionId" IS NOT NULL) AS has_def,
                       (e.translation IS NOT NULL AND char_length(btrim(e.translation)) >= 4) AS has_trans,
                       (position(lower(t.text) in lower(e.sentence)) > 0) AS has_term,
                       (char_length(e.sentence) BETWEEN 18 AND 160) AS good_len,
                       e."isAiGenerated",
                       e."createdAt"
                FROM "Example" e
                JOIN "Term" t ON t.id = e."termId"
                WHERE e."termId" = ANY(%s)
            ),
            ranked AS (
                SELECT id,
                       domain,
                       ROW_NUMBER() OVER (
                           PARTITION BY "termId", tlang, domain
                           ORDER BY (CASE WHEN def_rn = 1 THEN 0 ELSE 1 END),
                                    has_def DESC,
                                    has_trans DESC,
                                    has_term DESC,
                                    good_len DESC,
                                    "isAiGenerated" ASC,
                                    "createdAt" ASC,
                                    id ASC
                       ) AS dom_rn
                FROM with_def_rn
            )
            DELETE FROM "Example"
            WHERE id IN (
                SELECT id FROM ranked
                WHERE (domain <> 'GENERAL'::"Domain" AND dom_rn > %s)
                   OR (domain = 'GENERAL'::"Domain" AND dom_rn > %s)
            )
            """,
            (term_ids, max_examples_domain, max_examples_general),
        )
        del_over_cap += cur.rowcount or 0
        _maybe_commit(conn, dry_run)

        if chunk_num % 5 == 0:
            print(
                f"[Fast Clean] Phase 1c progress: terms={terms_done} exact_dup={del_exact} gen_shadow={del_gen_shadow} over_cap={del_over_cap}",
                flush=True,
            )

    stats["1c_del_example_exact_dup"] = del_exact
    stats["1c_del_example_general_shadowed_by_domain"] = del_gen_shadow
    stats["1c_del_example_over_cap"] = del_over_cap
    _vacuum_table_safe(conn, "Example", dry_run)
    print(
        f"[Fast Clean] Phase 1c done: exact_dup={del_exact} gen_shadow={del_gen_shadow} over_cap={del_over_cap}",
        flush=True,
    )


def _phase_1d_definition_cleanup(
    cur: psycopg2.extensions.cursor,
    conn: psycopg2.extensions.connection,
    *,
    batch_size: int,
    dry_run: bool,
    stats: dict[str, int],
) -> None:
    print("[Fast Clean] Phase 1d: deduplicating & scoring Definitions...", flush=True)
    def_repointed_examples = 0
    def_migrated_votes = 0
    def_deleted = 0
    dedup_chunks = 0

    # 1. Dedup (termId, language, normalized meaning) per Term chunk (uses Definition_termId_idx)
    for term_ids in _iter_pk_chunks(cur, "Term", 15000):
        dedup_chunks += 1
        cur.execute(
            """
            WITH vote_counts AS (
                SELECT v."definitionId", COUNT(*) AS cnt
                FROM "Vote" v
                JOIN "Definition" d0 ON d0.id = v."definitionId"
                WHERE d0."termId" = ANY(%s)
                GROUP BY v."definitionId"
            ),
            ranked AS (
                SELECT d.id,
                       FIRST_VALUE(d.id) OVER (
                           PARTITION BY d."termId",
                                        d.language,
                                        lower(btrim(regexp_replace(d.meaning, %s, ' ', 'g')))
                           ORDER BY (d.domain <> 'GENERAL'::"Domain") DESC,
                                    (NULLIF(btrim(COALESCE(d."usageNote", '')), '') IS NOT NULL
                                     OR NULLIF(btrim(COALESCE(d.context, '')), '') IS NOT NULL) DESC,
                                    COALESCE(vc.cnt, 0) DESC,
                                    d."isApproved" DESC,
                                    d."createdAt" ASC,
                                    d.id ASC
                       ) AS winner_id,
                       ROW_NUMBER() OVER (
                           PARTITION BY d."termId",
                                        d.language,
                                        lower(btrim(regexp_replace(d.meaning, %s, ' ', 'g')))
                           ORDER BY (d.domain <> 'GENERAL'::"Domain") DESC,
                                    (NULLIF(btrim(COALESCE(d."usageNote", '')), '') IS NOT NULL
                                     OR NULLIF(btrim(COALESCE(d.context, '')), '') IS NOT NULL) DESC,
                                    COALESCE(vc.cnt, 0) DESC,
                                    d."isApproved" DESC,
                                    d."createdAt" ASC,
                                    d.id ASC
                       ) AS rn
                FROM "Definition" d
                LEFT JOIN vote_counts vc ON vc."definitionId" = d.id
                WHERE d."termId" = ANY(%s)
            )
            SELECT id, winner_id
            FROM ranked
            WHERE rn > 1
            """,
            (term_ids, WHITESPACE_RUN_RE, WHITESPACE_RUN_RE, term_ids),
        )
        loser_pairs = cur.fetchall()
        for i in range(0, len(loser_pairs), batch_size):
            chunk = loser_pairs[i : i + batch_size]
            loser_ids = [row[0] for row in chunk]
            winner_map = {row[0]: row[1] for row in chunk}

            execute_values(
                cur,
                """
                UPDATE "Example" e
                SET "definitionId" = v.winner_id
                FROM (VALUES %s) AS v(loser_id, winner_id)
                WHERE e."definitionId" = v.loser_id
                """,
                chunk,
                page_size=1000,
            )
            def_repointed_examples += cur.rowcount or 0

            cur.execute(
                """
                SELECT "definitionId", value, "userId", "createdAt"
                FROM "Vote"
                WHERE "definitionId" = ANY(%s)
                """,
                (loser_ids,),
            )
            vote_rows = [
                (str(uuid.uuid4()), val, user_id, winner_map[def_id], created_at)
                for def_id, val, user_id, created_at in cur.fetchall()
                if def_id in winner_map
            ]
            if vote_rows:
                execute_values(
                    cur,
                    """
                    INSERT INTO "Vote" (id, value, "userId", "definitionId", "createdAt")
                    VALUES %s
                    ON CONFLICT ("userId", "definitionId") DO NOTHING
                    """,
                    vote_rows,
                    page_size=1000,
                )
                def_migrated_votes += cur.rowcount or 0
                cur.execute('DELETE FROM "Vote" WHERE "definitionId" = ANY(%s)', (loser_ids,))

            cur.execute('DELETE FROM "Definition" WHERE id = ANY(%s)', (loser_ids,))
            def_deleted += cur.rowcount or 0
        _maybe_commit(conn, dry_run)
        if dedup_chunks % 5 == 0:
            print(
                f"[Fast Clean] Phase 1d dedup progress: chunks={dedup_chunks} deleted={def_deleted} repointed={def_repointed_examples}",
                flush=True,
            )

    stats["1d_repointed_examples_from_def_dedup"] = def_repointed_examples
    stats["1d_migrated_votes_from_def_dedup"] = def_migrated_votes
    stats["1d_del_definition_dup"] = def_deleted
    print(f"[Fast Clean] Phase 1d dedup done: deleted={def_deleted} repointed={def_repointed_examples}", flush=True)

    # 2 & 3. Single Tid Range Scan pass over Definition for self-echo/empty delete, whitespace norm, and qualityScore=0 backfill
    del_self_echo = 0
    del_empty_short = 0
    norm_ws = 0
    qscore_filled = 0
    scan_chunks = 0
    updated_defs_since_vacuum = 0

    for tid_start, tid_end in _iter_ctid_ranges(cur, "Definition", pages_per_chunk=5000):
        scan_chunks += 1

        cur.execute(
            """
            WITH targets AS (
                SELECT d.id,
                       CASE
                           WHEN d.language = t.lang
                                AND lower(btrim(regexp_replace(d.meaning, %s, ' ', 'g'))) = lower(btrim(t.text))
                               THEN 'self_echo'
                           WHEN char_length(btrim(regexp_replace(d.meaning, %s, ' ', 'g'))) <= 1
                               THEN 'empty_short'
                           ELSE NULL
                       END AS reason
                FROM "Definition" d
                JOIN "Term" t ON t.id = d."termId"
                WHERE d.ctid >= %s::tid AND d.ctid < %s::tid
            ),
            del AS (
                DELETE FROM "Definition" d
                USING targets tg
                WHERE d.id = tg.id
                  AND tg.reason IS NOT NULL
                RETURNING tg.reason
            )
            SELECT COUNT(*) FILTER (WHERE reason = 'self_echo'),
                   COUNT(*) FILTER (WHERE reason = 'empty_short')
            FROM del
            """,
            (WHITESPACE_RUN_RE, WHITESPACE_RUN_RE, tid_start, tid_end),
        )
        drow = cur.fetchone()
        if drow:
            del_self_echo += int(drow[0] or 0)
            del_empty_short += int(drow[1] or 0)

        cur.execute(
            """
            WITH calc AS (
                SELECT d.id,
                       (d.meaning ~ %s OR d.meaning <> btrim(d.meaning)) AS chg_ws,
                       CASE
                           WHEN d.meaning ~ %s OR d.meaning <> btrim(d.meaning)
                               THEN btrim(regexp_replace(d.meaning, %s, ' ', 'g'))
                           ELSE d.meaning
                       END AS new_meaning,
                       (d."qualityScore" = 0) AS chg_qs,
                       CASE
                           WHEN d."qualityScore" = 0 THEN
                               LEAST(
                                   100,
                                   50
                                   + CASE WHEN d.domain <> 'GENERAL'::"Domain" THEN 15 ELSE 0 END
                                   + CASE WHEN (NULLIF(btrim(COALESCE(d.context, '')), '') IS NOT NULL
                                                OR NULLIF(btrim(COALESCE(d."usageNote", '')), '') IS NOT NULL)
                                          THEN 10 ELSE 0 END
                                   + CASE WHEN EXISTS (
                                       SELECT 1 FROM "Example" e WHERE e."definitionId" = d.id
                                     ) THEN 15 ELSE 0 END
                                   + CASE WHEN d.register <> 'NEUTRAL'::"Register" THEN 5 ELSE 0 END
                                   + CASE WHEN EXISTS (
                                       SELECT 1 FROM "Vote" v WHERE v."definitionId" = d.id AND v.value > 0
                                     ) THEN 5 ELSE 0 END
                               )
                           ELSE d."qualityScore"
                       END AS new_qs
                FROM "Definition" d
                WHERE d.ctid >= %s::tid AND d.ctid < %s::tid
            ),
            upd AS (
                UPDATE "Definition" d
                SET meaning = c.new_meaning,
                    "qualityScore" = c.new_qs,
                    "updatedAt" = CASE WHEN c.chg_ws THEN NOW() ELSE d."updatedAt" END
                FROM calc c
                WHERE d.id = c.id
                  AND (c.chg_ws OR c.chg_qs)
                RETURNING c.chg_ws, c.chg_qs
            )
            SELECT COUNT(*) FILTER (WHERE chg_ws),
                   COUNT(*) FILTER (WHERE chg_qs),
                   COUNT(*)
            FROM upd
            """,
            (DIRTY_WS_RE, DIRTY_WS_RE, WHITESPACE_RUN_RE, tid_start, tid_end),
        )
        urow = cur.fetchone()
        if urow:
            norm_ws += int(urow[0] or 0)
            qscore_filled += int(urow[1] or 0)
            updated_defs_since_vacuum += int(urow[2] or 0)

        _maybe_commit(conn, dry_run)
        if updated_defs_since_vacuum >= 1_000_000:
            _vacuum_table_safe(conn, "Definition", dry_run)
            updated_defs_since_vacuum = 0
        if scan_chunks % 5 == 0:
            print(
                f"[Fast Clean] Phase 1d scan progress: chunks={scan_chunks} qscore={qscore_filled} self_echo={del_self_echo} empty={del_empty_short} ws={norm_ws}",
                flush=True,
            )

    if updated_defs_since_vacuum > 0:
        _vacuum_table_safe(conn, "Definition", dry_run)

    stats["1d_del_definition_self_echo"] = del_self_echo
    stats["1d_del_definition_empty_or_short"] = del_empty_short
    stats["1d_norm_definition_whitespace"] = norm_ws
    stats["1d_backfill_definition_quality_score"] = qscore_filled
    print(
        f"[Fast Clean] Phase 1d done: self_echo={del_self_echo} empty={del_empty_short} ws={norm_ws} qscore={qscore_filled}",
        flush=True,
    )


def _apply_extracted_metadata_to_defs(
    cur: psycopg2.extensions.cursor,
    term_id: str,
    register: str | None,
    context_tags: list[str],
    usage_note: str | None,
) -> None:
    if register and register in VALID_REGISTER and register != "NEUTRAL":
        cur.execute(
            """
            UPDATE "Definition"
            SET register = %s::"Register",
                "updatedAt" = NOW()
            WHERE "termId" = %s
              AND register = 'NEUTRAL'::"Register"
            """,
            (register, term_id),
        )
    if usage_note:
        cur.execute(
            """
            UPDATE "Definition"
            SET "usageNote" = %s,
                "updatedAt" = NOW()
            WHERE "termId" = %s
              AND ("usageNote" IS NULL OR btrim("usageNote") = '')
            """,
            (usage_note, term_id),
        )
    if context_tags:
        cur.execute(
            """
            UPDATE "Definition"
            SET "contextTags" = ARRAY(
                    SELECT DISTINCT tag
                    FROM unnest(COALESCE("contextTags", ARRAY[]::text[]) || %s::text[]) AS tag
                    WHERE tag IS NOT NULL AND btrim(tag) <> ''
                    ORDER BY tag
                ),
                "updatedAt" = NOW()
            WHERE "termId" = %s
            """,
            (context_tags, term_id),
        )


def _phase_1e_term_repair_and_cleanup(
    cur: psycopg2.extensions.cursor,
    conn: psycopg2.extensions.connection,
    *,
    batch_size: int,
    dry_run: bool,
    backup_fh: Any,
    stats: dict[str, int],
) -> None:
    print("[Fast Clean] Phase 1e: repairing Terms, grammar, scripts, dirty headwords, orphans, slugs...", flush=True)
    # 1a. Clear nominal fields on VERB terms
    stats["1e_clear_nominal_on_verb"] = _run_batched_update(
        cur,
        conn,
        """
        UPDATE "Term"
        SET plural = NULL,
            genitive = NULL,
            article = NULL,
            gender = NULL,
            animacy = NULL,
            "definiteForm" = NULL,
            "declensionClass" = NULL,
            "updatedAt" = NOW()
        WHERE id IN (
            SELECT id FROM "Term"
            WHERE "partOfSpeech" = 'VERB'::"PartOfSpeech"
              AND (plural IS NOT NULL
                   OR genitive IS NOT NULL
                   OR article IS NOT NULL
                   OR gender IS NOT NULL
                   OR animacy IS NOT NULL
                   OR "definiteForm" IS NOT NULL
                   OR "declensionClass" IS NOT NULL)
            LIMIT %s
        )
        """,
        (batch_size,),
        dry_run,
    )

    # 1b. Clear verb fields on NOUN terms
    stats["1e_clear_verb_on_noun"] = _run_batched_update(
        cur,
        conn,
        """
        UPDATE "Term"
        SET "pastTense" = NULL,
            "pastParticiple" = NULL,
            "presentParticiple" = NULL,
            auxiliary = NULL,
            conjugation = NULL,
            "isRegular" = NULL,
            "isSeparable" = NULL,
            "isReflexive" = NULL,
            "verbPrefix" = NULL,
            aspect = NULL,
            "aspectPair" = NULL,
            "conjugationClass" = NULL,
            "updatedAt" = NOW()
        WHERE id IN (
            SELECT id FROM "Term"
            WHERE "partOfSpeech" = 'NOUN'::"PartOfSpeech"
              AND ("pastTense" IS NOT NULL
                   OR "pastParticiple" IS NOT NULL
                   OR "presentParticiple" IS NOT NULL
                   OR auxiliary IS NOT NULL
                   OR conjugation IS NOT NULL
                   OR "isRegular" IS NOT NULL
                   OR "isSeparable" IS NOT NULL
                   OR "isReflexive" IS NOT NULL
                   OR "verbPrefix" IS NOT NULL
                   OR aspect IS NOT NULL
                   OR "aspectPair" IS NOT NULL
                   OR "conjugationClass" IS NOT NULL)
            LIMIT %s
        )
        """,
        (batch_size,),
        dry_run,
    )

    # 1c. Clear comparative/superlative outside ADJECTIVE/ADVERB
    stats["1e_clear_degree_non_adj_adv"] = _run_batched_update(
        cur,
        conn,
        """
        UPDATE "Term"
        SET comparative = NULL,
            superlative = NULL,
            "updatedAt" = NOW()
        WHERE id IN (
            SELECT id FROM "Term"
            WHERE "partOfSpeech" IS NOT NULL
              AND "partOfSpeech" NOT IN ('ADJECTIVE'::"PartOfSpeech", 'ADVERB'::"PartOfSpeech")
              AND (comparative IS NOT NULL OR superlative IS NOT NULL)
            LIMIT %s
        )
        """,
        (batch_size,),
        dry_run,
    )

    # 1d. Fix script contradictions
    stats["1e_fix_script_cyrillic"] = _run_batched_update(
        cur,
        conn,
        """
        UPDATE "Term"
        SET script = 'CYRILLIC',
            "updatedAt" = NOW()
        WHERE id IN (
            SELECT id FROM "Term"
            WHERE text ~ %s
              AND text !~ %s
              AND script IS DISTINCT FROM 'CYRILLIC'
            LIMIT %s
        )
        """,
        (CYRILLIC_RE, LATIN_RE, batch_size),
        dry_run,
    )
    stats["1e_fix_script_latin"] = _run_batched_update(
        cur,
        conn,
        """
        UPDATE "Term"
        SET script = 'LATIN',
            "updatedAt" = NOW()
        WHERE id IN (
            SELECT id FROM "Term"
            WHERE text ~ %s
              AND text !~ %s
              AND script IS DISTINCT FROM 'LATIN'
            LIMIT %s
        )
        """,
        (LATIN_RE, CYRILLIC_RE, batch_size),
        dry_run,
    )
    stats["1e_fix_script_mixed"] = _run_batched_update(
        cur,
        conn,
        """
        UPDATE "Term"
        SET script = 'LATIN_CYRILLIC',
            "updatedAt" = NOW()
        WHERE id IN (
            SELECT id FROM "Term"
            WHERE text ~ %s
              AND text ~ %s
              AND script IS DISTINCT FROM 'LATIN_CYRILLIC'
            LIMIT %s
        )
        """,
        (CYRILLIC_RE, LATIN_RE, batch_size),
        dry_run,
    )

    # 1e. Backfill lemma = text where NULL
    stats["1e_backfill_lemma"] = _run_batched_update(
        cur,
        conn,
        """
        UPDATE "Term"
        SET lemma = text,
            "updatedAt" = NOW()
        WHERE id IN (
            SELECT id FROM "Term"
            WHERE lemma IS NULL
            LIMIT %s
        )
        """,
        (batch_size,),
        dry_run,
    )

    # 1f. Normalize existing conjugationClass via normalize_conjugation_class
    conj_updated = 0
    last_id = ""
    while True:
        cur.execute(
            """
            SELECT id, "conjugationClass", lang, "partOfSpeech"::text
            FROM "Term"
            WHERE "conjugationClass" IS NOT NULL
              AND id > %s
            ORDER BY id
            LIMIT %s
            """,
            (last_id, batch_size),
        )
        rows = cur.fetchall()
        if not rows:
            break
        updates: list[tuple[str | None, str]] = []
        for tid, raw_cc, lang, pos in rows:
            last_id = tid
            norm_cc = normalize_conjugation_class(raw_cc, lang=lang, pos=pos)
            if norm_cc != raw_cc:
                updates.append((norm_cc, tid))
        if updates:
            execute_values(
                cur,
                """
                UPDATE "Term" t
                SET "conjugationClass" = v.new_cc::text,
                    "updatedAt" = NOW()
                FROM (VALUES %s) AS v(new_cc, id)
                WHERE t.id = v.id
                """,
                updates,
                page_size=1000,
            )
            conj_updated += cur.rowcount or 0
        _maybe_commit(conn, dry_run)
    stats["1e_norm_conjugation_class"] = conj_updated

    # 2a. Deterministically fill TR vowelHarmony
    vh_updated = 0
    last_id = ""
    while True:
        cur.execute(
            """
            SELECT id, text
            FROM "Term"
            WHERE lang = 'TR'
              AND "vowelHarmony" IS NULL
              AND id > %s
            ORDER BY id
            LIMIT %s
            """,
            (last_id, batch_size),
        )
        rows = cur.fetchall()
        if not rows:
            break
        updates = []
        for tid, text in rows:
            last_id = tid
            vh = compute_tr_vowel_harmony(text)
            if vh:
                updates.append((vh, tid))
        if updates:
            execute_values(
                cur,
                """
                UPDATE "Term" t
                SET "vowelHarmony" = v.vh,
                    "updatedAt" = NOW()
                FROM (VALUES %s) AS v(vh, id)
                WHERE t.id = v.id
                """,
                updates,
                page_size=1000,
            )
            vh_updated += cur.rowcount or 0
        _maybe_commit(conn, dry_run)
    stats["1e_fill_tr_vowel_harmony"] = vh_updated

    # 2b. Deterministically fill RU/SR/MK transliteration
    tr_updated = 0
    last_id = ""
    while True:
        cur.execute(
            """
            SELECT id, text, lang
            FROM "Term"
            WHERE lang IN ('RU', 'SR', 'MK')
              AND transliteration IS NULL
              AND id > %s
            ORDER BY id
            LIMIT %s
            """,
            (last_id, batch_size),
        )
        rows = cur.fetchall()
        if not rows:
            break
        updates = []
        for tid, text, lang in rows:
            last_id = tid
            trans = transliterate_cyrillic(text, lang=lang)
            if trans:
                updates.append((trans, tid))
        if updates:
            execute_values(
                cur,
                """
                UPDATE "Term" t
                SET transliteration = v.tr,
                    "updatedAt" = NOW()
                FROM (VALUES %s) AS v(tr, id)
                WHERE t.id = v.id
                """,
                updates,
                page_size=1000,
            )
            tr_updated += cur.rowcount or 0
        _maybe_commit(conn, dry_run)
    stats["1e_fill_cyrillic_transliteration"] = tr_updated

    # 3. Process dirty Term.text candidates using extract_headword_metadata
    dirty_deleted = 0
    dirty_merged = 0
    dirty_cleaned = 0
    last_id = ""
    while True:
        cur.execute(
            """
            SELECT id, text, lang, "partOfSpeech"::text, slug, "contextTags"
            FROM "Term"
            WHERE id > %s
              AND (
                  text ~ '[0-9]'
                  OR text ~ %s
                  OR text ~ %s
                  OR text ~ %s
                  OR text ~* %s
                  OR (text LIKE '%%-%%' AND COALESCE("partOfSpeech"::text, '') NOT IN ('PREFIX', 'SUFFIX'))
              )
            ORDER BY id
            LIMIT %s
            """,
            (last_id, DIRTY_HEADWORD_RE, DIRTY_WS_RE, EDGE_PUNCT_WS_RE, ISBN_RE, batch_size),
        )
        rows = cur.fetchall()
        if not rows:
            break

        to_delete: list[str] = []
        to_clean: list[tuple[str, str, str, str | None, str | None, list[str], dict[str, Any]]] = []

        for tid, text, lang, pos, slug, existing_tags in rows:
            last_id = tid
            if lang not in VALID_LANGS:
                continue
            meta = extract_headword_metadata(text, lang=lang, pos=pos)
            action = meta.get("action") or "keep"
            cleaned_text = (meta.get("cleaned_text") or "").strip()
            suggested_pos = meta.get("suggested_pos")
            if suggested_pos and suggested_pos not in VALID_POS_ENUMS:
                suggested_pos = None

            if action == "delete" or (action == "clean" and not cleaned_text):
                to_delete.append(tid)
            elif action == "clean" or suggested_pos:
                to_clean.append((tid, text, lang, pos, slug, existing_tags or [], meta))

        if to_delete:
            if not dry_run:
                _backup_terms_jsonl(cur, to_delete, backup_fh, "dirty_headword_delete")
            for tid in to_delete:
                _purge_term_tx(cur, tid)
                dirty_deleted += 1

        if to_clean:
            for tid, orig_text, lang, orig_pos, orig_slug, existing_tags, meta in to_clean:
                # Re-verify row still exists (could have been merged in earlier step of same batch)
                cur.execute('SELECT 1 FROM "Term" WHERE id = %s', (tid,))
                if cur.fetchone() is None:
                    continue

                next_text = (meta.get("cleaned_text") or orig_text).strip()
                suggested_pos = meta.get("suggested_pos")
                if suggested_pos not in VALID_POS_ENUMS:
                    suggested_pos = None
                next_pos = suggested_pos or orig_pos
                register = meta.get("register")
                context_tags = [str(t).strip() for t in (meta.get("context_tags") or []) if str(t).strip()]
                usage_note = (meta.get("usage_note") or "").strip() or None

                merged_tags = sorted(set(existing_tags).union(context_tags))
                tags_changed = set(merged_tags) != set(existing_tags)

                if (
                    next_text == orig_text
                    and next_pos == orig_pos
                    and not tags_changed
                    and (not register or register == "NEUTRAL")
                    and not usage_note
                ):
                    continue

                _apply_extracted_metadata_to_defs(cur, tid, register, context_tags, usage_note)

                cur.execute(
                    """
                    SELECT id FROM "Term"
                    WHERE text = %s
                      AND lang = %s
                      AND "partOfSpeech" IS NOT DISTINCT FROM %s::"PartOfSpeech"
                      AND id <> %s
                    LIMIT 1
                    """,
                    (next_text, lang, next_pos, tid),
                )
                hit = cur.fetchone()
                if hit is not None:
                    target_id = hit[0]
                    if not dry_run:
                        _backup_terms_jsonl(cur, [tid], backup_fh, "dirty_headword_merge")
                    if context_tags:
                        cur.execute(
                            """
                            UPDATE "Term"
                            SET "contextTags" = ARRAY(
                                    SELECT DISTINCT tag
                                    FROM unnest(COALESCE("contextTags", ARRAY[]::text[]) || %s::text[]) AS tag
                                    WHERE tag IS NOT NULL AND btrim(tag) <> ''
                                    ORDER BY tag
                                ),
                                "updatedAt" = NOW()
                            WHERE id = %s
                            """,
                            (context_tags, target_id),
                        )
                    merge_term_into_tx(cur, tid, target_id, target_lang=lang)
                    dirty_merged += 1
                else:
                    new_slug = (
                        build_unique_slug_tx(cur, lang, next_text, exclude_id=tid)
                        if (next_text != orig_text or not orig_slug)
                        else orig_slug
                    )
                    cur.execute(
                        """
                        UPDATE "Term"
                        SET text = %s,
                            "partOfSpeech" = %s::"PartOfSpeech",
                            slug = %s,
                            "contextTags" = %s::text[],
                            "editNote" = %s,
                            "updatedAt" = NOW()
                        WHERE id = %s
                        """,
                        (
                            next_text,
                            next_pos,
                            new_slug,
                            merged_tags,
                            "fast-clean: normalized dirty headword",
                            tid,
                        ),
                    )
                    dirty_cleaned += 1

        _maybe_commit(conn, dry_run)

    stats["1e_dirty_terms_deleted"] = dirty_deleted
    stats["1e_dirty_terms_merged"] = dirty_merged
    stats["1e_dirty_terms_cleaned"] = dirty_cleaned

    # 4. Delete 0-definition orphan terms (JSONL backup first when not dry_run)
    orphan_deleted = 0
    if dry_run:
        cur.execute(
            """
            SELECT id FROM "Term" t
            WHERE NOT EXISTS (SELECT 1 FROM "Definition" d WHERE d."termId" = t.id)
            """
        )
        orphan_ids = [row[0] for row in cur.fetchall()]
        for tid in orphan_ids:
            _purge_term_tx(cur, tid)
            orphan_deleted += 1
    else:
        while True:
            cur.execute(
                """
                SELECT id FROM "Term" t
                WHERE NOT EXISTS (SELECT 1 FROM "Definition" d WHERE d."termId" = t.id)
                ORDER BY id
                LIMIT %s
                """,
                (batch_size,),
            )
            orphan_ids = [row[0] for row in cur.fetchall()]
            if not orphan_ids:
                break
            _backup_terms_jsonl(cur, orphan_ids, backup_fh, "orphan_zero_definitions")
            cur.execute('UPDATE "Term" SET "parentTermId" = NULL WHERE "parentTermId" = ANY(%s)', (orphan_ids,))
            cur.execute('DELETE FROM "GlossaryEntry" WHERE "termId" = ANY(%s)', (orphan_ids,))
            cur.execute('DELETE FROM "Example" WHERE "termId" = ANY(%s)', (orphan_ids,))
            cur.execute('DELETE FROM "Term" WHERE id = ANY(%s)', (orphan_ids,))
            orphan_deleted += cur.rowcount or 0
            _maybe_commit(conn, dry_run)
    stats["1e_del_orphan_terms"] = orphan_deleted

    # 5. Backfill any remaining Term.slug IS NULL
    slugs_filled = 0
    last_id = ""
    while True:
        cur.execute(
            """
            SELECT id, lang, text
            FROM "Term"
            WHERE slug IS NULL
              AND id > %s
            ORDER BY id
            LIMIT %s
            """,
            (last_id, batch_size),
        )
        rows = cur.fetchall()
        if not rows:
            break
        for tid, lang, text in rows:
            last_id = tid
            new_slug = build_unique_slug_tx(cur, lang, text, exclude_id=tid)
            cur.execute(
                'UPDATE "Term" SET slug = %s, "updatedAt" = NOW() WHERE id = %s',
                (new_slug, tid),
            )
            slugs_filled += cur.rowcount or 0
        _maybe_commit(conn, dry_run)
    stats["1e_backfill_term_slug"] = slugs_filled
    print(
        f"[Fast Clean] Phase 1e done: dirty_del={dirty_deleted} dirty_merged={dirty_merged} "
        f"dirty_cleaned={dirty_cleaned} orphans={orphan_deleted} slugs={slugs_filled}",
        flush=True,
    )


def _phase_1d_attach_orphan_examples(
    cur: psycopg2.extensions.cursor,
    conn: psycopg2.extensions.connection,
    *,
    batch_size: int,
    dry_run: bool,
    stats: dict[str, int],
) -> None:
    """
    Attach any Example rows with definitionId IS NULL to the best matching Definition
    on the same Term (domain + language match first, then highest qualityScore).
    Ensures zero examples disappear now that word.ejs renders examples exclusively inline
    inside Definitions.
    """
    attached = _run_batched_update(
        cur,
        conn,
        """
        WITH orphan_batch AS (
            SELECT e.id AS example_id,
                   (
                       SELECT d.id
                       FROM "Definition" d
                       WHERE d."termId" = e."termId"
                       ORDER BY
                           (d.domain = e.domain) DESC,
                           (d.language = COALESCE(e."translationLang", 'TR')) DESC,
                           d."isApproved" DESC,
                           d."qualityScore" DESC,
                           d."createdAt" ASC
                       LIMIT 1
                   ) AS target_def_id
            FROM "Example" e
            WHERE e."definitionId" IS NULL
              AND EXISTS (SELECT 1 FROM "Definition" d WHERE d."termId" = e."termId")
            LIMIT %s
        )
        UPDATE "Example" e
        SET "definitionId" = ob.target_def_id
        FROM orphan_batch ob
        WHERE e.id = ob.example_id
          AND ob.target_def_id IS NOT NULL
        """,
        (batch_size,),
        dry_run,
    )
    stats["attached_orphan_examples"] = attached
    print(f"[Fast Clean] Phase 1d-link done: attached_orphan_examples={attached}", flush=True)


def run_fast_clean(
    conn: psycopg2.extensions.connection,
    *,
    dry_run: bool = True,
    max_examples_domain: int = 5,
    max_examples_general: int = 8,
    batch_size: int = 10000,
    backup_path: Path | None = None,
) -> dict[str, int]:
    """
    Execute all 5 deterministic SQL fast-clean phases.
    - When dry_run=True: runs all phases inside a single transaction and rolls back at the end.
    - When dry_run=False: commits safely per batch and writes JSONL backups before deletes/merges.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if max_examples_domain < 0 or max_examples_general < 0:
        raise ValueError("max_examples_domain and max_examples_general must be non-negative")

    stats: dict[str, int] = {}
    backup_fh = None
    try:
        if backup_path and not dry_run:
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            backup_fh = backup_path.open("a", encoding="utf-8", newline="\n")

        with conn.cursor() as cur:
            _phase_1a_example_metadata_sync(
                cur, conn, batch_size=batch_size, dry_run=dry_run, stats=stats
            )
            _phase_1b_example_garbage_removal(
                cur, conn, batch_size=batch_size, dry_run=dry_run, stats=stats
            )
            _phase_1c_example_dedup_and_cap(
                cur,
                conn,
                max_examples_domain=max_examples_domain,
                max_examples_general=max_examples_general,
                batch_size=batch_size,
                dry_run=dry_run,
                stats=stats,
            )
            _phase_1d_definition_cleanup(
                cur, conn, batch_size=batch_size, dry_run=dry_run, stats=stats
            )
            _phase_1d_attach_orphan_examples(
                cur, conn, batch_size=batch_size, dry_run=dry_run, stats=stats
            )
            _phase_1e_term_repair_and_cleanup(
                cur,
                conn,
                batch_size=batch_size,
                dry_run=dry_run,
                backup_fh=backup_fh,
                stats=stats,
            )

        if dry_run:
            conn.rollback()
        else:
            conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        if backup_fh is not None:
            backup_fh.close()

    return stats


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LexiForge deterministic SQL fast-clean engine")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview all changes inside a single transaction and roll back at the end.",
    )
    parser.add_argument(
        "--max-examples-domain",
        type=int,
        default=5,
        help="Max examples per (termId, translationLang, specialized domain).",
    )
    parser.add_argument(
        "--max-examples-general",
        type=int,
        default=8,
        help="Max examples per (termId, translationLang, GENERAL).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10000,
        help="Batch size for batched UPDATE/DELETE operations.",
    )
    parser.add_argument(
        "--backup-jsonl",
        type=Path,
        default=None,
        help="JSONL path to snapshot deleted/merged terms (written when not --dry-run).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional .env file containing DATABASE_URL.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    db_url = _load_database_url(args.env_file)
    conn = psycopg2.connect(db_url)
    try:
        stats = run_fast_clean(
            conn,
            dry_run=args.dry_run,
            max_examples_domain=args.max_examples_domain,
            max_examples_general=args.max_examples_general,
            batch_size=args.batch_size,
            backup_path=args.backup_jsonl,
        )
    finally:
        conn.close()

    mode = "DRY-RUN" if args.dry_run else "APPLIED"
    print(f"[fast_clean_sql] {mode}")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
