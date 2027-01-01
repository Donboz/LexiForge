#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Comprehensive stdlib unittest suite for LexiForge v2 filter, fast_clean_sql, and nim_sql_sync."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from typing import Any

LEXIFORGE_ROOT = Path(__file__).resolve().parents[1]
LEXIFORGE_SCRIPTS = LEXIFORGE_ROOT / "scripts"
REPO_ROOT = Path(__file__).resolve().parents[3] if len(Path(__file__).resolve().parents) > 3 else LEXIFORGE_ROOT

for p in (str(LEXIFORGE_ROOT), str(LEXIFORGE_SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Stub psycopg2 locally when running unit tests without PostgreSQL drivers installed
if "psycopg2" not in sys.modules:
    pg_mod = types.ModuleType("psycopg2")
    pg_ext = types.ModuleType("psycopg2.extensions")
    pg_ext.connection = Any
    pg_ext.cursor = Any

    pg_err = types.ModuleType("psycopg2.errors")

    class _DeadlockDetected(Exception):
        pass

    class _LockNotAvailable(Exception):
        pass

    class _SerializationFailure(Exception):
        pass

    pg_err.DeadlockDetected = _DeadlockDetected
    pg_err.LockNotAvailable = _LockNotAvailable
    pg_err.SerializationFailure = _SerializationFailure

    pg_extras = types.ModuleType("psycopg2.extras")

    class _Json:
        def __init__(self, adapted: Any):
            self.adapted = adapted

        def __repr__(self) -> str:
            return f"Json({self.adapted!r})"

    class _RealDictCursor:
        pass

    def _execute_values(cur: Any, sql: str, argslist: Any, page_size: int = 1000) -> None:
        cur.execute(sql, list(argslist))

    pg_extras.Json = _Json
    pg_extras.RealDictCursor = _RealDictCursor
    pg_extras.execute_values = _execute_values

    pg_mod.extensions = pg_ext
    pg_mod.errors = pg_err
    pg_mod.extras = pg_extras
    pg_mod.connect = lambda *a, **kw: None

    sys.modules["psycopg2"] = pg_mod
    sys.modules["psycopg2.extensions"] = pg_ext
    sys.modules["psycopg2.errors"] = pg_err
    sys.modules["psycopg2.extras"] = pg_extras

from handlers.lexical_filter import (
    classify_affix,
    classify_headword,
    compute_tr_vowel_harmony,
    extract_headword_metadata,
    normalize_conjugation_class,
    normalize_domain,
    sanitize_grammar_fields,
    slugify_term,
    transliterate_cyrillic,
)
import fast_clean_sql
import nim_sql_sync


class FakeCursor:
    """Scripted DB cursor recording executed SQL/params and serving deterministic rows."""

    def __init__(self, handler):
        self._handler = handler
        self.calls: list[tuple[str, Any]] = []
        self._rows: list[Any] = []
        self.rowcount: int = 0

    def __enter__(self) -> "FakeCursor":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False

    def execute(self, sql: str, params: Any = None) -> None:
        self.calls.append((sql, params))
        res = self._handler(sql, params)
        if isinstance(res, tuple) and len(res) == 2:
            rows, rc = res
            self._rows = list(rows or [])
            self.rowcount = int(rc)
        elif isinstance(res, list):
            self._rows = list(res)
            self.rowcount = len(self._rows)
        elif isinstance(res, int):
            self._rows = []
            self.rowcount = res
        else:
            self._rows = []
            self.rowcount = 0

    def fetchall(self) -> list[Any]:
        rows = self._rows
        self._rows = []
        return rows

    def fetchone(self) -> Any:
        if not self._rows:
            return None
        return self._rows.pop(0)


class FakeConn:
    """Minimal psycopg2 connection double tracking commit/rollback calls."""

    def __init__(self, handler):
        self._handler = handler
        self.commits = 0
        self.rollbacks = 0
        self.cursors: list[FakeCursor] = []

    def cursor(self, cursor_factory: Any = None) -> FakeCursor:
        cur = FakeCursor(self._handler)
        self.cursors.append(cur)
        return cur

    def commit(self) -> None:
        self.commits += 1

    def rollback(self) -> None:
        self.rollbacks += 1


class TestSlugParity(unittest.TestCase):
    def test_12_language_slugify_parity_with_node_slug_js(self) -> None:
        if not (REPO_ROOT / "src" / "utils" / "slug.js").exists():
            self.skipTest("Standalone LexiForge repo without Glossa src/utils/slug.js")
        cases: list[tuple[Any, str]] = [
            # DE
            ("Straße", "DE"),
            ("schön", "DE"),
            ("Überprüfung", "DE"),
            ("Ärger", "DE"),
            ("GROẞ", "DE"),
            ("Öffentlichkeit", "DE"),
            # TR
            ("çağrı", "TR"),
            ("İstanbul", "TR"),
            ("Işık", "TR"),
            ("göğüs", "TR"),
            ("şüpheli çözüm", "TR"),
            ("DÜĞÜN", "TR"),
            # EN
            ("Hello, World!", "EN"),
            ("don't stop", "EN"),
            ("15 minutes of fame", "EN"),
            # FR
            ("école", "FR"),
            ("aujourd'hui", "FR"),
            ("cœur d'or", "FR"),
            ("l’œuvre", "FR"),
            # ES
            ("niño español", "ES"),
            ("acción", "ES"),
            # IT
            ("perché", "IT"),
            ("città d'arte", "IT"),
            # PT
            ("ação", "PT"),
            ("coração", "PT"),
            # RO
            ("știință", "RO"),
            ("țară", "RO"),
            # LA
            ("Æneas", "LA"),
            ("fœdus", "LA"),
            # RU
            ("говорить", "RU"),
            ("щука", "RU"),
            ("ёж", "RU"),
            ("объём", "RU"),
            # SR
            ("ћуп", "SR"),
            ("ђак", "SR"),
            ("љубав", "SR"),
            ("његов џеп", "SR"),
            # MK
            ("куќа", "MK"),
            ("ѕвоно", "MK"),
            ("ѓеврек", "MK"),
            # Edge cases: apostrophes, >190 chars, fallback "term"
            ("`quoted´ ʼtest’", "EN"),
            ("a" * 250, "EN"),
            (("ab-" * 80), "DE"),
            ("", "EN"),
            ("!!! --- ???", "DE"),
            (None, "TR"),
        ]

        node_script = (
            "const { slugifyTerm } = require('./src/utils/slug');"
            "const cases = JSON.parse(process.argv[1]);"
            "console.log(JSON.stringify(cases.map(([t, l]) => slugifyTerm(t, l))));"
        )
        proc = subprocess.run(
            ["node", "-e", node_script, json.dumps(cases, ensure_ascii=False)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        node_results = json.loads(proc.stdout)
        self.assertEqual(len(node_results), len(cases))

        for (text, lang), expected in zip(cases, node_results):
            actual = slugify_term(text, lang)
            self.assertEqual(
                actual,
                expected,
                f"Parity mismatch for ({text!r}, {lang!r}): py={actual!r} != node={expected!r}",
            )

        self.assertLessEqual(len(slugify_term("a" * 250, "EN")), 190)
        self.assertEqual(slugify_term("", "EN"), "term")
        self.assertEqual(slugify_term("!!!", "DE"), "term")


class TestHeadwordClassifierAndMetadata(unittest.TestCase):
    def test_dirty_live_samples_clean_and_delete(self) -> None:
        # Trailing homograph digits -> clean
        for raw, expected, lang in [
            ("Anlage1", "Anlage", "DE"),
            ("Schonung1", "Schonung", "DE"),
            ("değmek2", "değmek", "TR"),
            ("esrar1", "esrar", "TR"),
        ]:
            meta = extract_headword_metadata(raw, lang=lang)
            self.assertEqual(meta["action"], "clean", raw)
            self.assertEqual(meta["cleaned_text"], expected, raw)
            act, cln, _ = classify_headword(raw, lang=lang)
            self.assertEqual((act, cln), ("clean", expected))

        # Syllable divider pipe -> clean
        m_pipe = extract_headword_metadata("ab|messen", lang="DE")
        self.assertEqual(m_pipe["action"], "clean")
        self.assertEqual(m_pipe["cleaned_text"], "abmessen")

        # Pure junk deletes
        for junk in [
            "BB 1 11638128_IT_Wahrig_Dt_Wtb",
            "Martin-Hom@",
            "al|leinE r |zie |hen |de(r)",
            "-ü (II)",
            "(abc)",
        ]:
            meta = extract_headword_metadata(junk, lang="DE")
            self.assertEqual(meta["action"], "delete", f"Expected delete for {junk!r}, got {meta}")

        # Register / usage tag extraction
        m_ugs = extract_headword_metadata("etw. an der Backe haben (ugs.)", lang="DE")
        self.assertEqual(m_ugs["action"], "clean")
        self.assertEqual(m_ugs["cleaned_text"], "etw. an der Backe haben")
        self.assertEqual(m_ugs["register"], "COLLOQUIAL")

        m_arch = extract_headword_metadata("Frucht: eine Frucht der Liebe (geh.veral-tet)", lang="DE")
        self.assertEqual(m_arch["action"], "clean")
        self.assertEqual(m_arch["cleaned_text"], "Frucht: eine Frucht der Liebe")
        self.assertEqual(m_arch["register"], "ARCHAIC")

        # Inline (=...) usage note extraction
        m_note = extract_headword_metadata("Abamper (=10 amper)", lang="TR")
        self.assertEqual(m_note["action"], "clean")
        self.assertEqual(m_note["cleaned_text"], "Abamper")
        self.assertEqual(m_note["usage_note"], "= 10 amper")

        # Valid bound morpheme affixes get suggested_pos
        self.assertEqual(classify_affix("Organisations-", pos=None), "PREFIX")
        self.assertEqual(classify_affix("-folgend", pos=None), "SUFFIX")
        self.assertIsNone(classify_affix("Organisations-", pos="PREFIX"))
        self.assertIsNone(classify_affix("-folgend", pos="SUFFIX"))

        m_pref = extract_headword_metadata("Organisations-", lang="DE", pos=None)
        self.assertEqual(m_pref["action"], "keep")
        self.assertEqual(m_pref["suggested_pos"], "PREFIX")
        m_suff = extract_headword_metadata("-folgend", lang="DE", pos=None)
        self.assertEqual(m_suff["action"], "keep")
        self.assertEqual(m_suff["suggested_pos"], "SUFFIX")

    def test_whitelisted_terms_preserved(self) -> None:
        protected = [
            "AK-47",
            "90s",
            "15 minutes of fame",
            "Schajetet 13",
            "CO2",
            "H2O",
            "B12",
            "MP3",
            "3D",
            "A1",
            "C2",
            "1-Hexanol",
            "1,2-Butadien",
            "Ehrenbürger(in)",
            "autarchic(al)",
            "pneumo-",
            "-köpfig",
        ]
        for term in protected:
            meta = extract_headword_metadata(term, lang="DE")
            self.assertEqual(
                meta["action"],
                "keep",
                f"Whitelisted term {term!r} should be kept, got {meta}",
            )
            self.assertEqual(meta["cleaned_text"], term)


class TestLinguisticHelpersAndGrammarSanitizer(unittest.TestCase):
    def test_tr_vowel_harmony(self) -> None:
        self.assertEqual(compute_tr_vowel_harmony("kitap"), "kalın-düz (a/ı); yumuşama: p→b")
        self.assertEqual(compute_tr_vowel_harmony("çiçek"), "ince-düz (e/i); yumuşama: k→ğ")
        self.assertEqual(compute_tr_vowel_harmony("gelmek"), "ince-düz (e/i)")
        self.assertEqual(compute_tr_vowel_harmony("göz"), "ince-yuvarlak (ö/ü)")
        self.assertEqual(compute_tr_vowel_harmony("yol"), "kalın-yuvarlak (o/u)")
        self.assertIsNone(compute_tr_vowel_harmony("12345"))

    def test_transliterate_cyrillic(self) -> None:
        self.assertEqual(transliterate_cyrillic("говорить", "RU"), "govorit")
        self.assertEqual(transliterate_cyrillic("щука", "RU"), "shchuka")
        self.assertEqual(transliterate_cyrillic("љубав", "SR"), "ljubav")
        self.assertEqual(transliterate_cyrillic("куќа", "MK"), "kuḱa")
        self.assertIsNone(transliterate_cyrillic("gehen", "RU"))

    def test_normalize_conjugation_class_and_domain(self) -> None:
        self.assertEqual(normalize_conjugation_class("weak", "DE", "VERB"), "WEAK")
        self.assertEqual(normalize_conjugation_class("regular_strong", "DE", "VERB"), "REGULAR_STRONG")
        self.assertEqual(normalize_conjugation_class("TR_V1", "TR", "VERB"), "TR_REGULAR")
        self.assertEqual(normalize_conjugation_class("TR-1", "TR", "VERB"), "TR_REGULAR")
        self.assertEqual(normalize_conjugation_class("I", "LA", "VERB"), "LA_I")
        self.assertEqual(normalize_conjugation_class("II", "RU", "VERB"), "RU_II")
        self.assertEqual(normalize_conjugation_class("-er", "FR", "VERB"), "FR_ER")
        self.assertEqual(normalize_conjugation_class("-ar", "ES", "VERB"), "ES_AR")
        self.assertEqual(normalize_conjugation_class("-are", "IT", "VERB"), "IT_ARE")
        self.assertEqual(normalize_conjugation_class("Class 2", "EN", "VERB"), "CLASS_2")
        for junk in ("1", "3", "VERB", "-", ""):
            self.assertIsNone(normalize_conjugation_class(junk, "DE", "VERB"))
        self.assertIsNone(normalize_conjugation_class("WEAK", "DE", "NOUN"))

        self.assertEqual(normalize_domain("MEDICINE"), "MEDICAL")
        self.assertEqual(normalize_domain("LITERARY"), "LITERARY")
        self.assertEqual(normalize_domain("LITERATURE"), "LITERATURE")

    def test_sanitize_grammar_fields_v2_cross_pos_and_json(self) -> None:
        # VERB clears nominal fields and enforces isSeparable <-> verbPrefix
        verb = sanitize_grammar_fields(
            {
                "text": "abgehen",
                "lang": "DE",
                "partOfSpeech": "VERB",
                "article": "der",
                "gender": "MASCULINE",
                "plural": "geht",
                "genitive": "des Gehens",
                "declension": {"singular": {"nom": "x"}},
                "declensionClass": "I",
                "comparative": "gehender",
                "superlative": "am gehendsten",
                "pastTense": "ging ab",
                "auxiliary": "sein",
                "verbPrefix": "ab",
                "isSeparable": None,
                "conjugationClass": "strong",
                "conjugation": {"present": {"ich": "gehe ab"}},
                "caseMatrix": [{"prep": "von", "case": "Dat"}],
                "semanticRelations": {
                    "DE": {"synonyms": ["weggehen"], "antonyms": ["ankommen"]},
                    "INVALID": {"synonyms": ["bad"]},
                },
            },
            src_lang="DE",
        )
        self.assertIsNone(verb["article"])
        self.assertIsNone(verb["gender"])
        self.assertIsNone(verb["plural"])
        self.assertIsNone(verb["genitive"])
        self.assertIsNone(verb["declension"])
        self.assertIsNone(verb["declensionClass"])
        self.assertIsNone(verb["comparative"])
        self.assertIsNone(verb["superlative"])
        self.assertEqual(verb["isSeparable"], True)
        self.assertEqual(verb["verbPrefix"], "ab")
        self.assertEqual(verb["conjugationClass"], "STRONG")
        self.assertEqual(verb["caseMatrix"], [{"prep": "von", "case": "Dat"}])
        self.assertEqual(
            verb["semanticRelations"],
            {"DE": {"synonyms": ["weggehen"], "antonyms": ["ankommen"]}},
        )

        # isSeparable=False clears verbPrefix
        insep = sanitize_grammar_fields(
            {"text": "verstehen", "lang": "DE", "partOfSpeech": "VERB", "isSeparable": False, "verbPrefix": "ver"},
            src_lang="DE",
        )
        self.assertIsNone(insep["verbPrefix"])

        # NOUN clears verb fields and keeps declension
        noun = sanitize_grammar_fields(
            {
                "text": "Haus",
                "lang": "DE",
                "partOfSpeech": "NOUN",
                "article": "das",
                "plural": "Häuser",
                "declension": {"singular": {"nom": "das Haus"}},
                "pastTense": "hauste",
                "auxiliary": "haben",
                "conjugation": {"present": {}},
                "conjugationClass": "WEAK",
                "isSeparable": True,
                "verbPrefix": "ab",
                "aspect": "IMPERFECTIVE",
                "aspectPair": "x",
                "caseMatrix": "not-a-list",
            },
            src_lang="DE",
        )
        self.assertEqual(noun["gender"], "NEUTER")
        self.assertEqual(noun["declension"], {"singular": {"nom": "das Haus"}})
        self.assertIsNone(noun["pastTense"])
        self.assertIsNone(noun["auxiliary"])
        self.assertIsNone(noun["conjugation"])
        self.assertIsNone(noun["conjugationClass"])
        self.assertIsNone(noun["isSeparable"])
        self.assertIsNone(noun["verbPrefix"])
        self.assertIsNone(noun["aspect"])
        self.assertIsNone(noun["aspectPair"])
        self.assertIsNone(noun["caseMatrix"])


class TestFastCleanSqlMocked(unittest.TestCase):
    def test_build_unique_slug_tx_handles_collisions(self) -> None:
        cur = FakeCursor(lambda sql, params: [("gehen",), ("gehen-2",)])
        slug = fast_clean_sql.build_unique_slug_tx(cur, "DE", "gehen", exclude_id="t-9")
        self.assertEqual(slug, "gehen-3")
        self.assertEqual(len(cur.calls), 1)
        self.assertIn("id <> %s", cur.calls[0][0])

        # Verify RealDictCursor dict rows do not raise KeyError: 0
        dict_cur = FakeCursor(lambda sql, params: [{"slug": "gehen"}, {"slug": "gehen-2"}])
        dict_slug = fast_clean_sql.build_unique_slug_tx(dict_cur, "DE", "gehen", exclude_id="t-9")
        self.assertEqual(dict_slug, "gehen-3")

    def test_merge_term_into_tx_guards_post_collision_and_syncs_source_lang(self) -> None:
        # Case 1: target already owns a Post -> source Post.termId must be set to NULL
        def handler_has_post(sql: str, params: Any):
            if 'SELECT 1 FROM "Post"' in sql:
                return [(1,)]
            return 1

        cur1 = FakeCursor(handler_has_post)
        fast_clean_sql.merge_term_into_tx(cur1, "src-1", "tgt-1", target_lang="DE")
        sqls1 = [s for s, _ in cur1.calls]
        self.assertTrue(any('UPDATE "Example" SET "termId" = %s, "sourceLang" = %s' in s for s in sqls1))
        self.assertTrue(any('UPDATE "Post" SET "termId" = NULL WHERE "termId" = %s' in s for s in sqls1))
        self.assertTrue(any('DELETE FROM "Term" WHERE id = %s' in s for s in sqls1))

        # Case 2: target does NOT own a Post -> source Post.termId reassigned to target
        def handler_no_post(sql: str, params: Any):
            if 'SELECT 1 FROM "Post"' in sql:
                return []
            return 1

        cur2 = FakeCursor(handler_no_post)
        fast_clean_sql.merge_term_into_tx(cur2, "src-2", "tgt-2", target_lang="EN")
        sqls2 = [s for s, _ in cur2.calls]
        self.assertTrue(any('UPDATE "Post" SET "termId" = %s WHERE "termId" = %s' in s for s in sqls2))

    def test_run_fast_clean_dry_run_rolls_back_and_never_commits(self) -> None:
        conn = FakeConn(lambda sql, params: ([], 0))
        stats = fast_clean_sql.run_fast_clean(conn, dry_run=True, batch_size=500)
        self.assertEqual(conn.commits, 0)
        self.assertEqual(conn.rollbacks, 1)
        for key in (
            "1a_sync_example_source_lang",
            "1b_del_example_self_translation",
            "1c_del_example_over_cap",
            "1d_del_definition_dup",
            "1e_clear_nominal_on_verb",
            "1e_dirty_terms_deleted",
            "1e_del_orphan_terms",
            "1e_backfill_term_slug",
        ):
            self.assertIn(key, stats)

    def test_run_fast_clean_writes_jsonl_backup_when_not_dry_run(self) -> None:
        orphan_returned = False

        def handler(sql: str, params: Any):
            nonlocal orphan_returned
            if 'WHERE NOT EXISTS (SELECT 1 FROM "Definition"' in sql:
                if not orphan_returned:
                    orphan_returned = True
                    return [("orphan-1",)]
                return []
            if 'SELECT id, to_jsonb(t) FROM "Term"' in sql:
                return [("orphan-1", {"id": "orphan-1", "text": "ghost", "lang": "DE"})]
            if 'to_jsonb(' in sql:
                return []
            if 'DELETE FROM "Term" WHERE id = ANY(%s)' in sql:
                return ([], 1)
            return ([], 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            backup = Path(tmpdir) / "backup.jsonl"
            conn = FakeConn(handler)
            stats = fast_clean_sql.run_fast_clean(conn, dry_run=False, batch_size=100, backup_path=backup)
            self.assertGreater(conn.commits, 0)
            self.assertEqual(conn.rollbacks, 0)
            self.assertEqual(stats["1e_del_orphan_terms"], 1)
            self.assertTrue(backup.exists())
            lines = [json.loads(line) for line in backup.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(lines), 1)
            self.assertEqual(lines[0]["reason"], "orphan_zero_definitions")
            self.assertEqual(lines[0]["term"]["id"], "orphan-1")


class TestNimSqlSyncMocked(unittest.TestCase):
    def test_apply_fix_row_tx_updates_slug_clears_verb_plural_and_enforces_example_cap(self) -> None:
        executed: list[tuple[str, Any]] = []

        def handler(sql: str, params: Any):
            executed.append((sql, params))
            if 'FROM "Term" WHERE id = %s FOR UPDATE' in sql:
                return [
                    {
                        "id": "term-had",
                        "text": "hâd",
                        "lang": "TR",
                        "slug": "had",
                        "partOfSpeech": "VERB",
                        "level": "A1",
                        "script": "LATIN",
                        "lemma": "hâd",
                        "primaryDomain": "GENERAL",
                    }
                ]
            if 'SELECT id, slug FROM "Term" WHERE text = %s' in sql:
                return []
            if 'SELECT slug FROM "Term"' in sql:
                # Simulate 'had' already taken in EN -> must pick 'had-2'
                return [("had",)]
            if 'SELECT COUNT(*) AS cnt FROM "Example"' in sql:
                # Domain cap already reached (5 >= 5) -> block insert
                return [{"cnt": 5}]
            if 'SELECT 1 FROM "Example"' in sql:
                return []
            return ([], 1)

        conn = FakeConn(handler)
        fix = {
            "text": "hâd",
            "lang": "EN",
            "partOfSpeech": "VERB",
            "plural": "should_be_cleared",
            "article": "der",
            "gender": "MASCULINE",
            "pastTense": "had",
            "primaryDomain": "LEGAL",
            "level": "B1",
            "reason": "lang & grammar fix",
            "definitions": [
                {"id": "def-1", "meaning": "sahip oldu", "language": "TR", "domain": "LEGAL", "register": "NEUTRAL"}
            ],
            "examples": [
                {
                    "sentence": "She had a contract signed yesterday.",
                    "translation": "Dün imzalanmış bir sözleşmesi vardı.",
                    "translationLang": "TR",
                    "domain": "LEGAL",
                    "level": "B1",
                }
            ],
        }

        action = nim_sql_sync.apply_fix_row_tx(
            conn,
            "term-had",
            fix,
            dry_run=False,
            max_examples_domain=5,
            max_examples_general=8,
        )
        self.assertEqual(action, "updated")
        self.assertEqual(conn.commits, 1)

        term_updates = [(s, p) for s, p in executed if s.startswith('UPDATE "Term" SET ')]
        self.assertEqual(len(term_updates), 1)
        update_sql, update_params = term_updates[0]

        # Explicit NULL clearing of nominal fields on VERB (no COALESCE hiding stale plural)
        self.assertIn("plural = NULL", update_sql)
        self.assertIn("article = NULL", update_sql)
        self.assertIn("gender = NULL", update_sql)
        # Recomputed collision-free slug 'had-2' for lang='EN'
        self.assertEqual(update_params[1], "EN")
        self.assertEqual(update_params[2], "had-2")

        # Example sourceLang synced after lang change TR -> EN
        self.assertTrue(any('UPDATE "Example" SET "sourceLang" = %s' in s for s, _ in executed))
        # Per-domain example cap (5) blocked INSERT INTO "Example"
        self.assertFalse(any('INSERT INTO "Example"' in s for s, _ in executed))

    def test_validate_historical_forms_and_semantic_relations_flat_nested(self):
        from handlers import lexical_filter

        hf = lexical_filter._validate_historical_forms([
            {"period": "Althochdeutsch", "form": "gān", "meaning": "gitmek", "source": "Kluge"},
            {"period": "", "form": "bad", "meaning": "skip"},
            "not-a-dict",
        ])
        self.assertEqual(len(hf), 1)
        self.assertEqual(hf[0]["form"], "gān")
        self.assertEqual(hf[0]["source"], "Kluge")

        flat = lexical_filter._validate_semantic_relations(
            {"synonyms": ["laufen", "laufen"], "hypernyms": ["fortbewegen"]},
            src_lang="DE",
        )
        self.assertEqual(flat, {"DE": {"synonyms": ["laufen"], "hypernyms": ["fortbewegen"]}})

        nested = lexical_filter._validate_semantic_relations(
            {"DE": {"synonyms": ["gehen"], "hyponyms": ["schlendern"]}, "TR": {"antonyms": ["durmak"]}},
            src_lang="DE",
        )
        self.assertEqual(nested["DE"]["hyponyms"], ["schlendern"])
        self.assertEqual(nested["TR"]["antonyms"], ["durmak"])


if __name__ == "__main__":
    unittest.main()
