import unittest

from query import add_term, parse_query, remove_term, serialize_query


class QueryTests(unittest.TestCase):
    def test_grouped_query(self):
        query = parse_query(
            '(("machine learning" or AI) and (health* OR medicine)) '
            'AND NOT (animals OR "case report") NOT editorial'
        )
        self.assertEqual(query.groups, (("machine learning", "AI"), ("health*", "medicine")))
        self.assertEqual(query.exclusions, ("animals", "case report", "editorial"))
        self.assertEqual(
            serialize_query(query),
            'TITLE-ABS-KEY("machine learning" OR AI) AND TITLE-ABS-KEY(health* OR medicine) '
            'AND NOT TITLE-ABS-KEY(animals OR "case report" OR editorial)',
        )

    def test_literals_and_nested_alternatives(self):
        query = parse_query('("risk AND benefit" OR ("x (y)" OR "NOT")) AND café')
        self.assertEqual(
            serialize_query(query),
            'TITLE-ABS-KEY("risk AND benefit" OR "x (y)" OR "NOT") AND TITLE-ABS-KEY(café)',
        )

    def test_scopus_or_precedence(self):
        explicit = parse_query("(a OR b) AND (c OR d) AND NOT (e OR f)")
        self.assertEqual(parse_query("a OR b AND c OR d NOT e OR f"), explicit)
        self.assertEqual(explicit.groups, (("a", "b"), ("c", "d")))
        self.assertEqual(explicit.exclusions, ("e", "f"))

    def test_edits_preserve_original(self):
        original = parse_query("sleep AND (teen* OR youth)")
        updated = add_term(original, 1, "young adult")
        updated = remove_term(updated, 1, "teen*")
        updated = add_term(updated, None, "animals")
        self.assertEqual(updated.groups[1], ("youth", "young adult"))
        self.assertEqual(updated.exclusions, ("animals",))
        self.assertEqual(remove_term(updated, None, "animals").exclusions, ())
        self.assertEqual(add_term(updated, 1, "youth"), updated)
        self.assertEqual(original.groups[1], ("teen*", "youth"))
        self.assertEqual(original.exclusions, ())

    def test_invalid_edits(self):
        query = parse_query("AI")
        with self.assertRaises(ValueError):
            remove_term(query, 0, "AI")
        with self.assertRaises(ValueError):
            add_term(query, 0, 'foo" OR bar')
        with self.assertRaises(IndexError):
            add_term(query, -1, "unknown")

    def test_invalid_or_unsupported_queries(self):
        for text in (
            "", "  ", '""', '"broken', "a AND", "a OR OR b", "a AND ()",
            "NOT a", "a AND (b OR c", "a AND b)", "a OR (b AND c)",
            "a NOT (b AND c)", "a AND NOT b AND c", "a b", "a AND NOT NOT b",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_query(text)
