"""Small labelled examples with hand-calculated local removal effects."""

import unittest

import pandas as pd

from query import parse_query, remove_term
from screening import Classification, ScreenedPublication
from term_evaluation import evaluate_terms, matches_query


def labelled(
    title: str, relevant: bool, abstract: str = "Study.", keywords: tuple[str, ...] = ()
) -> ScreenedPublication:
    return ScreenedPublication(
        eid=None, title=title, abstract=abstract, keywords=list(keywords), year=2025,
        status="classified",
        classification=Classification(relevant=relevant, reasoning="Synthetic label."),
    )


class MatchingTests(unittest.TestCase):
    def test_phrase_boundaries_and_keyword_exclusion(self):
        query = parse_query('("machine learning" OR AI) AND education NOT editorial')
        self.assertTrue(matches_query(query, labelled("EDUCATION", True, "Machine\n learning.")))
        self.assertTrue(matches_query(query, labelled("An AI-based tool", True, keywords=("education",))))
        self.assertFalse(matches_query(query, labelled("Education in Spain", True)))
        self.assertFalse(matches_query(query, labelled("Education machine", True, "Learning.")))
        self.assertFalse(matches_query(query, labelled("Education", True, keywords=("machine", "learning"))))
        self.assertFalse(matches_query(query, labelled("Education AI", True, keywords=("EDITORIAL",))))

    def test_wildcards_and_literal_punctuation(self):
        query = parse_query('educat* AND (wom?n OR "C++")')
        self.assertTrue(matches_query(query, labelled("Educating women", True)))
        self.assertTrue(matches_query(query, labelled("C++ education", True)))
        self.assertFalse(matches_query(query, labelled("Education and C", False)))
        self.assertFalse(matches_query(query, labelled("Education and wom en", False)))


class TermEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.query = parse_query(
            '("machine learning" OR AI OR automation OR robots OR unseen) AND education NOT editorial'
        )
        self.records = [
            labelled("AI and machine learning", True, "AI in education", ("Automation",)),
            labelled("Education", True, "Machine learning in schools"),
            labelled("AI in education", False),
            labelled("Education and robots", False, keywords=("automation",)),
            labelled("Robots in education", False),
            labelled("Machine learning in education", False, "Editorial"),
            labelled("Machine learning in clinics", False),
        ]

    def test_metrics_and_ranking(self):
        frame = evaluate_terms(self.query, self.records)
        self.assertIsInstance(frame, pd.DataFrame)
        self.assertEqual(frame["term"].tolist(),
                         ["robots", "AI", "automation", "machine learning", "unseen"])
        self.assertTrue(frame["removal_candidate"].all())
        self.assertEqual(frame["group_index"].tolist(), [0] * 5)
        self.assertEqual(frame["document_frequency"].tolist(), [2, 2, 2, 4, 0])
        self.assertEqual(frame["relevant_document_frequency"].tolist(), [0, 1, 1, 2, 0])
        self.assertEqual(frame["term_precision"].iloc[:4].tolist(), [0.0, 0.5, 0.5, 0.5])
        self.assertTrue(pd.isna(frame.iloc[-1]["term_precision"]))
        self.assertEqual(frame["unique_relevant_contribution"].tolist(), [0, 0, 0, 1, 0])
        self.assertEqual(frame["unique_irrelevant_contribution"].tolist(), [1, 1, 0, 0, 0])

    def test_all_positive_terms_and_required_concept(self):
        frame = evaluate_terms(self.query, self.records, candidates_only=False).set_index("term")
        self.assertNotIn("editorial", frame.index)
        required = frame.loc["education"]
        self.assertFalse(required["removal_candidate"])
        self.assertEqual(required["document_frequency"], 6)
        self.assertEqual(required["unique_relevant_contribution"], 2)
        self.assertEqual(required["unique_irrelevant_contribution"], 3)

    def test_ignore_unclassified_rows(self):
        extra = [
            ScreenedPublication(
                eid="ignored", title="AI education", abstract=None, keywords=[], year=None,
                status="insufficient_metadata",
            ),
            self.records[0].model_copy(update={"status": "failed", "classification": None}),
        ]
        pd.testing.assert_frame_equal(
            evaluate_terms(self.query, self.records),
            evaluate_terms(self.query, self.records + extra),
        )

    def test_remove_from_one_group_only(self):
        query = parse_query("(AI OR robots) AND (AI OR schools)")
        records = [labelled("AI schools", True), labelled("AI robots", False)]
        frame = evaluate_terms(query, records)
        ai = frame[frame["term"] == "AI"].set_index("group_index")
        self.assertEqual(ai.loc[0, "unique_relevant_contribution"], 1)
        self.assertEqual(ai.loc[0, "unique_irrelevant_contribution"], 0)
        self.assertEqual(ai.loc[1, "unique_relevant_contribution"], 0)
        self.assertEqual(ai.loc[1, "unique_irrelevant_contribution"], 1)
        self.assertEqual(query.groups, (("AI", "robots"), ("AI", "schools")))

    def test_contributions_agree_with_individual_query_reruns(self):
        for row in evaluate_terms(self.query, self.records).itertuples():
            reduced = remove_term(self.query, row.group_index, row.term)
            lost = [r for r in self.records if matches_query(self.query, r)
                    and not matches_query(reduced, r)]
            count = sum(r.classification.relevant for r in lost)
            self.assertEqual(row.unique_relevant_contribution, count)
            self.assertEqual(row.unique_irrelevant_contribution, len(lost) - count)

    def test_no_candidates_or_no_records(self):
        empty = evaluate_terms(parse_query("AI AND education NOT editorial"), self.records)
        self.assertTrue(empty.empty)
        unobserved = evaluate_terms(self.query, [])
        self.assertEqual(empty.columns.tolist(), unobserved.columns.tolist())
        self.assertEqual(len(unobserved), 5)
        self.assertTrue(unobserved["term_precision"].isna().all())
        self.assertEqual(unobserved["document_frequency"].sum(), 0)
