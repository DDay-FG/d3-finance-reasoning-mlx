import unittest

from scripts import prepare_clean_v2_data as prep


class PrepareCleanV2DataTests(unittest.TestCase):
    def test_chart_facts_drop_policy(self):
        row = {"source": "chart-facts", "messages": []}

        self.assertEqual(prep.static_reject_reason(row, keep_chart_facts=False), "chart_facts_quarantined")
        self.assertIsNone(prep.static_reject_reason(row, keep_chart_facts=True))

    def test_placeholder_reject_policy(self):
        row = {
            "source": "finance-reasoning-synthetic",
            "messages": [
                {"role": "user", "content": "x"},
                {"role": "assistant", "content": "<think>work</think> see above"},
            ],
        }

        self.assertEqual(prep.static_reject_reason(row, keep_chart_facts=False), "placeholder_answer")


if __name__ == "__main__":
    unittest.main()
