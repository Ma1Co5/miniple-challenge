import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import near_duplicates as nd  # noqa: E402

CHAT = {"bos": 1, "user_start": 2, "user_end": 3, "assistant_start": 4, "assistant_end": 5}
TEMPLATE = "provide a concise objective summary of the input text in up to three sentences please"
STORY = ("the young astronomer counted every comet that crossed the northern sky during the long cold winter "
         "and wrote each one in a small green notebook kept under her pillow")


class NearDuplicateTests(unittest.TestCase):
    def test_first_turns(self):
        ids = [1, 2, 10, 11, 3, 4, 20, 5, 2, 30, 3, 4, 40, 5]
        self.assertEqual(nd.first_turns(ids, CHAT), ([10, 11], [20]))

    def test_templates_are_ignored_and_copies_are_found(self):
        test = [(TEMPLATE + " " + STORY, "ok"),                      # copied story -> near duplicate
                (TEMPLATE + " a totally new text about trains and stations in winter", "ok")]  # only the template
        train = [(TEMPLATE + f" unrelated document number {i}", "x") for i in range(30)]
        train.append(("Summarise: " + STORY.upper(), "y"))
        r = nd.analyse(test, lambda: iter(train), 13, boilerplate_df=20)
        self.assertEqual(r["any_overlap"], {0, 1})          # the naive measure flags both
        self.assertGreater(r["boilerplate"], 0)             # the template is recognised as boilerplate
        self.assertGreaterEqual(r["coverage"][0], 0.5)      # the copied story is a near duplicate (sequences across
        # the template-story border are not in train, so coverage stays below 1)
        self.assertEqual(r["coverage"][1], 0.0)             # template-only overlap is not


if __name__ == "__main__":
    unittest.main()
