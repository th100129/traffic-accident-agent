"""Local regression checks against frozen inputs. No dataset writes."""
import argparse
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import integrate_qa as qa


def default_root():
    checkout = Path(__file__).resolve().parents[2]
    # A nested worktree may share the outer checkout's frozen outputs.
    if checkout.parent.name == "outputs" and not (checkout / "outputs/qa_integration").exists():
        return checkout.parent.parent
    return checkout


class Release(unittest.TestCase):
    root = default_root()
    data = root.parent / "data"

    def read(self):
        return qa.read_inputs(self.root, self.data)

    def test_release(self):
        base = self.root / "outputs/qa_integration"
        records, counts, valid, hashes = self.read()
        report = qa.json.loads((base/"qa_validation_report.json").read_text("utf8"))
        self.assertEqual(hashes, report["input_sha256"])
        excluded, issues, answers, pool = qa.analyze(records, set(qa.CATS))
        summary, dist, samples = qa.statistics(counts, valid, answers, pool)
        for split in qa.SIZES:
            self.assertEqual([r for r in records.values() if r["split"] == split],
                             list(qa.jsonl(base/f"{split}_qa.jsonl")))
        for name, value in [("excluded", excluded), ("text_checks", issues),
                            ("answer_distribution", dist), ("review_samples", samples)]:
            self.assertEqual(value, list(qa.jsonl(base/f"{name}.jsonl")))
        self.assertEqual([{k: "" if v is None else str(v) for k,v in row.items()} for row in summary],
                         list(qa.csv_rows(base/"qa_dataset_summary.csv")))
        self.assertEqual(sum(not r["qa_pairs"] for r in records.values()), 1)

    def test_bad_inputs(self):
        original = qa.jsonl
        for field, value, message in [
            ("is_valid", "yes", "schema"), ("answer", None, "validity/answer"),
            ("qa_id", "broken", "malformed"), ("input_type", "frame", "input type"),
            ("group_id", "other", "identity"), ("frame_number", 0, "one-based")]:
            def changed(path):
                for r in original(path):
                    if path.name == "label_qa.jsonl" and field != "frame_number":
                        if field == "group_id":
                            r[field] = value
                        else:
                            for q in r["qa_pairs"]:
                                if q["is_valid"]:
                                    q[field] = value
                    if path.name == "train_qa.jsonl" and field == "frame_number":
                        for q in r["qa_pairs"]:
                            if q.get("evidence"):
                                q["evidence"][field] = value
                    yield r
            with self.subTest(field=field), patch.object(qa,"jsonl",changed):
                with self.assertRaisesRegex(ValueError, message):
                    self.read()

    def test_existing_output(self):
        base = self.root / "outputs/qa_integration"
        self.assertTrue(base.is_dir(), str(base))
        self.assertIn((self.root / "outputs").resolve(), base.resolve().parents)
        # Exercise the existing-directory guard, not the outside-outputs guard.
        argv = ["integrate_qa.py", "--data", str(self.data), "--out", str(base)]
        with patch.object(Path, "cwd", return_value=self.root), patch("sys.argv", argv):
            with self.assertRaisesRegex(ValueError, "new outputs"):
                qa.main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--root", type=Path, default=Release.root,
                        help="Directory containing outputs/qa_integration and outputs/visual_qa_release")
    parser.add_argument("--data", type=Path, help="Raw QA and curated data root (default: ROOT/../data)")
    args, test_args = parser.parse_known_args()
    Release.root = args.root.resolve()
    Release.data = (args.data or Release.root.parent / "data").resolve()
    print(f"Regression root: {Release.root}\nData root: {Release.data}", file=sys.stderr)
    unittest.main(argv=[sys.argv[0], *test_args])
