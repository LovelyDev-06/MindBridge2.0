import csv
import json
from types import SimpleNamespace

from evaluation import run_evaluation


def test_run_evaluation_main_saves_predictions_and_summary(monkeypatch, tmp_path):
    class _FakeChunk:
        def __init__(self, text):
            self.text = text

    class _FakeResult:
        def __init__(self, text):
            self.chunk = _FakeChunk(text)

    class _FakePipeline:
        def initialize(self):
            pass

        def query(self, query, role, user_id):
            return SimpleNamespace(
                response="Use CBT skills for anxiety.",
                prompt=f"Q: {query}",
                retrieved_texts=["CBT skills help manage anxiety."],
                retrieved_candidates=[_FakeResult("CBT skills help manage anxiety.")],
                latency_ms=12.5,
            )

    sample_dataset = [
        {
            "id": "q1",
            "role": "patient",
            "question": "How can I manage anxiety?",
            "answer": "Use CBT skills for anxiety.",
        }
    ]

    monkeypatch.setattr(run_evaluation, "RESULT_DIR", tmp_path)
    monkeypatch.setattr(run_evaluation, "RAGPipeline", _FakePipeline)
    monkeypatch.setattr(run_evaluation, "load_dataset", lambda name: sample_dataset)

    run_evaluation.main()

    pred_file = tmp_path / "full_predictions.csv"
    metrics_file = tmp_path / "full_metrics.json"
    assert pred_file.exists()
    assert metrics_file.exists()

    with pred_file.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["id"] == "q1"
    assert rows[0]["experiment"] == "full"

    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert set(metrics.keys()) == {"exact_match", "token_f1", "rouge_l", "latency_ms"}
    assert metrics["exact_match"] == 1.0
    assert metrics["token_f1"] == 1.0
    assert metrics["latency_ms"] == 12.5
