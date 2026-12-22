from scripts.run_scenarios import summarize


def _record(source, expected, llm_tokens=0, total=100):
    return {
        "source": source,
        "expected": expected,
        "llm_tokens": llm_tokens,
        "latency_ms": {"asr": 10, "route": 20, "llm": 30, "tts": 40, "total": total},
    }


def test_summarize():
    records = [
        _record("template", "template", total=100),
        _record("template", "template", total=300),
        _record("generated", "generated", llm_tokens=12, total=200),
        _record("generated", "template", llm_tokens=8, total=400),
        _record("action", "action", total=50),
    ]
    summary = summarize(records)
    assert summary["total"] == 5
    assert summary["templates"] == 2
    assert summary["template_share"] == 0.4
    assert summary["median"]["total"] == 200
    assert summary["max"]["total"] == 400
    assert summary["mean_llm_tokens"] == 10.0
    assert len(summary["mismatches"]) == 1
    assert summary["mismatches"][0]["expected"] == "template"


def test_summarize_empty():
    summary = summarize([])
    assert summary["total"] == 0
    assert summary["template_share"] == 0.0
    assert summary["mean_llm_tokens"] == 0.0
