"""
Automated Evals Runner
Measures pipeline accuracy across all test cases and prints a report.
Usage: python evals/run_evals.py
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.agents.extractor import run_extractor
from src.agents.concept_extractor import run_concept_extractor
from src.agents.norm_matcher import run_norm_matcher
from src.agents.critic import run_critic


def load_test_cases() -> dict:
    with open(ROOT / "evals" / "test_cases.json", encoding="utf-8") as f:
        return json.load(f)


def load_law(version: str = "v1") -> str:
    with open(ROOT / "data" / f"sample_law_{version}.txt", encoding="utf-8") as f:
        return f.read()


def run_evals(verbose: bool = True) -> dict:
    print("=" * 70)
    print("  LEGAL AI PIPELINE — AUTOMATED EVALS")
    print("=" * 70)

    # Setup
    raw = load_law("v1")
    ext = run_extractor(raw, "v1")
    concepts_result = run_concept_extractor(ext["structural_nodes"])

    nodes = ext["structural_nodes"]
    concepts = concepts_result["concept_nodes"]

    test_data = load_test_cases()
    cases = test_data["test_cases"]
    thresholds = test_data["thresholds"]

    results = []
    total = len(cases)

    for i, case in enumerate(cases, 1):
        print(f"\n[{i}/{total}] {case['id']} — {case['category']}")
        t0 = time.time()

        match_result = run_norm_matcher(case["sachverhalt"], nodes, concepts)
        sub = match_result["subsumption_result"]
        critic_r = run_critic(sub, nodes, case["sachverhalt"])
        report = critic_r["critic_report"]

        elapsed = time.time() - t0

        # Evaluate
        actual_verdict = "Ja" if any(
            kw in sub.verdict.lower() for kw in ["ja", "besteht", "erfüllt"]
        ) else "Nein"
        verdict_match = actual_verdict == case["expected_verdict"]

        expected_norms = set(case["expected_norms"])
        cited = set(sub.cited_norms)
        norm_recall = len(expected_norms & cited) / len(expected_norms) if expected_norms else 0.0

        result = {
            "id": case["id"],
            "category": case["category"],
            "verdict_match": verdict_match,
            "expected": case["expected_verdict"],
            "actual": actual_verdict,
            "norm_recall": norm_recall,
            "critic_score": report.quality_score,
            "cited_norms": list(cited),
            "confidence": sub.confidence,
            "elapsed_s": round(elapsed, 2),
        }
        results.append(result)

        if verbose:
            v_icon = "✅" if verdict_match else "❌"
            print(f"  {v_icon} Verdict: {actual_verdict} (expected {case['expected_verdict']})")
            print(f"  Norm Recall: {norm_recall:.0%} | Critic: {report.quality_score:.0f} | Time: {elapsed:.2f}s")
            if report.error_sources:
                print(f"  Errors: {'; '.join(report.error_sources[:2])}")

    # Summary
    verdict_acc = sum(r["verdict_match"] for r in results) / total
    avg_recall = sum(r["norm_recall"] for r in results) / total
    avg_critic = sum(r["critic_score"] for r in results) / total
    avg_time = sum(r["elapsed_s"] for r in results) / total

    print("\n" + "=" * 70)
    print("  RESULTS SUMMARY")
    print("=" * 70)
    print(f"  Total cases:      {total}")
    print(f"  Verdict Accuracy: {verdict_acc:.0%}  (threshold: {thresholds['verdict_accuracy_min']:.0%})")
    print(f"  Norm Recall @:    {avg_recall:.0%}   (threshold: {thresholds['norm_recall_at_5_min']:.0%})")
    print(f"  Avg Critic Score: {avg_critic:.1f}   (threshold: {thresholds['critic_score_min']})")
    print(f"  Avg Latency:      {avg_time:.2f}s")

    # Pass/fail
    passed = (
        verdict_acc >= thresholds["verdict_accuracy_min"]
        and avg_recall >= thresholds["norm_recall_at_5_min"]
        and avg_critic >= thresholds["critic_score_min"]
    )
    if passed:
        print("\n  ✅ ALL EVAL THRESHOLDS PASSED")
    else:
        print("\n  ❌ SOME THRESHOLDS NOT MET — Review pipeline")

    return {
        "verdict_accuracy": verdict_acc,
        "norm_recall": avg_recall,
        "avg_critic_score": avg_critic,
        "avg_latency_s": avg_time,
        "passed": passed,
        "details": results,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true", help="Output results as JSON")
    args = parser.parse_args()

    outcome = run_evals(verbose=not args.json)

    if args.json:
        print(json.dumps(outcome, indent=2, ensure_ascii=False))

    sys.exit(0 if outcome["passed"] else 1)