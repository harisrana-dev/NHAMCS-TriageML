"""Generate the reproducible Issue #19 model comparison artifacts."""

from src import config
from src.evaluation.issue19_comparison import generate_issue19_outputs


def main() -> None:
    reports_dir = config.REPO_ROOT / "reports"
    output_dir = reports_dir / "issue19_comparison"
    results = generate_issue19_outputs(reports_dir, output_dir)

    print(f"Part 3 Macro-F1 winner: {results['winner']}")
    print(f"Primary comparison rows: {len(results['master'])}")
    print(f"Paired MLP/winner fold rows: {len(results['paired'])}")
    print(f"Figures saved: {len(results['figures'])}")
    print(f"Artifacts saved to {output_dir.relative_to(config.REPO_ROOT)}")


if __name__ == "__main__":
    main()
