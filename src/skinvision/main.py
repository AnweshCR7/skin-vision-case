"""Print today's app against the demographic baseline on the test lesions.

The notebooks tell the full story. This is the same comparison as one table,
for a quick check from the terminal.
"""

import pandas as pd

from skinvision.baseline import compare_on_test, Comparison
from skinvision.data import clean_assessments, load_assessments_csv, to_lesion_table


def run_report() -> None:
    """Run the comparison and print it."""
    result: Comparison = compare_on_test(to_lesion_table(clean_assessments(load_assessments_csv())))
    table = pd.DataFrame(
        [
            result.app.as_row("current sv application"),
            result.baseline.as_row("demographic baseline"),
        ]
    ).set_index("rule")
    print(f"Cutoff {result.threshold:.3f}, chosen on validation to match the app's "
          f"sensitivity of {result.target_sensitivity:.1%}.\n")
    print(table.round(3).to_string())


if __name__ == "__main__":
    run_report()
