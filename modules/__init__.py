# modules/__init__.py

from modules.preprocessing import (
    clean_text,
    remove_stopwords,
    MindScanTokenizer,
    MindScanDataset,
    build_dataset,
    split_dataset
)
from modules.model import (
    MindScanClassifier,
    MindScanTrainer,
    MindScanPredictor
)
from modules.severity import (
    SeverityEstimator,
    phq9_to_severity,
    rule_based_severity
)
from modules.xai import (
    SHAPExplainer,
    AttentionVisualizer,
    faithfulness_test,
    DSM5_KEYWORDS
)
from modules.evaluation import (
    compute_metrics,
    print_report,
    plot_confusion_matrix,
    BaselineEvaluator,
    cross_validate,
    plot_comparison
)

__all__ = [
    # Preprocessing
    "clean_text",
    "remove_stopwords",
    "MindScanTokenizer",
    "MindScanDataset",
    "build_dataset",
    "split_dataset",
    # Model
    "MindScanClassifier",
    "MindScanTrainer",
    "MindScanPredictor",
    # Severity
    "SeverityEstimator",
    "phq9_to_severity",
    "rule_based_severity",
    # XAI
    "SHAPExplainer",
    "AttentionVisualizer",
    "faithfulness_test",
    "DSM5_KEYWORDS",
    # Evaluation
    "compute_metrics",
    "print_report",
    "plot_confusion_matrix",
    "BaselineEvaluator",
    "cross_validate",
    "plot_comparison",
]