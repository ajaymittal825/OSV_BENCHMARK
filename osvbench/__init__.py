"""osvbench: reproducible cross-dataset benchmark for offline signature verification.

Code accompanying "Offline Handwritten Signature Verification: A Survey of Methods
and Evaluation Practice with a Cross-Dataset Benchmark" (Mann, Mittal, Gupta,
Kaplesh and Dhalla).
"""

__version__ = "1.0.0"

DATASETS = ["CEDAR", "BHSig260-Bengali", "BHSig260-Hindi"]
BASELINES = ["B1", "B2", "B3", "B4"]
BASELINE_NAMES = {
    "B1": "B1 LBP+HOG, WD",
    "B2": "B2 CNN, WD",
    "B3": "B3 CNN, WI",
    "B4": "B4 Siamese, WI",
}
# Source dataset on which the CNN is trained for each test dataset (cross-dataset protocol).
SOURCE_OF = {
    "CEDAR": "BHSig260-Hindi",
    "BHSig260-Bengali": "BHSig260-Hindi",
    "BHSig260-Hindi": "BHSig260-Bengali",
}
