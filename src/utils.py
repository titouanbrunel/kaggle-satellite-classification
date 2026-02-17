import os
from datetime import datetime

import numpy as np
import pandas as pd


def save_submission(
    predictions: np.ndarray,
    test_ids: pd.Index,
    output_dir: str = "output",
) -> str:
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    path = os.path.join(output_dir, f"submission_{timestamp}.csv")

    submission = pd.DataFrame({"Id": test_ids, "change_type": predictions})
    submission.to_csv(path, index=False)
    print(f"Submission saved: {path}")
    return path
