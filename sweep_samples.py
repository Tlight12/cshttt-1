import csv
import time

import numpy as np
import torch

from openxai.dataloader import ReturnTrainTestX
from openxai.model import LoadModel
from openxai.explainer import Explainer
from openxai.evaluator import Evaluator
from openxai.explainers.perturbation_methods import get_perturb_method


DATASET = "pima"
METHODS = ("lime", "shap")
SAMPLE_COUNTS = (50, 100, 500, 1000, 2000)
N_TEST = 100
PGI_SAMPLES = 100

X_train, X_test, feature_metadata = ReturnTrainTestX(
    DATASET,
    n_test=N_TEST,
    float_tensor=True,
    return_feature_metadata=True,
)
model = LoadModel(DATASET, "lr", pretrained=True)
predictions = model(X_test).argmax(dim=-1)
rows = []

for method in METHODS:
    for n_samples in SAMPLE_COUNTS:
        torch.manual_seed(0)
        np.random.seed(0)

        parameters = {"n_samples": n_samples, "seed": 0}
        if method == "shap":
            parameters["model_impl"] = "torch"
        elif method == "lime":
            parameters.update({
                "mode": "tabular",
                "sample_around_instance": True,
                "kernel_width": 0.75,
                "discretize_continuous": False,
                "std": 0.1,
                "data": X_train,
            })

        explainer = Explainer(method, model, parameters)

        start = time.perf_counter()
        explanations = explainer.get_explanations(X_test, predictions).detach()
        explanation_seconds = time.perf_counter() - start

        evaluator = Evaluator(model, metric="PGI")
        perturb_method = get_perturb_method(std=0.1, data_name=DATASET)
        scores, mean_score = evaluator.evaluate(
            explanations=explanations,
            inputs=X_test,
            k=0.25,
            AUC=True,
            perturb_method=perturb_method,
            feature_metadata=feature_metadata,
            n_samples=PGI_SAMPLES,
            seed=-1,
            n_jobs=None,
        )

        rows.append({
            "method": method,
            "n_samples": n_samples,
            "n_test": len(X_test),
            "explanation_seconds": explanation_seconds,
            "pgi_mean": float(mean_score),
            "pgi_se": float(np.std(scores) / np.sqrt(len(scores))),
        })
        print(
            f"{method}, n={n_samples}: "
            f"{explanation_seconds:.2f} giây, "
            f"PGI={mean_score:.4f}"
        )

with open("pima_samples_sweep.csv", "w", newline="", encoding="utf-8-sig") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("lưu kết quả vào pima_samples_sweep.csv")