import copy
import time
import warnings
import numpy as np
import torch
import torch.nn as nn
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

import openxai.experiment_utils as utils
from openxai.dataloader import ReturnLoaders
from openxai.explainer import Explainer
from openxai.evaluator import Evaluator
from openxai.explainers.perturbation_methods import get_perturb_method

warnings.filterwarnings("ignore")

# 1. Lớp bọc (Wrapper) giúp mô hình cây scikit-learn tương thích 100% với OpenXAI
class TreeModelWrapper(nn.Module):
    def __init__(self, sklearn_model):
        super().__init__()
        self.model = sklearn_model

    def forward(self, x):
        if isinstance(x, torch.Tensor):
            x_np = x.detach().cpu().numpy()
        else:
            x_np = np.asarray(x)
        if x_np.ndim == 1:
            x_np = x_np.reshape(1, -1)
        probs = self.model.predict_proba(x_np)
        return torch.tensor(probs, dtype=torch.float32)

    def predict(self, x):
        return self.forward(x).detach().numpy()


def main():
    data_name = "adult"
    n_test = 1000 

    print(f"=== MỞ RỘNG OPENXAI: MÔ HÌNH CÂY (RANDOM FOREST) TRÊN TẬP {data_name.upper()} ===")
    config = utils.load_config("experiment_config.json")

    # 2. Tải dữ liệu chuẩn XAI-ready từ OpenXAI
    trainloader, testloader = ReturnLoaders(data_name=data_name, download=True)
    X_train_np = trainloader.dataset.data
    y_train_np = trainloader.dataset.targets.values.ravel() if hasattr(trainloader.dataset.targets, "values") else np.array(trainloader.dataset.targets).ravel()

    X_test_np = testloader.dataset.data[:n_test]
    y_test_np = testloader.dataset.targets.values.ravel()[:n_test] if hasattr(testloader.dataset.targets, "values") else np.array(testloader.dataset.targets).ravel()[:n_test]

    X_train_t = torch.FloatTensor(X_train_np)
    X_test_t = torch.FloatTensor(X_test_np)
    feature_metadata = testloader.dataset.feature_metadata

    # 3. Huấn luyện mô hình Random Forest
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=0, n_jobs=-1)
    rf.fit(X_train_np, y_train_np)
    rf.n_jobs = 1
    acc = accuracy_score(y_test_np, rf.predict(X_test_np))
    print(f"Training Random Forest {time.time() - t0:.2f}s | Accuracy (test): {acc:.4f}\n")

    model = TreeModelWrapper(rf)
    model.eval()
    preds_t = model(X_test_t).argmax(dim=-1)
    preds_np = preds_t.numpy()

    # 4. Sinh lời giải thích & đo thời gian cho 4 phương pháp
    explanations_dict = {}
    times_dict = {}

    # (a) TreeSHAP (Chuyên biệt cho mô hình cây)
    t0 = time.time()
    tree_explainer = shap.TreeExplainer(rf)
    shap_vals = tree_explainer.shap_values(X_test_np)
    if isinstance(shap_vals, list):
        exp_treeshap = np.array([shap_vals[preds_np[i]][i] for i in range(len(X_test_np))])
    elif shap_vals.ndim == 3:
        exp_treeshap = np.array([shap_vals[i, :, preds_np[i]] for i in range(len(X_test_np))])
    else:
        exp_treeshap = shap_vals
    times_dict["treeshap"] = time.time() - t0
    explanations_dict["treeshap"] = torch.FloatTensor(exp_treeshap)
    print(f"[1/4] TreeSHAP : {times_dict['treeshap']:.2f}s")

    # (b) Các phương pháp bất khả tri có sẵn trong OpenXAI: Control, KernelSHAP, LIME
    for idx, method in enumerate(["control", "shap", "lime"], start=2):
        t0 = time.time()
        exp_params = utils.fill_param_dict(method, copy.deepcopy(config["explainers"][method]), X_train_t)
        explainer = Explainer(method, model, exp_params)
        exp = explainer.get_explanations(X_test_t, preds_t)
        times_dict[method] = time.time() - t0
        explanations_dict[method] = exp.detach()
        print(f"[{idx}/4] {method.upper():8s} : {times_dict[method]:.2f}s")

    # 5. Đánh giá PGU và PGI bằng chính Evaluator chuẩn của OpenXAI
    print(f"\n KẾT QUẢ ĐÁNH GIÁ (n_test={n_test})")
    print(f"{'Phương pháp':12s} | {'Thời gian (s)':14s} | {'PGU (↓)':18s} | {'PGI (↑)':18s}")
    print("-" * 70)

    eval_pgu = Evaluator(model, metric="PGU")
    eval_pgi = Evaluator(model, metric="PGI")

    for method in ["control", "treeshap", "shap", "lime"]:
        p_dict = copy.deepcopy(config["evaluators"]["prediction_metrics"])
        p_dict["inputs"] = X_test_t
        p_dict["explanations"] = explanations_dict[method]
        p_dict["perturb_method"] = get_perturb_method(p_dict["std"], data_name)
        p_dict["feature_metadata"] = feature_metadata
        del p_dict["std"]

        pgu_scores, pgu_mean = eval_pgu.evaluate(**p_dict)
        pgi_scores, pgi_mean = eval_pgi.evaluate(**p_dict)

        pgu_se = np.std(pgu_scores) / np.sqrt(len(pgu_scores))
        pgi_se = np.std(pgi_scores) / np.sqrt(len(pgi_scores))

        print(
            f"{method.upper():12s} | {times_dict[method]:14.2f} | "
            f"{pgu_mean:.3f} ± {pgu_se:.3f}      | {pgi_mean:.3f} ± {pgi_se:.3f}"
        )


if __name__ == "__main__":
    main()