import copy
import numpy as np
import torch
import warnings; warnings.filterwarnings("ignore")

import openxai.experiment_utils as utils
from openxai.dataloader import ReturnLoaders
from openxai.model import LoadModel
from openxai.explainer import Explainer
from openxai.evaluator import Evaluator
from openxai.explainers.perturbation_methods import get_perturb_method

config = utils.load_config('experiment_config.json')
methods = ["control", "grad", "ig", "itg", "sg", "shap", "lime"]
n_test = 1000  # Có thể giảm xuống 200 nếu muốn chạy nhanh hơn

for data_name in ["adult", "german"]:
    print(f"\n================ FAIRNESS (PGU) - LR - {data_name.upper()} ================")
    trainloader, testloader = ReturnLoaders(data_name=data_name, download=True)
    X_train = torch.FloatTensor(trainloader.dataset.data)
    X_test = torch.FloatTensor(testloader.dataset.data[:n_test])
    feature_metadata = testloader.dataset.feature_metadata
    raw_df = testloader.dataset.X.iloc[:n_test]

    # Tự tìm cột thuộc tính nhạy cảm (giới tính)
    sens_candidates = [c for c in raw_df.columns if any(k in c.lower() for k in ['sex', 'gender', 'male', 'female'])]
    if not sens_candidates:
        print("Các cột hiện có:", list(raw_df.columns))
        continue
    sens_col = sens_candidates[0]
    vals = raw_df[sens_col].values
    unique_vals, counts = np.unique(vals, return_counts=True)
    maj_val = unique_vals[np.argmax(counts)]
    mask_maj = (vals == maj_val)
    mask_min = ~mask_maj
    print(f"Thuộc tính nhạy cảm: '{sens_col}' | Đa số (val={maj_val}): {mask_maj.sum()} mẫu | Thiểu số: {mask_min.sum()} mẫu\n")

    model = LoadModel(data_name=data_name, ml_model='lr', pretrained=True)
    preds = model(X_test).argmax(dim=-1)
    evaluator = Evaluator(model, metric='PGU')

    for method in methods:
        exp_params = utils.fill_param_dict(method, copy.deepcopy(config['explainers'][method]), X_train)
        explainer = Explainer(method, model, exp_params)
        explanations = explainer.get_explanations(X_test, preds).detach().numpy()

        p_dict = copy.deepcopy(config['evaluators']['prediction_metrics'])
        p_dict['inputs'] = X_test
        p_dict['explanations'] = explanations
        p_dict['perturb_method'] = get_perturb_method(p_dict['std'], data_name)
        p_dict['feature_metadata'] = feature_metadata
        del p_dict['std']

        scores, _ = evaluator.evaluate(**p_dict)
        maj_mean = np.mean(scores[mask_maj])
        min_mean = np.mean(scores[mask_min])
        diff = abs(maj_mean - min_mean)
        print(f"{method:8s} | Đa số: {maj_mean:.4f} | Thiểu số: {min_mean:.4f} | Chênh lệch |ΔPGU|: {diff:.4f}")