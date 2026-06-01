import random
import os
import sys
import json
import glob

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import sklearn.metrics as sk_metrics
from sklearn.utils.class_weight import compute_class_weight

N_RUNS = 100
EVAL_SPLIT = 'test'

topics = ['abortion', 'climate', 'gender', 'guns', 'health', 'racial_justice', 'unauthorized_immigration', 'pca']

root_folder = ".."
sys.path.append(root_folder)

dataset = '25_01'
datafolder     = os.path.join(root_folder, 'data')
network_folder = os.path.join(datafolder, 'final_networks')
tvt_folder     = os.path.join(network_folder, f'{dataset}_nodes_signs_tvt')
metrics_folder = os.path.join(datafolder, 'metrics')
config_folder  = os.path.join(datafolder, 'mlp_params')
mlp_folder     = os.path.join(datafolder, 'trained_mlp_models')


def load_topic_configs(configs_dir: str, topic: str) -> dict:
    pattern = os.path.join(configs_dir, f"{topic}_[0-9]*_[0-9]*.json")
    matches = glob.glob(pattern)
    if not matches:
        raise FileNotFoundError(f"No MLP config file found for topic {topic} in {configs_dir}")
    newest = max(matches)
    with open(newest) as f:
        print(f"Loaded config: {newest}")
        return json.load(f)


if torch.cuda.is_available():
    device = torch.device('cuda')
    print('Using CUDA')
else:
    device = torch.device('cpu')
    print('Using CPU')


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


loss_cost_matrix_np = np.array([
    [0., 1., 2.],
    [1., 0., 1.],
    [2., 1., 0.]
])


def build_mlp_dataset(df_nodes, train_nodes, val_nodes, test_nodes, topic, device):
    feature_topics = [t for t in topics if t != topic]

    X_df = df_nodes[feature_topics].astype(float)

    train_idx  = df_nodes['node'].isin(train_nodes['node'])
    train_mean = X_df[train_idx].mean()
    train_std  = X_df[train_idx].std().replace(0, 1)
    X_df = (X_df - train_mean) / train_std

    y = torch.tensor(df_nodes[topic].values + 1, dtype=torch.long).to(device)
    X = torch.tensor(X_df.values, dtype=torch.float).to(device)

    train_mask = torch.tensor(train_idx.values, dtype=torch.bool).to(device)
    val_mask   = torch.tensor(df_nodes['node'].isin(val_nodes['node']).values,  dtype=torch.bool).to(device)
    test_mask  = torch.tensor(df_nodes['node'].isin(test_nodes['node']).values, dtype=torch.bool).to(device)

    return X, y, train_mask, val_mask, test_mask


def build_hidden_dims(base_hidden_dim: int, n_hidden_layers: int,
                      dim_strategy: str) -> list:
    dims = []
    for i in range(n_hidden_layers):
        match dim_strategy:
            case 'increasingx1_5':
                d = int(min(base_hidden_dim * (1.5 ** i), 1024))
            case 'decreasingx1_5':
                d = int(max(base_hidden_dim / (1.5 ** i), 4))
            case 'increasingx2':
                d = int(min(base_hidden_dim * (2 ** i), 1024))
            case 'decreasingx2':
                d = int(max(base_hidden_dim / (2 ** i), 4))
            case 'increasingx3':
                d = int(min(base_hidden_dim * (3 ** i), 1024))
            case 'decreasingx3':
                d = int(max(base_hidden_dim / (3 ** i), 4))
            case _:
                d = base_hidden_dim
        dims.append(d)
    return dims


class MLPModel(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: list, out_classes: int, dropout: float = 0.3):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.ELU(), nn.Dropout(dropout)]
            prev = h
        self.body       = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev, out_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.body(x))


def cost_sensitive_loss(pred_logits, labels, class_weights, loss_cost_matrix):
    probs = F.softmax(pred_logits, dim=1)
    costs          = loss_cost_matrix[labels]
    sample_weights = class_weights[labels]
    expected_cost  = (probs * costs).sum(dim=1)
    ce             = F.cross_entropy(pred_logits, labels, reduction='none')
    return (sample_weights * (expected_cost + ce)).mean()


def _train_step(model, X, y, train_mask, optimizer, class_weights, loss_cost_matrix):
    model.train()
    optimizer.zero_grad()
    loss = cost_sensitive_loss(model(X)[train_mask], y[train_mask],
                               class_weights, loss_cost_matrix)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.item()


eval_cost_matrix_np = np.array([
    [0, 1, 2],
    [1, 0, 1],
    [2, 1, 0]
])


@torch.no_grad()
def run_inference(model, X, y, mask):
    model.eval()
    preds  = model(X).argmax(dim=1)
    y_pred = preds[mask].cpu().numpy()
    y_true = y[mask].cpu().numpy()
    return y_true, y_pred


def weighted_accuracy(y_true, y_pred):
    sample_costs = eval_cost_matrix_np[y_true, y_pred]
    max_possible = eval_cost_matrix_np.max()
    return float(1.0 - sample_costs.mean() / max_possible)


def extract_report_metrics(report_dict):
    flat = {}
    for key, val in report_dict.items():
        if isinstance(val, dict):
            for metric, score in val.items():
                flat[f"{key}__{metric}"] = score
        else:
            flat[key] = val
    return flat


def average_metrics(metrics_list):
    keys = metrics_list[0].keys()
    averaged = {}
    for key in keys:
        values = [m[key] for m in metrics_list]
        averaged[key] = {
            "mean": float(np.mean(values)),
            "std":  float(np.std(values)),
            "min":  float(np.min(values)),
            "max":  float(np.max(values)),
        }
    return averaged


def objective(df_nodes, train_nodes, val_nodes, test_nodes, topic, mlp_configs):

    cfg = mlp_configs

    X, y, train_mask, val_mask, test_mask = build_mlp_dataset(
        df_nodes, train_nodes, val_nodes, test_nodes, topic, device
    )
    masks = {'train': train_mask, 'val': val_mask, 'test': test_mask}

    train_labels = y[train_mask].cpu().numpy()
    weights = compute_class_weight('balanced', classes=np.array([0, 1, 2]), y=train_labels)
    class_weights = torch.tensor(weights, dtype=torch.float).to(device)

    loss_cost_matrix = torch.tensor(loss_cost_matrix_np, device=device)

    model = MLPModel(
        in_dim      = X.shape[1],
        hidden_dims = cfg["hidden_dims"],
        out_classes = 3,
        dropout     = cfg["dropout"],
    ).to(device)

    opt_name = cfg.get("optimizer", "AdamW")
    lr       = cfg["lr"]
    wd       = cfg.get("weight_decay", 1e-4)
    if opt_name == "Adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    elif opt_name == "SGD":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr,
                                    momentum=cfg.get("momentum", 0))
    elif opt_name == "RMSprop":
        optimizer = torch.optim.RMSprop(model.parameters(), lr=lr,
                                        momentum=cfg.get("momentum", 0),
                                        alpha=cfg.get("alpha", 0.99))
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.998)

    patience          = 20
    if topic == "pca":
        patience      = 30
    min_delta         = 1e-3
    best_val_f1       = 0.0
    best_state        = None
    epochs_no_improve = 0

    for epoch in range(cfg["epochs"]):
        _train_step(model, X, y, train_mask, optimizer, class_weights, loss_cost_matrix)
        scheduler.step()

        with torch.no_grad():
            model.eval()
            preds   = model(X).argmax(dim=1)
            val_f1  = sk_metrics.f1_score(y[val_mask].cpu().numpy(),
                                          preds[val_mask].cpu().numpy(),
                                          average='macro', zero_division=0)
            model.train()

        if val_f1 > best_val_f1 + min_delta:
            best_val_f1       = val_f1
            best_state        = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    return model, X, y, masks


def load_or_train_mlp(df_nodes, train_nodes, val_nodes, test_nodes,
                      topic, mlp_configs, seed):
    os.makedirs(mlp_folder, exist_ok=True)
    mlp_file = os.path.join(mlp_folder, f'{dataset}_{topic}_mlp_seed{seed}.pt')

    X, y, train_mask, val_mask, test_mask = build_mlp_dataset(
        df_nodes, train_nodes, val_nodes, test_nodes, topic, device)
    masks = {'train': train_mask, 'val': val_mask, 'test': test_mask}

    cfg = mlp_configs
    if "hidden_dims" in cfg:
        hidden_dims = cfg["hidden_dims"]
    else:
        hidden_dims = build_hidden_dims(
            cfg["base_hidden_dim"], cfg["n_hidden_layers"], cfg["dim_strategy"])

    if os.path.exists(mlp_file):
        print(f"Loading cached MLP (seed={seed})")
        model = MLPModel(
            in_dim      = X.shape[1],
            hidden_dims = hidden_dims,
            out_classes = 3,
            dropout     = cfg["dropout"],
        ).to(device)
        model.load_state_dict(torch.load(mlp_file, map_location=device))
        model.eval()
        return model, X, y, masks

    print(f"Training MLP (seed={seed})")
    model, _, _, _ = objective(
        df_nodes, train_nodes, val_nodes, test_nodes, topic, mlp_configs)
    torch.save(model.state_dict(), mlp_file)
    print(f"Saved: {mlp_file}")
    return model, X, y, masks


def run_topic(topic: str):
    print(f"  Topic: {topic}  ({N_RUNS} runs)  [MLP]")

    df_nodes_signs = pd.read_table(os.path.join(network_folder, f'{dataset}_nodes_signs.tsv'))

    train_nodes = pd.read_csv(os.path.join(tvt_folder, f'{dataset}_train_nodes_signs_{topic}.tsv'),    sep='\t')
    val_nodes   = pd.read_csv(os.path.join(tvt_folder, f'{dataset}_validate_nodes_signs_{topic}.tsv'), sep='\t')
    test_nodes  = pd.read_csv(os.path.join(tvt_folder, f'{dataset}_test_nodes_signs_{topic}.tsv'),     sep='\t')

    all_metrics = []
    mlp_configs = load_topic_configs(config_folder, topic)

    for run_idx in range(N_RUNS):
        seed = run_idx
        set_seed(seed)

        print(f"  Run {run_idx + 1:>3}/{N_RUNS}  seed={seed}", end='', flush=True)

        model, X, y, masks = load_or_train_mlp(
            df_nodes_signs, train_nodes, val_nodes, test_nodes,
            topic, mlp_configs, seed)

        eval_mask = masks['val'] if EVAL_SPLIT == 'val' else masks['test']
        y_true, y_pred = run_inference(model, X, y, eval_mask)

        report_dict = sk_metrics.classification_report(
            y_true, y_pred,
            target_names=['Democrat', 'Neutral', 'Republican'],
            output_dict=True,
            zero_division=0
        )
        flat = extract_report_metrics(report_dict)
        flat['weighted_accuracy'] = weighted_accuracy(y_true, y_pred)

        n_preds   = len(y_pred)
        pred_dist = np.bincount(y_pred, minlength=3)
        flat['pred_pct_Democrat']   = float(pred_dist[0] / n_preds)
        flat['pred_pct_Neutral']    = float(pred_dist[1] / n_preds)
        flat['pred_pct_Republican'] = float(pred_dist[2] / n_preds)

        all_metrics.append(flat)

        split_label = "val" if EVAL_SPLIT == "val" else "test"
        print(f"{split_label}_macro_f1={flat.get('macro avg__f1-score', float('nan')):.4f}"
              f"weighted_acc={flat['weighted_accuracy']:.4f}")

        del model, X, y, masks
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    averaged = average_metrics(all_metrics)

    pred_distribution = {
        cls: averaged.pop(key)
        for cls, key in [
            ('Democrat',   'pred_pct_Democrat'),
            ('Neutral',    'pred_pct_Neutral'),
            ('Republican', 'pred_pct_Republican'),
        ]
    }

    output = {
        "topic":   topic,
        "dataset": dataset,
        "n_runs":  N_RUNS,
        "averaged_prediction_distribution": pred_distribution,
        "averaged_metrics": averaged,
        "per_run_metrics":  all_metrics,
    }

    os.makedirs(metrics_folder, exist_ok=True)
    split_tag = "Validate" if EVAL_SPLIT == "val" else "Test"
    out_path  = os.path.join(metrics_folder, f"{dataset}_metrics_MLP_{topic}_{split_tag}.json")
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"Mean macro F1     : {averaged.get('macro avg__f1-score', {}).get('mean', 'N/A')}")
    print(f"Mean weighted acc : {averaged.get('weighted_accuracy', {}).get('mean', 'N/A')}")

    return averaged


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        requested = sys.argv[1]
        if requested not in topics:
            sys.exit()
        run_topics = [requested]
    else:
        run_topics = topics

    for t in run_topics:
        run_topic(t)

    print("\nDone.")