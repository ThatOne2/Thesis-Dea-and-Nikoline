import random
import os
import sys
import json
import glob

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv
from torch.optim import Adam
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight
import sklearn.metrics as sk_metrics

N_RUNS = 100
LABEL_REUSE_SOFT = True
EVAL_SPLIT = 'test'

topics = ['abortion', 'climate', 'gender', 'guns', 'health', 'racial_justice', 'unauthorized_immigration', 'pca']

root_folder = ".."
sys.path.append(root_folder)

dataset = '25_01'
datafolder        = os.path.join(root_folder, 'data')
network_folder    = os.path.join(datafolder, 'final_networks')
tvt_folder        = os.path.join(network_folder, f'{dataset}_nodes_signs_tvt')
prediction_folder = os.path.join(datafolder, 'model_predictions')
config_folder     = os.path.join(datafolder, 'gatv2_params')
metrics_folder    = os.path.join(datafolder, 'metrics')
gat_folder        = os.path.join(datafolder, 'trained_gatv2_models')

if torch.cuda.is_available():
    device = torch.device('cuda')
    print('Using CUDA')
elif torch_geometric.is_xpu_available():
    device = torch.device('xpu')
    print('Using XPU')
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


def load_topic_configs(configs_dir: str, topic: str) -> dict:
    pattern = os.path.join(configs_dir, f"{topic}_[0-9]*_[0-9]*.json")
    matches = glob.glob(pattern)
    if not matches:
        raise FileNotFoundError(f"No config file found for topic '{topic}'")
    newest = max(matches)
    with open(newest) as f:
        print(f"Loaded config: {newest}")
        return json.load(f)


def build_masks(df_nodes, topic, df_train, df_val, df_test):
    y_all_encoded = df_nodes[topic].values + 1
    y = torch.tensor(y_all_encoded, dtype=torch.long)

    train_mask = torch.tensor(df_nodes['node'].isin(df_train['node']).values, dtype=torch.bool)
    val_mask   = torch.tensor(df_nodes['node'].isin(df_val['node']).values,   dtype=torch.bool)
    test_mask  = torch.tensor(df_nodes['node'].isin(df_test['node']).values,  dtype=torch.bool)

    return y, train_mask, val_mask, test_mask


def build_graph(df_nodes, df_edges, topic, df_train, df_val, df_test, edge_feature_names):
    one_hot_encoded_topics = []
    for t in topics:
        one_hot = pd.get_dummies(df_nodes[t], prefix=t)
        one_hot_encoded_topics.append(one_hot)

    topic_idx = topics.index(topic)
    node_idx_is_train = df_nodes['node'].isin(df_train['node']).values
    one_hot_encoded_topics[topic_idx][~node_idx_is_train] = False

    one_hot_encoded_topics = pd.concat(one_hot_encoded_topics, axis=1)

    edge_index = torch.tensor(
        np.stack([df_edges['#src'].values, df_edges['trg'].values]),
        dtype=torch.long
    )
    edge_attr = torch.tensor(df_edges[edge_feature_names].values, dtype=torch.float)

    fwd = torch.cat([edge_attr, torch.zeros(len(edge_attr), 1)], dim=1)
    rev = torch.cat([edge_attr, torch.ones(len(edge_attr),  1)], dim=1)
    rev_index = edge_index.flip(0)

    edge_index = torch.cat([edge_index, rev_index], dim=1)
    edge_attr  = torch.cat([fwd, rev], dim=0)

    x = torch.tensor(one_hot_encoded_topics.values, dtype=torch.float)

    train_mask_np = df_nodes['node'].isin(df_train['node']).values
    train_x    = x[torch.tensor(train_mask_np)]
    train_mean = train_x.mean(dim=0)
    train_std  = train_x.std(dim=0)
    x = (x - train_mean) / (train_std + 1e-6)

    y, train_mask, val_mask, test_mask = build_masks(df_nodes, topic, df_train, df_val, df_test)

    if topic != "pca":
        num_nodes    = x.shape[0]
        label_ch     = torch.full((num_nodes, 3), 1.0 / 3.0)
        train_idx    = torch.where(train_mask)[0]
        train_labels = y[train_idx]
        label_ch[train_idx] = F.one_hot(train_labels, num_classes=3).float()
        x = torch.cat([x, label_ch], dim=1)

    if 'weight' in edge_feature_names:
        weight_col_id = edge_feature_names.index('weight')
        edge_attr[:, weight_col_id] = np.log1p(edge_attr[:, weight_col_id])
        edge_attr[:, weight_col_id] = edge_attr[:, weight_col_id] / edge_attr[:, weight_col_id].max()

    num_nodes = x.shape[0]
    self_loop_attr = torch.zeros(num_nodes, edge_attr.shape[1])
    self_loop_attr[:, 2] = 0.5
    self_loop_index = torch.arange(num_nodes, dtype=torch.long).unsqueeze(0).repeat(2, 1)
    edge_index = torch.cat([edge_index, self_loop_index], dim=1)
    edge_attr  = torch.cat([edge_attr,  self_loop_attr],  dim=0)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y,
                train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)


class GATv2Model(nn.Module):
    def __init__(self, in_dim, edge_feature_dim, out_classes,
                 n_layers, heads, base_dim, dim_strategy, dropout, mask_rate, topic):
        super().__init__()
        self.layers = nn.ModuleList()
        self.norms  = nn.ModuleList()
        self.p = dropout
        self.mask_rate = mask_rate
        self.topic = topic
        self._d_out_idx = None

        def get_dim(layer_idx):
            match dim_strategy:
                case 'increasingx1_5':
                    return int(min(base_dim * (1.5 ** layer_idx), 64))
                case 'decreasingx1_5':
                    return int(max(base_dim // (1.5 ** layer_idx), 3))
                case 'increasingx2':
                    return int(min(base_dim * (2 ** layer_idx), 64))
                case 'decreasingx2':
                    return int(max(base_dim // (2 ** layer_idx), 3))
                case 'increasingx3':
                    return int(min(base_dim * (3 ** layer_idx), 64))
                case 'decreasingx3':
                    return int(max(base_dim // (3 ** layer_idx), 3))
                case _:
                    return base_dim

        cur_in_dim = in_dim
        for i in range(n_layers):
            out_dim = get_dim(i)
            self.layers.append(GATv2Conv(cur_in_dim, out_dim, heads=heads,
                                         add_self_loops=False,
                                         edge_dim=edge_feature_dim))
            self.norms.append(nn.LayerNorm(out_dim * heads))
            cur_in_dim = out_dim * heads

        self.classifier = nn.Linear(cur_in_dim, out_classes)

    def forward(self, x, edge_index, edge_attr=None, train_mask=None):
        x = x.clone()

        if self.training and self.mask_rate > 0 and train_mask is not None:
            train_idx = torch.where(train_mask)[0]
            topic_idx = topics.index(self.topic)
            cols      = torch.arange(3 * topic_idx, 3 * (topic_idx + 1), device=x.device)

            if self._d_out_idx is not None:
                idx_to_mask = self._d_out_idx
            else:
                mask        = torch.rand(len(train_idx), device=x.device) < self.mask_rate
                idx_to_mask = train_idx[mask]

            if len(idx_to_mask) > 0:
                x[idx_to_mask.unsqueeze(1), cols] = 0.0
                label_cols = torch.arange(x.shape[1] - 3, x.shape[1], device=x.device)
                x[idx_to_mask.unsqueeze(1), label_cols] = 1.0 / 3.0

        for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            x = layer(x, edge_index, edge_attr)
            x = norm(x)
            x = F.elu(x)
            if i < len(self.layers) - 1:
                x = F.dropout(x, p=self.p, training=self.training)

        return self.classifier(x)


loss_cost_matrix = torch.tensor([
    [0., 1., 2.],
    [1., 0., 1.],
    [2., 1., 0.]
], device=device)

loss_cost_matrix_np = np.array([
    [0, 1, 2],
    [1, 0, 1],
    [2, 1, 0]
])


def get_train_class_weights(data):
    train_labels = data.y[data.train_mask].cpu().numpy()
    weights = compute_class_weight(
        class_weight='balanced',
        classes=np.array([0, 1, 2]),
        y=train_labels
    )
    return torch.tensor(weights, dtype=torch.float)


def cost_sensitive_loss(pred_logits, labels, class_weights):
    probs = F.softmax(pred_logits, dim=1)
    costs          = loss_cost_matrix[labels]
    sample_weights = class_weights[labels]
    expected_cost  = (probs * costs).sum(dim=1)
    ce             = F.cross_entropy(pred_logits, labels, reduction='none')
    loss = sample_weights * (expected_cost + ce)
    return loss.mean()


def build_optimizer(model, optimizer_name, topic_configs):
    lr = topic_configs["lr"]
    if optimizer_name == "Adam":
        return torch.optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name == "AdamW":
        weight_decay = topic_configs.get("weight_decay", 0)
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == "SGD":
        momentum = topic_configs.get("momentum", 0)
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    elif optimizer_name == "RMSprop":
        momentum = topic_configs.get("rmsprop_momentum", 0)
        alpha    = topic_configs.get("alpha", 0.99)
        return torch.optim.RMSprop(model.parameters(), lr=lr, momentum=momentum, alpha=alpha)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")


def label_reuse_passes(model, data, r, non_train_mask):
    if r == 0:
        return
    model.eval()
    with torch.no_grad():
        for _ in range(r):
            logits = model(data.x, data.edge_index, data.edge_attr, data.train_mask)
            if LABEL_REUSE_SOFT:
                pseudo = F.softmax(logits, dim=1)
            else:
                hard = logits.argmax(dim=1)
                pseudo = F.one_hot(hard, num_classes=3).float()
            data.x[non_train_mask, -3:] = pseudo[non_train_mask]
    model.train()


def train_step(model, data, optimizer, class_weights, r):
    train_idx  = torch.where(data.train_mask)[0]
    mask       = torch.rand(len(train_idx), device=data.x.device) < model.mask_rate
    d_out_idx  = train_idx[mask]
    model._d_out_idx = d_out_idx

    non_train_mask = ~data.train_mask.clone()
    if len(d_out_idx) > 0:
        non_train_mask[d_out_idx] = True

    label_reuse_passes(model, data, r, non_train_mask)

    model.train()
    optimizer.zero_grad()
    pred_logits = model(data.x, data.edge_index,
                        edge_attr=data.edge_attr,
                        train_mask=data.train_mask)
    model._d_out_idx = None

    if len(d_out_idx) > 0:
        loss = cost_sensitive_loss(
            pred_logits[d_out_idx],
            data.y[d_out_idx],
            class_weights,
        )
    else:
        print("Fallback for loss calculation")
        loss = cost_sensitive_loss(
            pred_logits[data.train_mask],
            data.y[data.train_mask],
            class_weights,
        )

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    train_labels = data.y[data.train_mask]
    data.x[data.train_mask, -3:] = F.one_hot(train_labels, num_classes=3).float()

    return loss.item()


@torch.no_grad()
def evaluate_f1(model, data, mask, r):
    label_reuse_passes(model, data, r, ~data.train_mask)
    model.eval()
    preds  = model(data.x, data.edge_index,
                   edge_attr=data.edge_attr,
                   train_mask=data.train_mask).argmax(dim=1)
    y_pred = preds[mask].cpu().numpy()
    y_true = data.y[mask].cpu().numpy()
    return sk_metrics.f1_score(y_true, y_pred, average='macro', zero_division=0)


@torch.no_grad()
def run_inference(model, data, mask, r, val_labels_visible=False):
    if val_labels_visible:
        val_idx = torch.where(data.val_mask)[0]
        original_val_label_ch = data.x[val_idx, -3:].clone()
        data.x[val_idx, -3:] = F.one_hot(data.y[val_idx], num_classes=3).float()

    label_reuse_passes(model, data, r, ~data.train_mask)
    model.eval()
    preds  = model(data.x, data.edge_index,
                   edge_attr=data.edge_attr,
                   train_mask=data.train_mask).argmax(dim=1)

    if val_labels_visible:
        data.x[val_idx, -3:] = original_val_label_ch

    y_pred = preds[mask].cpu().numpy()
    y_true = data.y[mask].cpu().numpy()
    return y_true, y_pred


def objective(graph, topic, topic_configs):
    class_weights = get_train_class_weights(graph).to(device)

    cfg = topic_configs
    edge_feature_dim = graph.edge_attr.shape[1]
    model_kwargs = cfg["model"]
    mask_rate    = cfg["mask_rate"]
    r            = cfg["label_reuse_r"]

    model = GATv2Model(
        in_dim=graph.x.shape[1],
        edge_feature_dim=edge_feature_dim,
        mask_rate=mask_rate,
        topic=topic,
        **model_kwargs
    ).to(device)

    optimizer = build_optimizer(model, cfg["optimizer"], cfg)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.998)

    epochs            = cfg["epochs"]
    min_delta         = 1e-3
    best_val_f1       = 0.0
    best_state        = None
    epochs_no_improve = 0

    if topic == "pca":
        patience = 30
    else:
        patience = 20

    for epoch in range(epochs):
        train_step(model, graph, optimizer, class_weights, r)
        scheduler.step()

        val_f1 = evaluate_f1(model, graph, graph.val_mask, r)

        if val_f1 > best_val_f1 + min_delta:
            best_val_f1       = val_f1
            best_state        = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    model.load_state_dict(best_state)
    return model


def load_or_train_gatv2(graph, topic, topic_configs, seed):
    os.makedirs(gat_folder, exist_ok=True)
    gat_file = os.path.join(gat_folder, f'{dataset}_{topic}_gatv2_seed{seed}.pt')

    cfg = topic_configs
    gat_kwargs = dict(
        in_dim           = graph.x.shape[1],
        edge_feature_dim = graph.edge_attr.shape[1],
        mask_rate        = cfg["mask_rate"],
        topic            = topic,
        **cfg["model"],
    )

    if os.path.exists(gat_file):
        print(f"Loading cached GATv2 (seed={seed})")
        model = GATv2Model(**gat_kwargs).to(device)
        model.load_state_dict(torch.load(gat_file, map_location=device))
        model.eval()
        return model
    else:
        print(f"Training GATv2 (seed={seed})")
        model = objective(graph, topic, topic_configs)
        torch.save(model.state_dict(), gat_file)
        print(f"Saved: {gat_file}")
        return model


def weighted_accuracy(y_true, y_pred):
    sample_costs = loss_cost_matrix_np[y_true, y_pred]
    max_possible = loss_cost_matrix_np.max()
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


def run_topic(topic: str):
    print(f"Topic: {topic}  ({N_RUNS} runs)")

    edge_feature_names = ['weight', 'unsigned_toxic']

    df_nodes_signs = pd.read_table(os.path.join(network_folder, f'{dataset}_nodes_signs.tsv'))
    df_edges       = pd.read_table(os.path.join(network_folder, f'{dataset}_edges.tsv'))

    train_nodes = pd.read_csv(os.path.join(tvt_folder, f'{dataset}_train_nodes_signs_{topic}.tsv'), sep='\t')
    val_nodes   = pd.read_csv(os.path.join(tvt_folder, f'{dataset}_validate_nodes_signs_{topic}.tsv'), sep='\t')
    test_nodes  = pd.read_csv(os.path.join(tvt_folder, f'{dataset}_test_nodes_signs_{topic}.tsv'), sep='\t')

    topic_configs = load_topic_configs(config_folder, topic)
    r = topic_configs["label_reuse_r"]

    graph = build_graph(
        df_nodes_signs, df_edges, topic,
        train_nodes, val_nodes, test_nodes,
        edge_feature_names
    ).to(device)

    _sl_mask = graph.edge_index[0] == graph.edge_index[1]
    assert _sl_mask.sum().item() == graph.num_nodes, \
        f"Expected {graph.num_nodes} self-loops, found {_sl_mask.sum().item()}"

    all_metrics             = []
    all_metrics_val_visible = []
    original_x = graph.x.clone()

    for run_idx in range(N_RUNS):
        graph.x = original_x.clone()

        seed = run_idx
        set_seed(seed)

        print(f"  Run {run_idx + 1:>3}/{N_RUNS}  seed={seed}", end='', flush=True)

        model = load_or_train_gatv2(graph, topic, topic_configs, seed)

        eval_mask = graph.val_mask if EVAL_SPLIT == 'val' else graph.test_mask
        y_true, y_pred = run_inference(model, graph, eval_mask, r, val_labels_visible=False)

        report_dict = sk_metrics.classification_report(
            y_true, y_pred,
            target_names=['Democrat', 'Neutral', 'Republican'],
            output_dict=True,
            zero_division=0
        )
        flat = extract_report_metrics(report_dict)
        flat['weighted_accuracy'] = weighted_accuracy(y_true, y_pred)

        n_preds = len(y_pred)
        pred_dist = np.bincount(y_pred, minlength=3)
        flat['pred_pct_Democrat']   = float(pred_dist[0] / n_preds)
        flat['pred_pct_Neutral']    = float(pred_dist[1] / n_preds)
        flat['pred_pct_Republican'] = float(pred_dist[2] / n_preds)

        all_metrics.append(flat)

        if EVAL_SPLIT == 'test':
            y_true_vv, y_pred_vv = run_inference(model, graph, eval_mask, r, val_labels_visible=True)
            report_vv = sk_metrics.classification_report(
                y_true_vv, y_pred_vv,
                target_names=['Democrat', 'Neutral', 'Republican'],
                output_dict=True,
                zero_division=0
            )
            flat_vv = extract_report_metrics(report_vv)
            flat_vv['weighted_accuracy'] = weighted_accuracy(y_true_vv, y_pred_vv)
            n_preds_vv = len(y_pred_vv)
            pred_dist_vv = np.bincount(y_pred_vv, minlength=3)
            flat_vv['pred_pct_Democrat']   = float(pred_dist_vv[0] / n_preds_vv)
            flat_vv['pred_pct_Neutral']    = float(pred_dist_vv[1] / n_preds_vv)
            flat_vv['pred_pct_Republican'] = float(pred_dist_vv[2] / n_preds_vv)
            all_metrics_val_visible.append(flat_vv)

        split_label = "val" if EVAL_SPLIT == "val" else "test"
        print(f"{split_label}_macro_f1={flat.get('macro avg__f1-score', float('nan')):.4f}"
              f"weighted_acc={flat['weighted_accuracy']:.4f}")

        del model
        if device.type in ('cuda', 'xpu'):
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
        "label_reuse_r":    r,
        "label_reuse_soft": LABEL_REUSE_SOFT,
        "averaged_prediction_distribution": pred_distribution,
        "averaged_metrics": averaged,
        "per_run_metrics":  all_metrics,
    }

    if EVAL_SPLIT == 'test' and all_metrics_val_visible:
        averaged_vv = average_metrics(all_metrics_val_visible)
        pred_distribution_vv = {
            cls: averaged_vv.pop(key)
            for cls, key in [
                ('Democrat',   'pred_pct_Democrat'),
                ('Neutral',    'pred_pct_Neutral'),
                ('Republican', 'pred_pct_Republican'),
            ]
        }
        output["averaged_prediction_distribution_val_visible"] = pred_distribution_vv
        output["averaged_metrics_val_visible"] = averaged_vv
        output["per_run_metrics_val_visible"]  = all_metrics_val_visible

    os.makedirs(metrics_folder, exist_ok=True)
    split_tag = "Validate" if EVAL_SPLIT == "val" else "Test"
    out_path = os.path.join(metrics_folder, f"{dataset}_metrics_GATv2_{topic}_{split_tag}.json")
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"Mean macro F1 : {averaged.get('macro avg__f1-score', {}).get('mean', 'N/A')}")
    print(f"Mean weighted acc: {averaged.get('weighted_accuracy', {}).get('mean', 'N/A')}")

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