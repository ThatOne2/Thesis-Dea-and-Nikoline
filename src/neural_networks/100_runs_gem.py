import glob
import json
import os
import random
import sys

import numpy as np
import pandas as pd
import sklearn.metrics as sk_metrics
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric
from sklearn.utils.class_weight import compute_class_weight
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv

N_RUNS     = 100
LABEL_REUSE_SOFT = True
EVAL_SPLIT = 'test'

topics = ['abortion', 'climate', 'gender', 'guns', 'health', 'racial_justice', 'unauthorized_immigration', 'pca']

topic = sys.argv[1] if len(sys.argv) >= 2 and sys.argv[1] in topics \
    else sys.exit()

if torch.cuda.is_available():
    device = torch.device('cuda');   print('Using CUDA')
elif torch_geometric.is_xpu_available():
    device = torch.device('xpu');    print('Using XPU')
else:
    device = torch.device('cpu');    print('Using CPU')

root_folder         = ".."
dataset             = '25_01'
datafolder          = os.path.join(root_folder, 'data')
network_folder      = os.path.join(datafolder, 'final_networks')
tvt_folder          = os.path.join(network_folder, f'{dataset}_nodes_signs_tvt')
gatv2_config_folder = os.path.join(datafolder, 'gatv2_params')
mlp_params_folder   = os.path.join(datafolder, 'mlp_params')
metrics_folder      = os.path.join(datafolder, 'metrics')
gat_folder          = os.path.join(datafolder, 'trained_gatv2_models')
gem_folder          = os.path.join(datafolder, 'trained_gem_models')

loss_cost_matrix_np = np.array([
    [0., 1., 2.],
    [1., 0., 1.],
    [2., 1., 0.]
])

loss_cost_matrix = torch.tensor(loss_cost_matrix_np, device=device)

df_nodes_signs = pd.read_table(os.path.join(network_folder, f'{dataset}_nodes_signs.tsv'))
df_edges       = pd.read_table(os.path.join(network_folder, f'{dataset}_edges.tsv'))

train_nodes = pd.read_csv(
    os.path.join(tvt_folder, f'{dataset}_train_nodes_signs_{topic}.tsv'), sep='\t')
val_nodes   = pd.read_csv(
    os.path.join(tvt_folder, f'{dataset}_validate_nodes_signs_{topic}.tsv'), sep='\t')
test_nodes  = pd.read_csv(
    os.path.join(tvt_folder, f'{dataset}_test_nodes_signs_{topic}.tsv'), sep='\t')


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False
    torch.use_deterministic_algorithms(True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def load_gatv2_configs(topic: str) -> dict:
    pattern = os.path.join(gatv2_config_folder, f"{topic}_[0-9]*_[0-9]*.json")
    matches = glob.glob(pattern)
    if not matches:
        raise FileNotFoundError(f"No GATv2 config found for topic '{topic}'")
    path = max(matches)
    with open(path) as f:
        print(f"Loaded GATv2 config: {path}")
        return json.load(f)


def _build_hidden_dims(n_layers: int, base_dim: int, strategy: str) -> list:
    dims = []
    for i in range(n_layers):
        match strategy:
            case 'increasingx1_5':  dims.append(int(min(base_dim * (1.5 ** i), 1024)))
            case 'decreasingx1_5':  dims.append(int(max(base_dim / (1.5 ** i), 4)))
            case 'increasingx2':    dims.append(int(min(base_dim * (2   ** i), 1024)))
            case 'decreasingx2':    dims.append(int(max(base_dim / (2   ** i), 4)))
            case 'increasingx3':    dims.append(int(min(base_dim * (3   ** i), 1024)))
            case 'decreasingx3':    dims.append(int(max(base_dim / (3   ** i), 4)))
            case _:                 dims.append(base_dim)
    return dims


def load_mlp_configs(topic: str) -> dict:
    pattern = os.path.join(mlp_params_folder, f"{topic}_[0-9]*_[0-9]*.json")
    matches = glob.glob(pattern)
    if not matches:
        raise FileNotFoundError(f"No MLP config found for topic '{topic}' in '{mlp_params_folder}'")
    path = max(matches)
    with open(path) as f:
        saved = json.load(f)
    print(f"  Loaded MLP config: {path}")

    if "n_hidden_layers" in saved:
        hidden_dims = _build_hidden_dims(
            saved["n_hidden_layers"], saved["base_hidden_dim"], saved["dim_strategy"])
        dropout = saved["dropout"]
    else:
        m = saved["model"]
        hidden_dims = _build_hidden_dims(
            m["n_hidden_layers"], m["base_hidden_dim"], m["dim_strategy"])
        dropout = m["dropout"]

    return {
        "hidden_dims" : hidden_dims,
        "dropout"     : dropout,
        "optimizer"   : saved.get("optimizer", "AdamW"),
        "lr"          : saved["lr"],
        "weight_decay": saved.get("weight_decay", 1e-4),
        "momentum"    : saved.get("momentum", 0.0),
        "alpha"       : saved.get("alpha", 0.99),
        "epochs"      : saved["epochs"],
    }


edge_feature_names = ['weight', 'unsigned_toxic']


def build_graph(df_nodes, df_edges, df_train, df_val, df_test):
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
    rev = torch.cat([edge_attr, torch.ones(len(edge_attr), 1)],  dim=1)
    edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    edge_attr  = torch.cat([fwd, rev], dim=0)

    x = torch.tensor(one_hot_encoded_topics.values, dtype=torch.float)
    train_mask_np = df_nodes['node'].isin(df_train['node']).values
    train_x = x[torch.tensor(train_mask_np)]
    x = (x - train_x.mean(dim=0)) / (train_x.std(dim=0) + 1e-6)

    y_enc      = torch.tensor(df_nodes[topic].values + 1, dtype=torch.long)
    train_mask = torch.tensor(df_nodes['node'].isin(df_train['node']).values, dtype=torch.bool)
    val_mask   = torch.tensor(df_nodes['node'].isin(df_val['node']).values,   dtype=torch.bool)
    test_mask  = torch.tensor(df_nodes['node'].isin(df_test['node']).values,  dtype=torch.bool)

    if topic != "pca":
        num_nodes = x.shape[0]
        label_ch  = torch.full((num_nodes, 3), 1.0 / 3.0)
        train_idx = torch.where(train_mask)[0]
        label_ch[train_idx] = F.one_hot(y_enc[train_idx], num_classes=3).float()
        x = torch.cat([x, label_ch], dim=1)

    if 'weight' in edge_feature_names:
        w = edge_feature_names.index('weight')
        edge_attr[:, w] = torch.log1p(edge_attr[:, w])
        edge_attr[:, w] = edge_attr[:, w] / edge_attr[:, w].max()

    num_nodes = x.shape[0]
    sl_attr  = torch.zeros(num_nodes, edge_attr.shape[1])
    sl_attr[:, 2] = 0.5
    sl_index = torch.arange(num_nodes).unsqueeze(0).repeat(2, 1)
    edge_index = torch.cat([edge_index, sl_index], dim=1)
    edge_attr  = torch.cat([edge_attr,  sl_attr],  dim=0)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y_enc,
                train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)


class GATv2Model(nn.Module):
    def __init__(self, in_dim, edge_feature_dim, out_classes,
                 n_layers, heads, base_dim, dim_strategy, dropout, mask_rate, topic):
        super().__init__()
        self.layers = nn.ModuleList()
        self.norms  = nn.ModuleList()
        self.p         = dropout
        self.mask_rate = mask_rate
        self.topic     = topic
        self._d_out_idx = None

        def get_dim(i):
            match dim_strategy:
                case 'increasingx1_5':  return int(min(base_dim * (1.5 ** i), 64))
                case 'decreasingx1_5':  return int(max(base_dim // (1.5 ** i), 3))
                case 'increasingx2':    return int(min(base_dim * (2   ** i), 64))
                case 'decreasingx2':    return int(max(base_dim // (2   ** i), 3))
                case 'increasingx3':    return int(min(base_dim * (3   ** i), 64))
                case 'decreasingx3':    return int(max(base_dim // (3   ** i), 3))
                case _:                 return base_dim

        cur_dim = in_dim
        for i in range(n_layers):
            out_dim = get_dim(i)
            self.layers.append(
                GATv2Conv(cur_dim, out_dim, heads=heads,
                          add_self_loops=False, edge_dim=edge_feature_dim)
            )
            self.norms.append(nn.LayerNorm(out_dim * heads))
            cur_dim = out_dim * heads

        self.embedding_dim = cur_dim
        self.classifier    = nn.Linear(cur_dim, out_classes)

    def _embed(self, x, edge_index, edge_attr, train_mask):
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

        for i, (conv, norm) in enumerate(zip(self.layers, self.norms)):
            x = conv(x, edge_index, edge_attr)
            x = norm(x)
            x = F.elu(x)
            if i < len(self.layers) - 1:
                x = F.dropout(x, p=self.p, training=self.training)
        return x

    def forward(self, x, edge_index, edge_attr=None, train_mask=None):
        return self.classifier(self._embed(x, edge_index, edge_attr, train_mask))

    @torch.no_grad()
    def get_embedding(self, data):
        self.eval()
        return self._embed(data.x, data.edge_index, data.edge_attr, data.train_mask)


def cost_sensitive_loss(pred_logits, labels, class_weights):
    probs = F.softmax(pred_logits, dim=1)
    costs          = loss_cost_matrix[labels]
    sample_weights = class_weights[labels]
    expected_cost  = (probs * costs).sum(dim=1)
    ce             = F.cross_entropy(pred_logits, labels, reduction='none')
    return (sample_weights * (expected_cost + ce)).mean()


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
                hard   = logits.argmax(dim=1)
                pseudo = F.one_hot(hard, num_classes=3).float()
            data.x[non_train_mask, -3:] = pseudo[non_train_mask]
    model.train()


def gat_train_step(model, data, optimizer, class_weights, r):
    train_idx = torch.where(data.train_mask)[0]
    mask      = torch.rand(len(train_idx), device=data.x.device) < model.mask_rate
    d_out_idx = train_idx[mask]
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
            pred_logits[d_out_idx], data.y[d_out_idx], class_weights
        )
    else:
        loss = cost_sensitive_loss(
            pred_logits[data.train_mask], data.y[data.train_mask], class_weights
        )

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    train_labels = data.y[data.train_mask]
    data.x[data.train_mask, -3:] = F.one_hot(train_labels, num_classes=3).float()

    return loss.item()


def train_gatv2(graph, gat_cfg):
    train_labels  = graph.y[graph.train_mask].cpu().numpy()
    weights       = compute_class_weight('balanced', classes=np.array([0, 1, 2]),
                                         y=train_labels)
    class_weights = torch.tensor(weights, dtype=torch.float, device=device)

    r = gat_cfg.get("label_reuse_r", 0)

    model_kwargs = {k: v for k, v in gat_cfg["model"].items() if k != "out_classes"}
    gat = GATv2Model(
        in_dim           = graph.x.shape[1],
        edge_feature_dim = graph.edge_attr.shape[1],
        out_classes      = 3,
        mask_rate        = gat_cfg["mask_rate"],
        topic=topic,
        **model_kwargs,
    ).to(device)

    _sl_mask = graph.edge_index[0] == graph.edge_index[1]
    assert _sl_mask.sum().item() == graph.num_nodes, \
        f"Expected {graph.num_nodes} self-loops, found {_sl_mask.sum().item()}"

    opt_name = gat_cfg["optimizer"]
    lr       = gat_cfg["lr"]
    if opt_name == "Adam":
        optimizer = torch.optim.Adam(gat.parameters(), lr=lr)
    elif opt_name == "AdamW":
        optimizer = torch.optim.AdamW(gat.parameters(), lr=lr,
                                      weight_decay=gat_cfg.get("weight_decay", 0))
    elif opt_name == "SGD":
        optimizer = torch.optim.SGD(gat.parameters(), lr=lr,
                                    momentum=gat_cfg.get("momentum", 0))
    else:
        optimizer = torch.optim.RMSprop(gat.parameters(), lr=lr,
                                        momentum=gat_cfg.get("momentum", 0),
                                        alpha=gat_cfg.get("alpha", 0.99))

    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.998)

    best_val_f1 = 0.0
    best_state  = None
    no_improve  = 0
    min_delta   = 1e-3

    if topic == "pca":
        patience = 30
    else:
        patience = 20

    for epoch in range(gat_cfg["epochs"]):
        gat_train_step(gat, graph, optimizer, class_weights, r)
        scheduler.step()

        with torch.no_grad():
            label_reuse_passes(gat, graph, r, ~graph.train_mask)
            gat.eval()
            preds  = gat(graph.x, graph.edge_index,
                         edge_attr=graph.edge_attr,
                         train_mask=graph.train_mask).argmax(dim=1)
            val_f1 = sk_metrics.f1_score(
                graph.y[graph.val_mask].cpu().numpy(),
                preds[graph.val_mask].cpu().numpy(),
                average='macro', zero_division=0,
            )

            if val_f1 > best_val_f1 + min_delta:
                best_val_f1 = val_f1
                best_state  = {k: v.clone() for k, v in gat.state_dict().items()}
                no_improve  = 0
            else:
                no_improve += 1

        if no_improve >= patience:
            break

    gat.load_state_dict(best_state)
    gat.eval()
    return gat


class MLPModel(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: list, out_classes: int,
                 dropout: float = 0.3):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.LayerNorm(h), nn.ELU(),
                       nn.Dropout(dropout)]
            prev = h
        self.body       = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev, out_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.body(x))


@torch.no_grad()
def build_mlp_features(gat_embeddings: torch.Tensor):
    feature_topics = [t for t in topics if t != topic]
    X_df = df_nodes_signs[feature_topics].astype(float)
    train_idx  = df_nodes_signs['node'].isin(train_nodes['node'])
    train_mean = X_df[train_idx].mean()
    train_std  = X_df[train_idx].std().replace(0, 1)
    X_df = (X_df - train_mean) / train_std

    X_raw = torch.tensor(X_df.values, dtype=torch.float, device=device)
    X     = torch.cat([X_raw, gat_embeddings.detach()], dim=1)
    y     = torch.tensor(df_nodes_signs[topic].values + 1,
                         dtype=torch.long, device=device)

    train_mask = torch.tensor(train_idx.values,                                        dtype=torch.bool, device=device)
    val_mask   = torch.tensor(df_nodes_signs['node'].isin(val_nodes['node']).values,   dtype=torch.bool, device=device)
    test_mask  = torch.tensor(df_nodes_signs['node'].isin(test_nodes['node']).values,  dtype=torch.bool, device=device)
    return X, y, train_mask, val_mask, test_mask


def _mlp_train_step(model, X, y, train_mask, optimizer, class_weights):
    model.train()
    optimizer.zero_grad()
    loss = cost_sensitive_loss(model(X)[train_mask], y[train_mask], class_weights)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.item()


def train_mlp(gat_embeddings: torch.Tensor, mlp_cfg: dict):
    X, y, train_mask, val_mask, test_mask = build_mlp_features(gat_embeddings)

    train_labels  = y[train_mask].cpu().numpy()
    weights       = compute_class_weight('balanced', classes=np.array([0, 1, 2]),
                                         y=train_labels)
    class_weights = torch.tensor(weights, dtype=torch.float, device=device)

    mlp = MLPModel(
        in_dim      = X.shape[1],
        hidden_dims = mlp_cfg["hidden_dims"],
        out_classes = 3,
        dropout     = mlp_cfg["dropout"],
    ).to(device)

    opt_name = mlp_cfg.get("optimizer", "AdamW")
    lr       = mlp_cfg["lr"]
    wd       = mlp_cfg.get("weight_decay", 1e-4)
    if opt_name == "Adam":
        optimizer = torch.optim.Adam(mlp.parameters(), lr=lr)
    elif opt_name == "SGD":
        optimizer = torch.optim.SGD(mlp.parameters(), lr=lr,
                                    momentum=mlp_cfg.get("momentum", 0))
    elif opt_name == "RMSprop":
        optimizer = torch.optim.RMSprop(mlp.parameters(), lr=lr,
                                        momentum=mlp_cfg.get("momentum", 0),
                                        alpha=mlp_cfg.get("alpha", 0.99))
    else:
        optimizer = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=wd)

    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.998)

    patience          = 20
    min_delta         = 1e-3
    best_val_f1       = 0.0
    best_state        = None
    epochs_no_improve = 0

    for epoch in range(mlp_cfg["epochs"]):
        _mlp_train_step(mlp, X, y, train_mask, optimizer, class_weights)
        scheduler.step()

        with torch.no_grad():
            mlp.eval()
            preds  = mlp(X).argmax(dim=1)
            val_f1 = sk_metrics.f1_score(y[val_mask].cpu().numpy(),
                                         preds[val_mask].cpu().numpy(),
                                         average='macro', zero_division=0)
            mlp.train()

        if val_f1 > best_val_f1 + min_delta:
            best_val_f1       = val_f1
            best_state        = {k: v.clone() for k, v in mlp.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    if best_state is not None:
        mlp.load_state_dict(best_state)
    mlp.eval()
    return mlp, X, y, test_mask


def load_or_train_gem(graph, df_nodes_signs, train_nodes, val_nodes,
                      gat_cfg, mlp_cfg, seed):
    os.makedirs(gat_folder, exist_ok=True)
    os.makedirs(gem_folder,  exist_ok=True)

    gat_file   = os.path.join(gat_folder, f'{dataset}_{topic}_gatv2_seed{seed}.pt')
    emb_file   = os.path.join(gat_folder, f'{dataset}_{topic}_gatv2_emb_seed{seed}.pt')
    mlp_file   = os.path.join(gem_folder,  f'{dataset}_{topic}_gem_seed{seed}.pt')
    means_file = os.path.join(gem_folder,  f'{dataset}_{topic}_gem_means_seed{seed}.pt')

    gat_model_kwargs = dict(
        in_dim           = graph.x.shape[1],
        edge_feature_dim = graph.edge_attr.shape[1],
        out_classes      = 3,
        topic            = topic,
        mask_rate        = gat_cfg["mask_rate"],
        **{k: v for k, v in gat_cfg["model"].items() if k != "out_classes"},
    )

    if os.path.exists(gat_file) and os.path.exists(mlp_file):
        print(f"Loading cached GATv2 (seed={seed})")
        gat_model = GATv2Model(**gat_model_kwargs).to(device)
        gat_model.load_state_dict(torch.load(gat_file, map_location=device))
        gat_model.eval()

        if os.path.exists(emb_file):
            gat_embeddings = torch.load(emb_file, map_location=device)
        else:
            gat_embeddings = gat_model.get_embedding(graph)

        print(f"Loading cached MLP (seed={seed})")
        mlp_in_dim = (len(topics) - 1) + gat_model.embedding_dim
        mlp_model = MLPModel(
            in_dim      = mlp_in_dim,
            hidden_dims = mlp_cfg["hidden_dims"],
            out_classes = 3,
            dropout     = mlp_cfg["dropout"],
        ).to(device)
        mlp_model.load_state_dict(torch.load(mlp_file, map_location=device))
        mlp_model.eval()

        return gat_model, gat_embeddings, mlp_model

    print(f"    Training GATv2 (seed={seed})")
    gat_model      = train_gatv2(graph, gat_cfg)
    gat_embeddings = gat_model.get_embedding(graph)

    with torch.no_grad():
        predicted = gat_model(graph.x, graph.edge_index,
                              edge_attr=graph.edge_attr,
                              train_mask=graph.train_mask).argmax(dim=1)
    true_labels = graph.y
    class_means = {}
    for c in range(3):
        mask = (predicted == c) & (true_labels == c)
        if mask.sum() == 0:
            mask = (true_labels == c)
        class_means[c] = gat_embeddings[mask].mean(dim=0).cpu()

    print(f"Training MLP (seed={seed})")
    mlp_model, _, _, _ = train_mlp(gat_embeddings, mlp_cfg)

    torch.save(gat_model.state_dict(), gat_file)
    torch.save(gat_embeddings.cpu(),   emb_file)
    torch.save(mlp_model.state_dict(), mlp_file)
    torch.save(class_means,            means_file)
    print(f"Saved: {gat_file}")
    print(f"Saved: {emb_file}")
    print(f"Saved: {mlp_file}")
    print(f"Saved: {means_file}")

    return gat_model, gat_embeddings, mlp_model


def collect_metrics(y_true, y_pred):
    report = sk_metrics.classification_report(
        y_true, y_pred,
        target_names=['Democrat', 'Neutral', 'Republican'],
        output_dict=True,
        zero_division=0,
    )
    flat = {}
    for key, val in report.items():
        if isinstance(val, dict):
            for m, s in val.items():
                flat[f"{key}__{m}"] = s
        else:
            flat[key] = val

    yt = np.array(y_true)
    yp = np.array(y_pred)
    if yt.min() < 0:
        yt, yp = yt + 1, yp + 1
    costs = loss_cost_matrix_np[yt, yp]
    flat['weighted_accuracy'] = float(1.0 - costs.mean() / loss_cost_matrix_np.max())

    labels_shifted = yp if yp.min() >= 0 else yp + 1
    counts = np.bincount(labels_shifted, minlength=3)
    n = len(yp)
    flat['pred_pct_Democrat']   = float(counts[0] / n)
    flat['pred_pct_Neutral']    = float(counts[1] / n)
    flat['pred_pct_Republican'] = float(counts[2] / n)

    return flat


def average_metrics(metrics_list):
    keys = metrics_list[0].keys()
    return {
        k: {
            "mean": float(np.mean([m[k] for m in metrics_list])),
            "std":  float(np.std( [m[k] for m in metrics_list])),
            "min":  float(np.min( [m[k] for m in metrics_list])),
            "max":  float(np.max( [m[k] for m in metrics_list])),
        }
        for k in keys
    }


def finalize(metrics_list, label=None):
    avg = average_metrics(metrics_list)
    pred_dist = {
        cls: avg.pop(key)
        for cls, key in [
            ('Democrat',   'pred_pct_Democrat'),
            ('Neutral',    'pred_pct_Neutral'),
            ('Republican', 'pred_pct_Republican'),
        ]
    }
    result = {
        "averaged_prediction_distribution": pred_dist,
        "averaged_metrics": avg,
        "per_run_metrics":  metrics_list,
    }
    if label:
        print(f"[{label}] macro F1 mean="
              f"{avg.get('macro avg__f1-score', {}).get('mean', 0):.4f}"
              f" weighted_acc mean="
              f"{avg.get('weighted_accuracy', {}).get('mean', 0):.4f}")
    return result


def save_json(data, filename):
    os.makedirs(metrics_folder, exist_ok=True)
    path = os.path.join(metrics_folder, filename)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)



if __name__ == "__main__":
    print(f"Topic: {topic}  ({N_RUNS} runs)  eval_split: {EVAL_SPLIT}")

    gat_cfg = load_gatv2_configs(topic)
    mlp_cfg = load_mlp_configs(topic)
    r = gat_cfg.get("label_reuse_r", 0)

    graph = build_graph(
        df_nodes_signs, df_edges, train_nodes, val_nodes, test_nodes
    ).to(device)

    eval_mask = graph.val_mask if EVAL_SPLIT == 'val' else graph.test_mask
    original_x = graph.x.clone()

    metrics_gat = []
    metrics_mlp = []

    for run_idx in range(N_RUNS):
        graph.x = original_x.clone()

        set_seed(run_idx)
        
        gat_model, gat_embeddings, mlp_model = load_or_train_gem(
            graph, df_nodes_signs, train_nodes, val_nodes,
            gat_cfg, mlp_cfg, run_idx)

        with torch.no_grad():
            label_reuse_passes(gat_model, graph, r, ~graph.train_mask)
            gat_model.eval()
            gat_preds = gat_model(graph.x, graph.edge_index,
                                  edge_attr=graph.edge_attr,
                                  train_mask=graph.train_mask).argmax(dim=1)[eval_mask].cpu().numpy()
        y_true = graph.y[eval_mask].cpu().numpy() - 1
        gat_m  = collect_metrics(y_true, gat_preds - 1)
        metrics_gat.append(gat_m)

        mlp_X, mlp_y, _, _, mlp_test_mask = build_mlp_features(gat_embeddings)
        mlp_eval_mask = graph.val_mask if EVAL_SPLIT == 'val' else mlp_test_mask
        with torch.no_grad():
            mlp_preds = mlp_model(mlp_X).argmax(dim=1)[mlp_eval_mask].cpu().numpy()
        mlp_m = collect_metrics(y_true, mlp_preds - 1)
        metrics_mlp.append(mlp_m)

        print(f"MLP f1={mlp_m.get('macro avg_f1-score', 0):.4f}"
              f"MLP wacc={mlp_m['weighted_accuracy']:.4f}")

        del gat_model, mlp_model, gat_embeddings, mlp_X
        if device.type in ('cuda', 'xpu'):
            torch.cuda.empty_cache()

    split_tag = 'Validate' if EVAL_SPLIT == 'val' else 'Test'

    result_gat = finalize(metrics_gat, label='GATv2')
    result_gat.update({"topic": topic, "dataset": dataset, "split": EVAL_SPLIT, "n_runs": N_RUNS})
    save_json(result_gat, f"{dataset}_metrics_GEM_GATv2_{topic}_{split_tag}.json")

    result_mlp = finalize(metrics_mlp, label='GEM')
    result_mlp.update({"topic": topic, "dataset": dataset, "split": EVAL_SPLIT, "n_runs": N_RUNS})
    save_json(result_mlp, f"{dataset}_metrics_GEM_{topic}_{split_tag}.json")

    print("\nDone.")