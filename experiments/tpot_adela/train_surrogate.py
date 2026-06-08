"""
在 ADELA TPOT 预计算数据上训练 surrogate 模型。

使用预计算的 operator 索引表 (precomputed/)，避免实时 regex 解析。
速度提升: ~25k → ~50k+ it/s (CPU)。

支持两种模式：
- regression: 预测 pipeline 的 f1_macro 分数
- pairwise: 预测 P(score_eval > score_acc)
"""
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import json
import argparse
import time
from tqdm import tqdm
import sys

PROJECT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT / "experiments"))

# 配置
MAX_OPLEN = 12
OP_DIM = 768  # UniXcoder dim (was 384 for all-MiniLM)
RANDOM_SEED = 42

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ADELA task_id -> dataset_id 映射 (用于 meta-feature 查询)
ADELA_TASK_TO_DATASET = {
    3: 3, 6: 6, 11: 11, 14: 14, 15: 15, 16: 16, 18: 18, 22: 22,
    23: 23, 28: 28, 29: 29, 31: 31, 37: 37, 45: 46, 49: 50,
    53: 54, 219: 151, 2074: 182, 2079: 188, 3021: 38, 3022: 307,
    3549: 458, 3560: 469, 3902: 1049, 3903: 1050, 3904: 1053,
    3913: 1063, 3917: 1067, 3918: 1068, 7592: 1590, 9946: 1510,
    9957: 1494, 9960: 1497, 9964: 1501, 9971: 1480, 9976: 1485,
    9978: 1487, 9981: 1468, 9985: 1475, 10093: 1462, 10101: 1464,
    14954: 6332, 14965: 1461, 14969: 4538, 14970: 1478,
    125920: 23381, 125922: 40499, 146195: 40668, 146800: 40966,
    146817: 40982, 146819: 40994, 146820: 40983, 146821: 40975,
    146822: 40984, 167119: 41027, 167120: 23517, 167140: 40670,
    167141: 40701,
}


def load_meta_features(path=None):
    """加载数据集 meta-features。"""
    if path is None:
        path = PROJECT / "PairwiseRanking" / "data" / "meta_features.npz"
    data = np.load(path, allow_pickle=True)
    features = data["features"]
    ids = list(data["ids"])
    mean = data["mean"]
    std = data["std"]
    id_to_idx = {str(did): i for i, did in enumerate(ids)}
    return features, ids, mean, std, id_to_idx


# ============================================================
# 预计算数据 Dataset
# ============================================================

class PrecomputedTPOTDataset(Dataset):
    """从预计算的 operator 索引加载数据，零解析开销。"""

    def __init__(self, data_path, op_emb_path, meta_id_to_idx,
                 meta_features, meta_mean, meta_std,
                 mode="regression"):
        self.mode = mode
        self.meta_features = meta_features
        self.meta_mean = meta_mean
        self.meta_std = meta_std

        # 加载预计算的 operator 索引
        data = np.load(data_path)
        self.eval_indices = data["eval_indices"]
        self.eval_lens = data["eval_lens"]
        self.scores_eval = data["scores_eval"]
        self.task_ids = data["task_ids"]

        if mode == "pairwise":
            self.acc_indices = data["acc_indices"]
            self.acc_lens = data["acc_lens"]
            self.scores_acc = data["scores_acc"]

        # 加载 operator embedding 表
        op_data = np.load(op_emb_path)
        self.name_to_emb = op_data["name_to_emb"]  # (n_ops, 384)

        # 构建 task_id -> dataset meta 缓存
        valid_tasks = set(np.unique(self.task_ids))
        self._dataset_cache = {}
        for tid in valid_tasks:
            dataset_id = ADELA_TASK_TO_DATASET.get(int(tid))
            if dataset_id is None:
                continue
            idx = meta_id_to_idx.get(str(dataset_id))
            if idx is None:
                continue
            feat = meta_features[idx].astype(np.float32)
            feat = (feat - meta_mean) / (meta_std + 1e-8)
            self._dataset_cache[tid] = feat

        # 过滤：只保留有 meta-feature 的 task
        self._task_mask = np.array([t in self._dataset_cache for t in self.task_ids])
        self._valid_indices = np.where(self._task_mask)[0]

        n_filtered = len(self) - len(self._valid_indices)
        if n_filtered > 0:
            print(f"  Filtered {n_filtered}/{len(self)} tuples (missing meta-features)")

    def __len__(self):
        return len(self._valid_indices)

    def __getitem__(self, idx):
        real_idx = self._valid_indices[idx]
        task_id = int(self.task_ids[real_idx])
        da_embed = torch.from_numpy(self._dataset_cache[task_id])

        eval_idx = self.eval_indices[real_idx]  # (12,) int16
        eval_len = int(self.eval_lens[real_idx])

        # 将 operator 索引转换为 embedding
        eval_emb = self._indices_to_emb(eval_idx)  # (12, 384) float32

        if self.mode == "regression":
            score = float(self.scores_eval[real_idx])
            return {
                "dataset_meta": da_embed,
                "pipeline_emb": eval_emb,
                "pipeline_len": min(eval_len, MAX_OPLEN),
                "target": torch.tensor([score], dtype=torch.float32),
            }
        else:
            acc_idx = self.acc_indices[real_idx]
            acc_len = int(self.acc_lens[real_idx])
            acc_emb = self._indices_to_emb(acc_idx)
            eval_score = float(self.scores_eval[real_idx])
            acc_score = float(self.scores_acc[real_idx])
            label = 1.0 if eval_score > acc_score else 0.0

            # 50% 概率翻转：对每个 (A,B,label) 同时产生 (B,A,1-label)
            # 确保 label 完美 50/50，强制模型学习反对称性 P(A>B) = 1-P(B>A)
            if torch.rand(1).item() < 0.5:
                return {
                    "dataset_meta": da_embed,
                    "pipeline1_emb": acc_emb,
                    "pipeline1_len": min(acc_len, MAX_OPLEN),
                    "pipeline2_emb": eval_emb,
                    "pipeline2_len": min(eval_len, MAX_OPLEN),
                    "label": torch.tensor([1.0 - label], dtype=torch.float32),
                }

            return {
                "dataset_meta": da_embed,
                "pipeline1_emb": eval_emb,
                "pipeline1_len": min(eval_len, MAX_OPLEN),
                "pipeline2_emb": acc_emb,
                "pipeline2_len": min(acc_len, MAX_OPLEN),
                "label": torch.tensor([label], dtype=torch.float32),
            }

    def _indices_to_emb(self, indices):
        """将 operator 索引数组转换为 embedding 张量。"""
        idx_arr = np.clip(indices, 0, len(self.name_to_emb) - 1)
        emb = self.name_to_emb[idx_arr]  # (12, 384) via numpy indexing
        return torch.from_numpy(emb.copy()).float()


def collate_regression(batch):
    da = torch.stack([b["dataset_meta"] for b in batch])
    ops = torch.stack([b["pipeline_emb"] for b in batch])
    lengths = torch.tensor([b["pipeline_len"] for b in batch], dtype=torch.long)
    targets = torch.stack([b["target"] for b in batch])
    return {"da": da, "ops": ops, "lengths": lengths, "target": targets}


def collate_pairwise(batch):
    da = torch.stack([b["dataset_meta"] for b in batch])
    p1 = torch.stack([b["pipeline1_emb"] for b in batch])
    p1len = torch.tensor([b["pipeline1_len"] for b in batch], dtype=torch.long)
    p2 = torch.stack([b["pipeline2_emb"] for b in batch])
    p2len = torch.tensor([b["pipeline2_len"] for b in batch], dtype=torch.long)
    labels = torch.stack([b["label"] for b in batch])
    return {"da": da, "p1": p1, "p1len": p1len, "p2": p2, "p2len": p2len, "label": labels}


# ============================================================
# 模型
# ============================================================

class RegressionSurrogate(nn.Module):
    """Dataset Encoder + BiGRU Pipeline Encoder → MLP → score [0, 1]"""

    def __init__(self, da_dim=149, op_dim=384, d_model=128, num_gru_layers=1, dropout=0.3):
        super().__init__()
        self.da_fc = nn.Sequential(
            nn.Linear(da_dim, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.pipe_gru = nn.GRU(op_dim, d_model, num_gru_layers,
                               batch_first=True, bidirectional=True, dropout=dropout)

        pipe_out_dim = d_model * 2
        self.regressor = nn.Sequential(
            nn.Linear(d_model + pipe_out_dim, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, da, ops, lengths):
        d_emb = self.da_fc(da)
        packed = nn.utils.rnn.pack_padded_sequence(
            ops, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h_n = self.pipe_gru(packed)
        p_emb = torch.cat([h_n[-2], h_n[-1]], dim=-1)
        combined = torch.cat([d_emb, p_emb], dim=-1)
        return self.regressor(combined)


class PairwiseSurrogate(nn.Module):
    """Dataset Encoder + Siamese BiGRU + Comparator → P(p1 > p2)"""

    def __init__(self, da_dim=149, op_dim=384, d_model=128, num_gru_layers=1, dropout=0.3):
        super().__init__()
        self.da_fc = nn.Sequential(
            nn.Linear(da_dim, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.pipe_gru = nn.GRU(op_dim, d_model, num_gru_layers,
                               batch_first=True, bidirectional=True, dropout=dropout)
        pipe_out_dim = d_model * 2

        self.comparator = nn.Sequential(
            nn.Linear(d_model + pipe_out_dim * 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid(),
        )

    def _encode_pipe(self, ops, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(
            ops, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h_n = self.pipe_gru(packed)
        return torch.cat([h_n[-2], h_n[-1]], dim=-1)

    def forward(self, da, p1, p1len, p2, p2len):
        d_emb = self.da_fc(da)
        p1_emb = self._encode_pipe(p1, p1len)
        p2_emb = self._encode_pipe(p2, p2len)
        combined = torch.cat([d_emb, p1_emb, p2_emb], dim=-1)
        return self.comparator(combined)


# ============================================================
# 训练
# ============================================================

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for batch in tqdm(loader, desc="Train", leave=False):
        if "target" in batch:
            da = batch["da"].to(device)
            ops = batch["ops"].to(device)
            lengths = batch["lengths"].to(device)
            target = batch["target"].to(device)
            pred = model(da, ops, lengths)
            loss = criterion(pred, target)
        else:
            da = batch["da"].to(device)
            p1 = batch["p1"].to(device)
            p1len = batch["p1len"].to(device)
            p2 = batch["p2"].to(device)
            p2len = batch["p2len"].to(device)
            label = batch["label"].to(device)
            pred = model(da, p1, p1len, p2, p2len)
            loss = criterion(pred, label)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, criterion, device, mode="regression"):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []
    for batch in tqdm(loader, desc="Eval", leave=False):
        if mode == "regression":
            da = batch["da"].to(device)
            ops = batch["ops"].to(device)
            lengths = batch["lengths"].to(device)
            target = batch["target"].to(device)
            pred = model(da, ops, lengths)
            loss = criterion(pred, target)
            all_preds.extend(pred.cpu().numpy().flatten())
            all_labels.extend(target.cpu().numpy().flatten())
        else:
            da = batch["da"].to(device)
            p1 = batch["p1"].to(device)
            p1len = batch["p1len"].to(device)
            p2 = batch["p2"].to(device)
            p2len = batch["p2len"].to(device)
            label = batch["label"].to(device)
            pred = model(da, p1, p1len, p2, p2len)
            loss = criterion(pred, label)
            all_preds.extend(pred.cpu().numpy().flatten())
            all_labels.extend(label.cpu().numpy().flatten())
        total_loss += loss.item()

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    if mode == "regression":
        mae = np.abs(all_preds - all_labels).mean()
        rmse = np.sqrt(((all_preds - all_labels) ** 2).mean())
        return total_loss / len(loader), {"mae": float(mae), "rmse": float(rmse)}
    else:
        acc = ((all_preds > 0.5) == (all_labels > 0.5)).mean()
        return total_loss / len(loader), {"accuracy": float(acc)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="regression",
                        choices=["regression", "pairwise"])
    parser.add_argument("--precomputed_dir", type=str,
                        default=str(PROJECT / "experiments/tpot_adela/precomputed"))
    parser.add_argument("--meta_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str,
                        default=str(PROJECT / "experiments/tpot_adela/checkpoints"))
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--num_gru_layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--num_workers", type=int, default=16)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    precomp_dir = Path(args.precomputed_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)

    print(f"Mode: {args.mode}")
    print(f"Device: {device}")
    print(f"Loading precomputed data from {precomp_dir}...")

    # 加载 meta-features
    features, ids, mean, std, id_to_idx = load_meta_features(args.meta_path)
    da_dim = features.shape[1]
    print(f"  Meta-features: {len(ids)} datasets, dim={da_dim}")

    op_emb_path = precomp_dir / "operator_index.npz"

    # 创建数据集 (使用预计算数据)
    train_ds = PrecomputedTPOTDataset(
        precomp_dir / "train_data.npz", op_emb_path,
        id_to_idx, features, mean, std, mode=args.mode)
    val_ds = PrecomputedTPOTDataset(
        precomp_dir / "val_data.npz", op_emb_path,
        id_to_idx, features, mean, std, mode=args.mode)
    test_ds = PrecomputedTPOTDataset(
        precomp_dir / "test_data.npz", op_emb_path,
        id_to_idx, features, mean, std, mode=args.mode)

    print(f"  Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

    collate_fn = collate_regression if args.mode == "regression" else collate_pairwise
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, collate_fn=collate_fn,
                              prefetch_factor=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, collate_fn=collate_fn,
                            pin_memory=True, prefetch_factor=2)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, collate_fn=collate_fn,
                             pin_memory=True, prefetch_factor=2)

    # 创建模型
    ModelClass = RegressionSurrogate if args.mode == "regression" else PairwiseSurrogate
    model = ModelClass(da_dim=da_dim, op_dim=OP_DIM, d_model=args.d_model,
                       num_gru_layers=args.num_gru_layers,
                       dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {n_params:,} parameters")

    criterion = nn.MSELoss() if args.mode == "regression" else nn.BCELoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='min' if args.mode == 'regression' else 'max',
                                  factor=0.5, patience=3)

    best_metric = float("inf") if args.mode == "regression" else 0.0
    best_epoch = 0
    history = []

    print(f"\n{'='*50}")
    print(f"Training {args.mode} surrogate for {args.epochs} epochs")
    print(f"Batch size: {args.batch_size}, Workers: {args.num_workers}")
    print(f"{'='*50}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, metrics = evaluate(model, val_loader, criterion, device, mode=args.mode)
        scheduler.step(val_loss if args.mode == "regression" else -metrics.get("accuracy", 0))

        elapsed = time.time() - t0

        if args.mode == "regression":
            key_metric = metrics["rmse"]
            is_better = key_metric < best_metric
            metric_str = f"RMSE={key_metric:.4f} MAE={metrics['mae']:.4f}"
        else:
            key_metric = metrics["accuracy"]
            is_better = key_metric > best_metric
            metric_str = f"Acc={key_metric:.4f}"

        print(f"Epoch {epoch:3d} | train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
              f"{metric_str} | {elapsed:.0f}s")

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **metrics})

        if is_better:
            best_metric = key_metric
            best_epoch = epoch
            torch.save(model.state_dict(), output_dir / f"best_{args.mode}_surrogate.pt")
            print(f"  -> Best model saved (epoch {epoch})")

    # 测试
    print(f"\n{'='*50}")
    print("Final evaluation on test set")
    model.load_state_dict(torch.load(output_dir / f"best_{args.mode}_surrogate.pt"))
    test_loss, test_metrics = evaluate(model, test_loader, criterion, device, mode=args.mode)
    print(f"Test: loss={test_loss:.4f}, {test_metrics}")

    # 保存结果
    results = {
        "mode": args.mode,
        "best_epoch": best_epoch,
        "best_val_metric": float(best_metric),
        "test_metrics": {k: float(v) for k, v in test_metrics.items()},
        "test_loss": float(test_loss),
        "model_params": n_params,
        "config": {
            "da_dim": da_dim, "op_dim": OP_DIM, "d_model": args.d_model,
            "dropout": args.dropout, "batch_size": args.batch_size,
            "epochs": args.epochs, "lr": args.lr, "weight_decay": args.weight_decay,
        },
        "history": history,
    }
    with open(output_dir / f"{args.mode}_results.json", "w") as f:
        json.dump(results, f, indent=2, default=float)

    print(f"\nResults saved to {output_dir}/{args.mode}_results.json")


if __name__ == "__main__":
    main()
