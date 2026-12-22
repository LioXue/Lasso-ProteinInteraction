import argparse
import heapq
from itertools import count
import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader, random_split

from lpiB.dataset import BindingEnergyDataset, build_collate_fn, build_tokenizer
from lpiB.lpiLasso import LPILasso


def resolve_device(device="auto"):
    """解析计算设备：auto 优先 CUDA，否则回退到 CPU。"""
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    resolved = torch.device(device)
    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"指定了 CUDA 设备 {device}，但当前环境没有可用的 GPU"
            )
        if (resolved.index is not None
                and resolved.index >= torch.cuda.device_count()):
            raise RuntimeError(
                f"CUDA 设备索引超出范围: {device}，"
                f"当前可用 GPU 数量: {torch.cuda.device_count()}"
            )
    elif resolved.type != "cpu":
        raise ValueError(
            f"仅支持 auto、cpu、cuda 或 cuda:N 设备，收到: {device}"
        )
    return resolved


def build_parser():
    parser = argparse.ArgumentParser(description="LPI-Lasso 训练脚本")
    parser.add_argument(
        "--device", default="auto",
        help="计算设备: auto（默认，优先 CUDA）、cpu、cuda 或 cuda:N"
    )
    return parser


def set_seed(seed=42):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main(device="auto"):
    set_seed(42)
    csv_path = r"./data/train.csv"
    esm_model_name = "facebook/esm2_t6_8M_UR50D"
    lassoesm_path = "./LassoESM"
    device = resolve_device(device)
    batch_size = 32
    epochs = 500
    lr = 8e-5
    max_pro_len = 512
    max_lasso_len = 128
    train_ratio = 0.8
    patience = 100
    min_lr = 0.5e-6
    dropout = 0.4
    ban_dropout = 0.3
    T_0 = 20
    T_mult = 2
    top_n = 3

    model = LPILasso(
        esm_model_name=esm_model_name,
        lassoesm_model_name=lassoesm_path,
        h_dim=256,
        n_heads=3,
        k=2,
        dropout=dropout,
        ban_dropout=ban_dropout,
        freeze_esm=False,
        lassoesm_unfreeze=1
    )
    model.to(device)
    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    loss_fn = nn.MSELoss()

    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=T_0,
        T_mult=T_mult,
        eta_min=min_lr,
    )

    tokenizer = build_tokenizer(esm_model_name)
    full_dataset = BindingEnergyDataset(csv_path)

    train_size = int(train_ratio * len(full_dataset))
    print("训练集大小：", train_size)
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=build_collate_fn(tokenizer, max_pro_len, max_lasso_len)
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=build_collate_fn(tokenizer, max_pro_len, max_lasso_len)
    )

    best_r2 = -float('inf')
    best_loss = float('inf')
    best_loss_epoch = 0
    early_stop_counter = 0
    best_loss_model_state = None

    r2_top_heap = []
    tie_counter = count()

    def cpu_state_dict(model):
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    print("start training")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            seq1_ids = batch['seq1_ids'].to(device)
            seq1_mask = batch['seq1_mask'].to(device)
            seq2_ids = batch['seq2_ids'].to(device)
            seq2_mask = batch['seq2_mask'].to(device)
            energy = batch['energy'].to(device)

            optimizer.zero_grad()
            pred = model(seq1_ids, seq1_mask, seq2_ids, seq2_mask)
            loss = loss_fn(pred, energy)
            loss.backward()
            clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch in val_loader:
                seq1_ids = batch['seq1_ids'].to(device)
                seq1_mask = batch['seq1_mask'].to(device)
                seq2_ids = batch['seq2_ids'].to(device)
                seq2_mask = batch['seq2_mask'].to(device)
                energy = batch['energy'].to(device)

                pred = model(seq1_ids, seq1_mask, seq2_ids, seq2_mask)
                loss = loss_fn(pred, energy)
                val_loss += loss.item()
                all_preds.extend(pred.cpu().numpy().tolist())
                all_labels.extend(energy.cpu().numpy().tolist())

        avg_val_loss = val_loss / len(val_loader)

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        rmse = np.sqrt(np.mean((all_preds - all_labels) ** 2))
        mae = np.mean(np.abs(all_preds - all_labels))
        ss_res = np.sum((all_labels - all_preds) ** 2)
        ss_tot = np.sum((all_labels - np.mean(all_labels)) ** 2)
        ss_tot = float(ss_tot)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

        scheduler.step()

        current_lr = optimizer.param_groups[0]['lr']

        print(f"Epoch {epoch + 1:3d} | Train Loss: {avg_train_loss:.6f} | "
              f"Val Loss: {avg_val_loss:.6f} | RMSE: {rmse:.4f} | MAE: {mae:.4f} | R2: {r2:.4f} | LR: {current_lr:.2e}")

        need_loss_snap = avg_train_loss * avg_val_loss < best_loss
        need_r2_snap = (r2 > best_r2 - 0.05) and (len(r2_top_heap) < top_n or r2 > r2_top_heap[0][0])

        snapshot = None
        if need_loss_snap or need_r2_snap:
            snapshot = cpu_state_dict(model)

        if avg_train_loss * avg_val_loss < best_loss and snapshot is not None:
            best_loss = avg_train_loss * avg_val_loss
            best_loss_model_state = snapshot
            best_loss_epoch = epoch + 1

        if r2 > best_r2 - 0.05:
            if len(r2_top_heap) < top_n or r2 > r2_top_heap[0][0]:
                entry = (r2, next(tie_counter), epoch + 1, snapshot)
                if len(r2_top_heap) < top_n:
                    heapq.heappush(r2_top_heap, entry)
                else:
                    heapq.heapreplace(r2_top_heap, entry)
            if r2 > best_r2:
                best_r2 = r2
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            if early_stop_counter >= patience:
                print("早停触发！")
                break

    r2_top_sorted = sorted(r2_top_heap, key=lambda x: x[0], reverse=True)
    for rank, (r2_val, _, ep, state) in enumerate(r2_top_sorted, 1):
        path = f"./model_weight/lpiLasso{rank}.pth"
        torch.save(state, path)
        print(f"加载R2模型lpiLasso{rank},pth, epoch{ep}, r2{r2_val:.4f}")

    if best_loss_model_state is not None:
        torch.save(best_loss_model_state, "./model_weight/lpiLassoLoss.pth")
        print(f"加载最佳Loss模型, Epoch{best_loss_epoch}, Best Loss{best_loss:.6f}")
    else:
        torch.save(cpu_state_dict(model), "./model_weight/lpiLassoLoss.pth")
    print("training finished")


if __name__ == "__main__":
    main(build_parser().parse_args().device)
