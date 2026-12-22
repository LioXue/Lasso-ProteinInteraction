import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from lpiB.dataset import PairDataset, build_collate_fn, build_tokenizer
from lpiB.lpiLasso import LPILasso
from lpiB.train import resolve_device

def predict(model, dataloader, device, verbose=False,
            batch_size=None, dataset_size=None):
    """在 DataLoader 上执行推理并返回预测 """
    model.eval()
    all_preds = []

    with torch.no_grad():
        for step, batch in enumerate(dataloader, start=1):
            seq1_ids = batch['seq1_ids'].to(device)
            seq1_mask = batch['seq1_mask'].to(device)
            seq2_ids = batch['seq2_ids'].to(device)
            seq2_mask = batch['seq2_mask'].to(device)

            pred = model(seq1_ids, seq1_mask, seq2_ids, seq2_mask)
            all_preds.extend(pred.detach().cpu().numpy().tolist())

            if verbose and step % 10 == 0:
                done = min(step * batch_size, dataset_size)
                print(f"已预测 {done}/{dataset_size}")

    return np.array(all_preds)


def build_parser():
    parser = argparse.ArgumentParser(description="LPI-Lasso 推理脚本")
    parser.add_argument(
        "--mode", choices=("predict", "test"), default="predict",
        help="可选择 predict 用于预测，test 用于测试"
    )
    parser.add_argument("--csv", default=None, help="输入 CSV 路径")
    parser.add_argument("--output", default=None, help="输出 CSV 路径")
    parser.add_argument("--weights", default="./model_weight/lpiLasso1.pth",
                        help="模型权重路径")
    parser.add_argument(
        "--device", default="auto",
        help="计算设备: auto（默认，优先 CUDA）、cpu、cuda 或 cuda:N"
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-pro-len", type=int, default=512)
    parser.add_argument("--max-lasso-len", type=int, default=128)
    parser.add_argument("--h-dim", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=3)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--esm-model-name",
                        default="facebook/esm2_t6_8M_UR50D")
    parser.add_argument("--lassoesm-path", default="./LassoESM")
    return parser


def print_regression_metrics(df, pred_column):
    """ 打印测试集回归指标 """
    true = df['energy'].values.astype(np.float64)
    pred = df[pred_column].values.astype(np.float64)

    diff = pred - true
    mse = np.mean(diff ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(diff))
    var_diff = np.var(diff)
    var_pred = np.var(pred)
    var_true = np.var(true)

    ss_res = np.sum((true - pred) ** 2)
    ss_tot = np.sum((true - true.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    print("\n测试集评估")
    print(f"样本数      : {len(true)}")
    print(f"MSE         : {mse:.6f}")
    print(f"RMSE        : {rmse:.6f}")
    print(f"MAE         : {mae:.6f}")
    print(f"R²          : {r2:.6f}")
    print(f"真实值方差  : {var_true:.6f}")
    print(f"预测值方差  : {var_pred:.6f}")
    print(f"残差方差    : {var_diff:.6f}")
    print(f"真实均值/预测均值: {true.mean():.4f} / {pred.mean():.4f}")


def main(argv=None):
    args = build_parser().parse_args(argv)

    is_test = args.mode == "test"
    csv_path = args.csv
    output_csv = args.output
    pred_column = 'pred_energy' if is_test else 'predicted_energy'

    device = resolve_device(args.device)
    if is_test:
        print(f"使用设备: {device}")
    else:
        print(f"使用设备: {device}")

    tokenizer = build_tokenizer(args.esm_model_name)
    dataset = PairDataset(csv_path)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=build_collate_fn(
            tokenizer, args.max_pro_len, args.max_lasso_len
        )
    )

    model = LPILasso(
        esm_model_name=args.esm_model_name,
        lassoesm_model_name=args.lassoesm_path,
        h_dim=args.h_dim,
        n_heads=args.n_heads,
        k=args.k,
        dropout=0.4,
        ban_dropout=0.3,
        freeze_esm=False,
        lassoesm_unfreeze=2 if is_test else 1,
    )

    state_dict = torch.load(args.weights, map_location="cpu")
    if is_test and all(kk.startswith("module.") for kk in state_dict.keys()):
        state_dict = {
            kk.replace("module.", "", 1): vv
            for kk, vv in state_dict.items()
        }
    model.load_state_dict(state_dict, strict=True)
    model.to(device)

    if is_test:
        print("已加载模型权重：", args.weights)

    preds = predict(
        model,
        loader,
        device,
        verbose=not is_test,
        batch_size=args.batch_size,
        dataset_size=len(dataset),
    )

    df = pd.read_csv(csv_path)

    if is_test:
        assert len(df) == len(preds), \
            f"样本数不一致: csv={len(df)}, preds={len(preds)}"
    elif len(preds) != len(df):
        raise RuntimeError(
            f"预测数量与 CSV 行数不一致：preds={len(preds)}, rows={len(df)}"
        )

    df[pred_column] = preds
    df.to_csv(output_csv, index=False)

    if is_test:
        print(f"已保存预测结果至：{output_csv}")
        if 'energy' in df.columns:
            print_regression_metrics(df, pred_column)
        else:
            print("测试集 csv 中没有 'energy' 列，跳过指标计算。")
    else:
        print(f"预测完成，结果已保存到: {output_csv}")
        print(df[['protein seq', 'lasso seq', 'predicted_energy']].head())


if __name__ == "__main__":
    main()
