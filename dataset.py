import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer


class BindingEnergyDataset(Dataset):
    """ 训练/验证数据集：蛋白序列、lasso 序列与结合能标签 """

    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        protein_seq = row['protein seq']
        lasso_seq = row['lasso seq']
        energy = row['energy']
        return {
            'protein_seq': protein_seq,
            'lasso_seq': lasso_seq,
            'energy': torch.tensor(energy, dtype=torch.float32)
        }


class PairDataset(Dataset):
    """ 预测数据集：只需要蛋白序列和 lasso 序列 """

    def __init__(self, csv_path):
        self.df = pd.read_csv(csv_path)
        required_cols = {'protein seq', 'lasso seq'}
        if not required_cols.issubset(self.df.columns):
            raise ValueError(
                f"CSV 必须包含列 {required_cols}，当前列为：{list(self.df.columns)}"
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        return {
            'protein_seq': row['protein seq'],
            'lasso_seq': row['lasso seq'],
        }


def collate_fn(batch, tokenizer, max_pro_len, max_lasso_len):
    """ 将样本分词成模型输入，有标签时同时返回 energy """
    protein_seqs = [item['protein_seq'] for item in batch]
    lasso_seqs = [item['lasso_seq'] for item in batch]

    tok1 = tokenizer(protein_seqs, return_tensors='pt',
                     max_length=max_pro_len, truncation=True, padding=True)
    tok2 = tokenizer(lasso_seqs, return_tensors='pt',
                     max_length=max_lasso_len, truncation=True, padding=True)

    output = {
        'seq1_ids': tok1['input_ids'],
        'seq1_mask': tok1['attention_mask'],
        'seq2_ids': tok2['input_ids'],
        'seq2_mask': tok2['attention_mask'],
    }

    # 训练/验证批次含 energy；预测批次不包含该字段。
    if batch and 'energy' in batch[0]:
        output['energy'] = torch.stack(
            [item['energy'] for item in batch], dim=0
        )

    return output


def build_tokenizer(esm_model_name):
    """ 加载训练和预测共用的 ESM tokenizer """
    return AutoTokenizer.from_pretrained(esm_model_name)


def build_collate_fn(tokenizer, max_pro_len, max_lasso_len):
    """ 为 DataLoader 生成固定 tokenizer 与序列长度上限的 collate 函数 """
    def _collate(batch):
        return collate_fn(batch, tokenizer, max_pro_len, max_lasso_len)

    return _collate
