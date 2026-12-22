import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm
from transformers import AutoModel
from lpiB.ban import BANLayer

class LPILasso(nn.Module):
    def __init__(self,
                 esm_model_name='facebook/esm2_t6_8M_UR50D',
                 lassoesm_model_name='./LassoESM',
                 h_dim=1024,          # BAN 隐藏维度
                 n_heads=8,           # 注意力头数
                 k=3,                 # 低秩分解参数
                 dropout=0.3,
                 ban_dropout=0.3,
                 freeze_esm=False,    # ESM 冻结
                 lassoesm_unfreeze=0, # LassoESM 解冻，传入 -1 解冻全部参数
                 output_dim=1):
        super().__init__()

        # ESM编码器
        self.esm = AutoModel.from_pretrained(esm_model_name)
        self.esm_emb_dim = self.esm.config.hidden_size  # 320

        # LassoESM编码器
        self.lassoesm = AutoModel.from_pretrained(lassoesm_model_name)
        self.lassoesm_emb_dim = self.lassoesm.config.hidden_size  # 1280

        if freeze_esm:
            for param in self.esm.parameters():
                param.requires_grad = False

        for param in self.lassoesm.parameters():
            param.requires_grad = False

        if lassoesm_unfreeze == -1:
            for param in self.lassoesm.parameters():
                param.requires_grad = True
        elif lassoesm_unfreeze > 0:
            total_layers = len(self.lassoesm.encoder.layer)
            for i in range(total_layers - lassoesm_unfreeze, total_layers):
                for param in self.lassoesm.encoder.layer[i].parameters():
                    param.requires_grad = True

        # 双线性注意力融合层（v=protein特征， q=lasso特征）
        self.ban = weight_norm(
            BANLayer(v_dim=self.esm_emb_dim,
                     q_dim=self.lassoesm_emb_dim,
                     h_dim=h_dim,
                     h_out=n_heads,
                     k=k,
                     dropout=ban_dropout,),
            name='h_mat', dim=None
        )

        # 回归头
        self.fc1 = nn.Linear(h_dim, 512)
        self.fc2 = nn.Linear(512, 128)
        self.out = nn.Linear(128, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def extract_aa_tokens(self, token_embeddings, input_ids):
        """
        去掉 <CLS>/<EOS>/<PAD>，只保留氨基酸 token（id >= 4）
        """
        aa_mask = input_ids >= 4
        aa_embs = []
        for i in range(token_embeddings.size(0)):
            aa_embs.append(token_embeddings[i][aa_mask[i]])
        max_len = max(emb.size(0) for emb in aa_embs) if aa_embs else 1
        dim = token_embeddings.size(-1)   # 自动适应编码器维度
        padded = torch.zeros(len(aa_embs), max_len, dim,
                             device=token_embeddings.device)
        for i, emb in enumerate(aa_embs):
            padded[i, :emb.size(0)] = emb
        return padded

    def forward(self, seq1_ids, seq1_mask, seq2_ids, seq2_mask):
        out1 = self.esm(input_ids=seq1_ids, attention_mask=seq1_mask)
        out2 = self.lassoesm(input_ids=seq2_ids, attention_mask=seq2_mask)

        feat1 = self.extract_aa_tokens(out1.last_hidden_state, seq1_ids)   # (B, L1, 320)
        feat2 = self.extract_aa_tokens(out2.last_hidden_state, seq2_ids)   # (B, L2, 1280)

        # 双线性注意力融合
        fused, _ = self.ban(feat1, feat2)   # (B, h_dim)

        # MLP 预测
        x = self.fc1(fused)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.out(x)
        return x.squeeze(-1)
