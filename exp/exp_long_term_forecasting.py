from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric
import pandas as pd
import torch
import torch.nn as nn
from torch import optim
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaModel, LlamaTokenizer, GPT2Config, GPT2Model, GPT2Tokenizer, BertConfig, \
    BertModel, BertTokenizer
from transformers import AutoConfig, AutoModel, AutoTokenizer,LlamaForCausalLM
import os
import time
import warnings
import numpy as np
import matplotlib.pyplot as plt
import json
import math

def norm(input_emb):
    input_emb=input_emb- input_emb.mean(1, keepdim=True).detach()
    input_emb=input_emb/torch.sqrt(
        torch.var(input_emb, dim=1, keepdim=True, unbiased=False) + 1e-5)

    return input_emb

def linear_anneal(epoch, max_epoch, start=0.0, end=1.0):
    t = min(epoch / max_epoch, 1.0)

    return start + t * (end - start)


class MLP(nn.Module):
    def __init__(self, layer_sizes, dropout_rate=0.5):
        super().__init__()
        self.layers = nn.ModuleList()
        self.dropout = nn.Dropout(dropout_rate)
        for i in range(len(layer_sizes) - 1):
            self.layers.append(nn.Linear(layer_sizes[i], layer_sizes[i+1]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
                x = self.dropout(x)
        return x
warnings.filterwarnings('ignore')


class CoAttention(nn.Module):
    def __init__(self, dim_kv=512, dim_q=12, seq_len=24):
        super().__init__()
        self.q_proj = nn.Linear(dim_q, dim_q)  # project k to (b, 24, 12)
        self.k_proj = nn.Linear(dim_kv, dim_q)  # project k to (b, 5, 12)
        # self.v_proj = nn.Linear(dim_kv, dim_q)  # project v to (b, 5, 12)
        self.linear = nn.Linear(seq_len, dim_q)

    def forward(self, q, k, v, mask=None):
        # q: (b, 24, 12), k: (b, 5, 512), v: (b, 5, 512)
        b, q_len, dim_q = q.shape
        _, kv_len, dim_kv = k.shape

        # Project k, v -> (b, 5, 12)
        q_proj = self.q_proj(q)
        k_proj = self.k_proj(k)
        # v_proj = self.v_proj(v)

        # Co-attention
        qk = torch.bmm(q_proj, k_proj.transpose(1, 2))  # (b, 24, 5)
        a_q = F.softmax(qk, dim=1)
        a_k = F.softmax(qk, dim=2)
        c_q = torch.bmm(a_q, k_proj)  # (b, 24, 12)
        c_k = torch.bmm(a_k.transpose(1,2), torch.cat((q, c_q), 2)) # (b, 5, dim_q*2)
        attn = self.linear(c_k.transpose(1,2))  # (b, dim_q, 12)
        # print(attn.shape)


        return attn

class CoAttention_new(nn.Module):
    def __init__(self, dim_kv=512, dim_q=12, dropout=0.1):
        super().__init__()

        # factual text: (B, L_f, 12) -> (B, L_f, 12)
        self.q_proj = nn.Linear(dim_q, dim_q)

        # time-series: (B, L_ts, 512) -> (B, L_ts, 12)
        self.k_proj = nn.Linear(dim_kv, dim_q)

        # [text feature; TS-aware text context] = 24 dim -> 12 dim
        self.out_proj = nn.Linear(dim_q * 2, dim_q)

        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v=None, mask=None):
        """
        q: factual text embedding
           shape = (B, L_f, dim_q), e.g. (32, 24, 12)

        k: time-series encoder embedding
           shape = (B, L_ts, dim_kv), e.g. (32, 24, 512)

        return:
           TST_f: fact-text-guided time-series embedding
           shape = (B, L_ts, dim_q), e.g. (32, 24, 12)
        """
        # 1. Projection to shared fusion space
        q_txt = self.q_proj(q)     # (B, L_f, 12)
        x_ts = self.k_proj(k)      # (B, L_ts, 12)

        d = q_txt.size(-1)

        # 2. Similarity matrix: factual text x time-series
        S = torch.bmm(q_txt, x_ts.transpose(1, 2)) / math.sqrt(d)
        # S: (B, L_f, L_ts)

        # 3. factual text -> time-series attention
        A_f2ts = F.softmax(S, dim=-1)          # (B, L_f, L_ts)
        A_f2ts = self.dropout(A_f2ts)

        # TS-aware factual context
        c_txt = torch.bmm(A_f2ts, x_ts)        # (B, L_f, 12)

        # 4. Enhanced factual context
        h_txt = torch.cat([q_txt, c_txt], dim=-1)  # (B, L_f, 24)

        # 5. time-series -> factual text attention
        A_ts2f = F.softmax(S.transpose(1, 2), dim=-1)  # (B, L_ts, L_f)
        A_ts2f = self.dropout(A_ts2f)

        # 6. Each TS position aggregates factual contexts
        c_ts = torch.bmm(A_ts2f, h_txt)        # (B, L_ts, 24)

        # 7. Fact-guided TS embedding
        guided_ts = self.out_proj(c_ts)        # (B, L_ts, 12)

        # residual: projected TS representation + factual guidance
        TST_f = x_ts + guided_ts               # (B, L_ts, 12)

        return TST_f

class CrossAttentionLayer(nn.Module):
    def __init__(self, query_dim, kv_dim, n_heads, output_dim, pred_len):
        super().__init__()
        assert query_dim % n_heads == 0, "query_dim must be divisible by n_heads"
        assert kv_dim % n_heads == 0, "kv_dim must be divisible by n_heads"

        self.n_heads = n_heads
        self.head_dim_q = query_dim // n_heads
        self.head_dim_kv = kv_dim // n_heads

        # Q, K, V projection
        self.q_proj = nn.Linear(query_dim, query_dim)
        self.k_proj = nn.Linear(kv_dim, query_dim)
        self.v_proj = nn.Linear(kv_dim, query_dim)

        # Output projection
        # self.norm1 = nn.LayerNorm(query_dim)
        # self.norm2 = nn.LayerNorm(query_dim)
        # self.act1 = nn.LeakyReLU()
        # self.dropout = nn.Dropout(0.1)
        # self.out_proj = nn.Linear(query_dim, query_dim)
        # # self.out_proj2 = nn.Linear(query_dim, output_dim)
        # self.mlp = nn.Sequential(nn.Linear(query_dim, pred_len), nn.LeakyReLU())
        # self.film_net = nn.Sequential(
        #     nn.Linear(query_dim, query_dim//2),
        #     nn.ReLU(),
        #     nn.Linear(query_dim//2, pred_len*2),  # 48 for scale + 48 for shift
        # )
        # self.pred_len = pred_len

    def forward(self, queries, keys, values, mask=None, return_attn=True):
        B, L_q, _ = queries.shape
        B, L_kv, _ = keys.shape

        # Project Q, K, V
        Q = self.q_proj(queries)  # (B, L_q, D_q)
        K = self.k_proj(keys)     # (B, L_kv, D_q)
        V = self.v_proj(values)   # (B, L_kv, D_q)

        # Split into heads
        Q = Q.view(B, L_q, self.n_heads, self.head_dim_q).transpose(1, 2)  # (B, H, L_q, D_hq)
        K = K.view(B, L_kv, self.n_heads, self.head_dim_q).transpose(1, 2) # (B, H, L_kv, D_hq)
        V = V.view(B, L_kv, self.n_heads, self.head_dim_q).transpose(1, 2) # (B, H, L_kv, D_hq)

        # Scaled Dot-Product Attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim_q ** 0.5)  # (B, H, L_q, L_kv)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attn_weights = F.softmax(scores, dim=-1)  # (B, H, L_q, L_kv)

        attn_output = torch.matmul(attn_weights, V)  # (B, H, L_q, D_hq)

        # Merge heads
        attn_output = attn_output.transpose(1, 2).contiguous()  # (B, L_q, H, D_hq)
        attn_output = attn_output.view(B, L_q, -1)  # (B, L_q, D_q)

        # print(f"attn_output, {attn_output.shape}")
        attn_output = queries + attn_output  # Residual connection

        if return_attn:
            return attn_output, attn_weights, Q, K

        # y = attn_output = self.norm1(attn_output)
        # y = self.dropout(self.act1(y))
        # attn_output = self.norm2(attn_output+y)

        # attn_output = self.out_proj(attn_output)
        # # print(f"attn_output, {attn_output.shape}") # attn_output, torch.Size([32, head, q_dim])


        # # Final projection
        # attn_out = attn_output.mean(dim=1)
        # film_params = self.film_net(attn_out)

        # scale, shift = film_params[:,:self.pred_len], film_params[:,self.pred_len:]
        # scale = scale.unsqueeze(-1)
        # shift = shift.unsqueeze(-1)
        # # residual = F.interpolate(attn_output.transpose(1,2), size=self.pred_len, mode="linear").transpose(1,2)
        # residual = self.mlp(attn_output)
        # residual = residual.permute(0,2,1)[:,:,:1]
        # # print("attn_output mean:", attn_output.abs().mean().item(), "residual mean:", residual.abs().mean().item())

        return attn_output

# def kl_normal(mu_q, logvar_q, mu_p, logvar_p):
#     # closed-form KL(N(q)||N(p))
#     kld = 0.5 * ((var_q / var_p) + ((mu_p - mu_q).pow(2) / var_p) - 1 + (logvar_p - logvar_q))
#     return kld.sum(-1).mean()

def kl_normal(mu_q, logvar_q, mu_p, logvar_p):
    # KL(q || p)
    # 0.5 * sum( log(sigma_p^2/sigma_q^2) + (sigma_q^2 + (mu_q-mu_p)^2)/sigma_p^2 - 1 )
    var_q = logvar_q.exp()
    var_p = logvar_p.exp()
    term1 = (logvar_p - logvar_q)
    term2 = (var_q + (mu_q - mu_p).pow(2)) / var_p
    return 0.5 * torch.sum(term1 + term2 - 1, dim=-1).mean()


def attn_entropy(attn):
    """attn: (B, H, Lq, Lk) -> per-sample entropy averaged over heads/queries, shape (B,)"""
    eps = 1e-9
    p = attn.clamp(min=eps)
    ent = -(p * p.log()).sum(dim=-1)      # (B,H,Lq)
    return ent.mean(dim=(1, 2))           # (B,)


class PrivatePriorNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim * 2)  # [mu, logvar]
        )

    def forward(self, x):
        h = self.net(x)
        mu, logvar = h.chunk(2, dim=-1)
        return mu, logvar

# Approximate mutual information minimization via covariance penalty
def latent_mi_loss(z):
    # z: [B, D]
    B, D = z.size()
    z_centered = z - z.mean(dim=0, keepdim=True)
    cov = (z_centered.t() @ z_centered) / (B - 1)
    # zero diagonal
    diag = torch.diag(torch.diag(cov))
    off_diag = cov - diag
    # penalty is sum of squared off-diagonal
    return (off_diag ** 2).sum()

def cross_latent_mi_loss(z1, z2):
    z1 = z1 - z1.mean(0)
    z2 = z2 - z2.mean(0)
    cov = (z1.T @ z2) / (z1.size(0) - 1)
    return (cov ** 2).sum()

def _center_gram(K):
    # K: (B,B)
    B = K.size(0)
    one = torch.ones((B, B), device=K.device) / B
    return K - one @ K - K @ one + one @ K @ one

def linear_cka(X, Y, eps=1e-12):
    """
    X: (B, Dx)
    Y: (B, Dy)
    returns scalar CKA in [0,1] (usually)
    """
    # Gram matrices
    K = X @ X.t()
    L = Y @ Y.t()
    Kc = _center_gram(K)
    Lc = _center_gram(L)

    hsic = (Kc * Lc).sum()
    var1 = (Kc * Kc).sum().clamp_min(eps)
    var2 = (Lc * Lc).sum().clamp_min(eps)
    return hsic / torch.sqrt(var1 * var2)

class CALayer(nn.Module):
    def __init__(self,embedding_dim=13,embedding_seq = 26,d_model=512, seq_len=24,text_embedding_dim=12, pred_len=6, prior_hidden_dim=64, gate_amplitude=0.8):
        super(CALayer, self).__init__()
        self.text_embedding_dim = text_embedding_dim
        self.pred_len = pred_len
        self.flag = False

        self.gate_amplitude = gate_amplitude

        self.pre_emb = nn.Sequential(nn.Conv1d(embedding_seq, seq_len, 1, 1), nn.Linear(embedding_dim, d_model))

        # self.mu_ts = nn.Linear(d_model, text_embedding_dim)
        # self.logvar_ts = nn.Linear(d_model, text_embedding_dim)
        # self.mu_tf = nn.Linear(text_embedding_dim, text_embedding_dim)
        # self.logvar_tf = nn.Linear(text_embedding_dim, text_embedding_dim)
        # self.mu_tp = nn.Linear(text_embedding_dim, text_embedding_dim)
        # self.logvar_tp = nn.Linear(text_embedding_dim, text_embedding_dim)

        # posterior parameter layers (q) for TF and TP
        self.mu_tf = nn.Linear(text_embedding_dim, text_embedding_dim)
        self.logvar_tf = nn.Linear(text_embedding_dim, text_embedding_dim)
        self.mu_tp = nn.Linear(text_embedding_dim, text_embedding_dim)
        self.logvar_tp = nn.Linear(text_embedding_dim, text_embedding_dim)

        # Private Prior Networks (p) for TF and TP
        self.prior_tf = PrivatePriorNetwork(input_dim=d_model,
                                            hidden_dim=prior_hidden_dim,
                                            latent_dim=text_embedding_dim)
        self.prior_tp = PrivatePriorNetwork(input_dim=text_embedding_dim,
                                            hidden_dim=prior_hidden_dim,
                                            latent_dim=text_embedding_dim)

        #self.coattn = CoAttention(d_model, self.text_embedding_dim, seq_len)
        self.coattn = CoAttention_new(dim_kv=d_model, dim_q=self.text_embedding_dim, dropout=0.1)
        self.ca1 = CrossAttentionLayer(
            query_dim=self.text_embedding_dim,
            kv_dim=self.text_embedding_dim,
            n_heads=4,
            output_dim=self.text_embedding_dim,
            pred_len=self.pred_len
        )
        self.ca2 = CrossAttentionLayer(
            query_dim=self.text_embedding_dim,
            kv_dim=self.text_embedding_dim,
            n_heads=4,
            output_dim=self.text_embedding_dim,
            pred_len=self.pred_len
        )
        self.ca_fusion = nn.Sequential(nn.Conv1d(seq_len, 1, 1, 1), nn.LeakyReLU())
        self.linear = nn.Linear(self.text_embedding_dim*2, self.pred_len)
        self.dropout = nn.Dropout(0.1)
        self.norm = nn.LayerNorm(1)

        self.h_f_bn = nn.BatchNorm1d(text_embedding_dim, affine=False)
        self.h_p_bn = nn.BatchNorm1d(text_embedding_dim, affine=False)

        self.gate_net = nn.Sequential(
            nn.Linear(text_embedding_dim * 2 + 3, text_embedding_dim),
            nn.ReLU(),
            nn.Linear(text_embedding_dim, 1),   # batch-wise scalar gate
            nn.Sigmoid()
        )
        self.eps = 1e-6
        self.to_d_model = nn.Linear(self.text_embedding_dim * 2, d_model, bias=True)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, prompt_emb, preds_prompt_emb, encoder_emb):
        prompt_emb = F.normalize(prompt_emb, p=2, dim=2)
        preds_prompt_emb = F.normalize(preds_prompt_emb, p=2, dim=2)
        encoder_emb = F.normalize(encoder_emb, p=2, dim=1)

        encoder_emb = self.pre_emb(encoder_emb)

        coattn_out = self.coattn(prompt_emb, encoder_emb, encoder_emb)
        # ca1 = self.ca1(preds_prompt_emb, coattn_out, coattn_out)
        # ca2 = self.ca2(coattn_out, preds_prompt_emb, preds_prompt_emb)

        ca1_out, ca1_attn, ca1_Q, ca1_K = self.ca1(preds_prompt_emb, coattn_out, coattn_out, return_attn=True)
        ca2_out, ca2_attn, ca2_Q, ca2_K = self.ca2(coattn_out, preds_prompt_emb, preds_prompt_emb, return_attn=True)
        ca1 = ca1_out
        ca2 = ca2_out

        # --- KL TF: align TS -> Fact latent distribution ---
        # compute TS context for prior
        h_ts = encoder_emb.mean(dim=1)
        # posterior q(z_fact | fact)
        h_f = prompt_emb.mean(dim=1)
        h_f = self.h_f_bn(h_f)
        mu_f, logv_f = self.mu_tf(h_f), self.logvar_tf(h_f)
        z_f = self.reparameterize(mu_f, logv_f)
        # prior p(z_fact | ts)
        mu_f_prior, logv_f_prior = self.prior_tf(h_ts)
        L_TF = kl_normal(mu_f, logv_f, mu_f_prior, logv_f_prior)

        # --- KL TP: align CoAtt -> Pred latent distribution ---
        # posterior q(z_pred | pred)
        h_p = preds_prompt_emb.mean(dim=1)
        h_p = self.h_p_bn(h_p)
        mu_p, logv_p = self.mu_tp(h_p), self.logvar_tp(h_p)
        z_p = self.reparameterize(mu_p, logv_p)
        # prior p(z_pred | coattn_out)
        h_c = coattn_out.mean(dim=1)
        mu_p_prior, logv_p_prior = self.prior_tp(h_c)
        L_TP = kl_normal(mu_p, logv_p, mu_p_prior, logv_p_prior)

        # --- MI Regularization for latent disentanglement ---
        MI_loss_f = latent_mi_loss(z_f)
        MI_loss_p = latent_mi_loss(z_p)
        MI_cross = cross_latent_mi_loss(z_f, z_p)



        cat = torch.cat((ca1, ca2), dim=-1)  # (B, seq_len, 2*text_dim)

        # --- Gate ---
        u = logv_p.mean(dim=-1, keepdim=True)            # (B, 1)
        g_unc = torch.sigmoid(-u)                        # high variance -> small gate

        z_ts_local = self.coattn.k_proj(encoder_emb).mean(dim=1)   # (B, text_dim)
        z_txt_local = prompt_emb.mean(dim=1)                       # (B, text_dim)
        cos_ts_txt = F.cosine_similarity(
            F.normalize(z_ts_local, dim=-1), F.normalize(z_txt_local, dim=-1), dim=-1
        ).unsqueeze(-1)                                            # (B, 1)
        ent_ca1 = attn_entropy(ca1_attn).unsqueeze(-1)              # (B, 1)
        ent_ca2 = attn_entropy(ca2_attn).unsqueeze(-1)              # (B, 1)

        gate_in = torch.cat([mu_p, logv_p, cos_ts_txt, ent_ca1, ent_ca2], dim=-1)  # (B, 2d+3), gradient
        gate_net_raw = self.gate_net(gate_in)             # (B, 1)

        g = gate_net_raw               # (B, 1)
        if os.environ.get("GATE_DEBUG") == "1":
            print(f"[GATE_DEBUG] gate_net_raw={gate_net_raw.mean().item():.4f} "
                  f"g_unc(unused)={g_unc.mean().item():.4f} MI_loss_p={MI_loss_p.item():.4f} "
                  f"g_final={g.mean().item():.4f}")

        multiplier = 1 + self.gate_amplitude * (2 * g - 1)   # (B, 1), range [1-amp, 1+amp]

        # --- (1) prediction-level fusion output: fus_pred ---
        fus = self.ca_fusion(cat)                              # (B, 1, 2*text_dim)
        fus_pred = self.linear(self.dropout(fus)).transpose(1, 2)  # (B, pred_len, 1)
        fus_pred = fus_pred * multiplier.unsqueeze(1)

        # --- (2) embedding-level fusion output: fused_enc ---
        delta_enc = self.to_d_model(cat)             # (B, seq_len, d_model)
        delta_enc = delta_enc * multiplier.unsqueeze(1)
        fused_enc = encoder_emb + delta_enc          # (B, seq_len, d_model), residual

        return fus_pred, fused_enc, L_TF, L_TP, MI_loss_f, MI_loss_p, MI_cross, {
            "ca1": ca1_attn, "ca2": ca2_attn,
            "gate": g.detach(),
            "gate_raw": g,
            "multiplier": multiplier.detach(),
            "gate_net_raw": gate_net_raw.detach(),
            "gate_unc": g_unc.detach(),
            "mi_loss_p_val": MI_loss_p.detach(),
            "z_f": z_f.detach(),
            "z_p": z_p.detach(),
            "mu_f": mu_f.detach(),
            "mu_p": mu_p.detach(),
            "h_ts": h_ts.detach(),
            "h_c": h_c.detach(),
        }

class Exp_Long_Term_Forecast(Exp_Basic):
    def __init__(self, args):
        args.task_name = 'long_term_forecast'
        super(Exp_Long_Term_Forecast, self).__init__(args)
        configs=args
        self.text_path=configs.text_path
        self.prompt_weight=configs.prompt_weight
        self.prior_weight = configs.prior_weight

        self.mi_weight = configs.mi_weight
        self.nce_weight = configs.nce_weight
        self.nce_tau = getattr(args, 'nce_tau', 0.07)

        self.gate_aux_weight = getattr(args, 'gate_aux_weight', 0.0)
        self.gate_aux_margin = getattr(args, 'gate_aux_margin', 0.05)
        self.train_corrupt_mode = getattr(args, 'train_corrupt_mode', 'none')
        self.train_corrupt_frac = getattr(args, 'train_corrupt_frac', 0.3)
        self.train_corrupt_noise_std = getattr(args, 'train_corrupt_noise_std', 1.0)
        self.exclude_corrupted_from_main_loss = getattr(args, 'exclude_corrupted_from_main_loss', True)

        self.attribute="final_sum"
        self.type_tag=configs.type_tag
        self.text_len=configs.text_len
        self.d_llm = configs.llm_dim
        self.pred_len=configs.pred_len
        self.text_embedding_dim = configs.text_emb
        self.pool_type=configs.pool_type
        self.use_fullmodel=configs.use_fullmodel
        self.hug_token=configs.huggingface_token
        mlp_sizes=[self.d_llm,int(self.d_llm/8),self.text_embedding_dim]
        self.Doc2Vec=False
        if mlp_sizes is not None:
            # self.mlp = MLP(mlp_sizes,dropout_rate=0.3)
            self.mlp = nn.Sequential(
                nn.Linear(mlp_sizes[0], mlp_sizes[1]),
                nn.ReLU(),
                nn.Linear(mlp_sizes[1], mlp_sizes[2]),
                nn.ReLU(),
                nn.Dropout(0.3)
            )

            # print number of parameters of self.model
            num_params = sum(p.numel() for p in self.model.parameters())
            print(f'Number of parameters in TS model: {num_params}')
            # print number of parameters of self.mlp
            num_params_mlp = sum(p.numel() for p in self.mlp.parameters())
            print(f'Number of parameters in MLP: {num_params_mlp}')
            print(f'Total number of parameters: {num_params + num_params_mlp}')
        else:
            self.mlp = None
        if self.args.model == 'iTransformer':
            self.ca_layer = CALayer(embedding_dim = self.args.d_model, embedding_seq = 5, d_model = self.args.d_model, seq_len = self.args.seq_len, text_embedding_dim = self.text_embedding_dim, pred_len = self.pred_len, gate_amplitude = getattr(self.args, 'gate_amplitude', 0.8)).to(self.device)
        elif self.args.model == 'PatchTST':
            self.ca_layer = CALayer(embedding_dim = self.args.d_model, embedding_seq = self.args.enc_in *4, d_model = self.args.d_model, seq_len = self.args.seq_len, text_embedding_dim = self.text_embedding_dim, pred_len = self.pred_len, gate_amplitude = getattr(self.args, 'gate_amplitude', 0.8)).to(self.device)
        elif self.args.model == 'Crossformer':
            self.ca_layer = CALayer(embedding_dim = self.args.d_model, embedding_seq = self.args.enc_in, d_model = self.args.d_model, seq_len = self.args.seq_len, text_embedding_dim = self.text_embedding_dim, pred_len = self.pred_len, gate_amplitude = getattr(self.args, 'gate_amplitude', 0.8)).to(self.device)
        elif self.args.model == 'DLinear':
            self.ca_layer = CALayer(embedding_dim = self.args.pred_len, embedding_seq = self.args.enc_in, d_model = self.args.d_model, seq_len = self.args.seq_len, text_embedding_dim = self.text_embedding_dim, pred_len = self.pred_len, gate_amplitude = getattr(self.args, 'gate_amplitude', 0.8)).to(self.device)
        elif self.args.model == 'PhaseFormer':
            period_len = getattr(self.args, 'period_len', 24)
            latent_dim = getattr(self.args, 'latent_dim', 8)
            self.ca_layer = CALayer(embedding_dim = latent_dim, embedding_seq = period_len, d_model = self.args.d_model, seq_len = self.args.seq_len, text_embedding_dim = self.text_embedding_dim, pred_len = self.pred_len, gate_amplitude = getattr(self.args, 'gate_amplitude', 0.8)).to(self.device)
        elif self.args.model == 'FiLM':
            self.ca_layer = CALayer(embedding_dim = self.args.enc_in, embedding_seq = self.args.seq_len, d_model = self.args.d_model, seq_len = self.args.seq_len, text_embedding_dim = self.text_embedding_dim, pred_len = self.pred_len, gate_amplitude = getattr(self.args, 'gate_amplitude', 0.8)).to(self.device)
        elif self.args.model == 'Informer':
            self.ca_layer = CALayer(embedding_dim = self.args.d_model, embedding_seq = 13, d_model = self.args.d_model, seq_len = self.args.seq_len, text_embedding_dim = self.text_embedding_dim, pred_len = self.pred_len, gate_amplitude = getattr(self.args, 'gate_amplitude', 0.8)).to(self.device)
        elif self.args.model in ['FEDformer','Autoformer','Informer','Transformer']:
            self.ca_layer = CALayer(embedding_dim = self.args.d_model, embedding_seq = self.args.seq_len, d_model = self.args.d_model, seq_len = self.args.seq_len, text_embedding_dim = self.text_embedding_dim, pred_len = self.pred_len, gate_amplitude = getattr(self.args, 'gate_amplitude', 0.8)).to(self.device)
        elif self.args.model == 'TimeXer':
            # get_encoder_embedding() -> (B, patch_num+1, d_model), patch_num = seq_len // patch_len
            timexer_embedding_seq = self.args.seq_len // getattr(self.args, 'patch_len', 4) + 1
            self.ca_layer = CALayer(embedding_dim = self.args.d_model, embedding_seq = timexer_embedding_seq, d_model = self.args.d_model, seq_len = self.args.seq_len, text_embedding_dim = self.text_embedding_dim, pred_len = self.pred_len, gate_amplitude = getattr(self.args, 'gate_amplitude', 0.8)).to(self.device)
        elif self.args.model == 'TimeMixer':
            # get_encoder_embedding() -> (B, seq_len, d_model)
            self.ca_layer = CALayer(embedding_dim = self.args.d_model, embedding_seq = self.args.seq_len, d_model = self.args.d_model, seq_len = self.args.seq_len, text_embedding_dim = self.text_embedding_dim, pred_len = self.pred_len, gate_amplitude = getattr(self.args, 'gate_amplitude', 0.8)).to(self.device)\


        self.language_to_time_series_projection = nn.Sequential(
            nn.Linear(self.d_llm, 12),
            nn.ReLU()
        ).cuda()

        if configs.llm_model == 'Doc2Vec':
            print('Cannot using Doc2Vec')
            print("Training Doc2Vec model")
            raise Exception('Doc2Vec model is not supported')
        else:
            if configs.llm_model == 'LLAMA2':
                self.llama_config = LlamaConfig.from_pretrained('huggyllama/llama-7b')
                self.llama_config.num_hidden_layers = configs.llm_layers
                self.llama_config.output_attentions = True
                self.llama_config.output_hidden_states = True
                try:
                    self.llm_model = LlamaModel.from_pretrained(
                        'huggyllama/llama-7b',
                        trust_remote_code=True,
                        local_files_only=True,
                        config=self.llama_config,
                        # load_in_4bit=True
                    )
                # except EnvironmentError:  # downloads model from HF is not already done
                except:  # downloads model from HF is not already done
                    print("Local model files not found. Attempting to download...")
                    self.llm_model = LlamaModel.from_pretrained(
                        'huggyllama/llama-7b',
                        trust_remote_code=True,
                        local_files_only=False,
                        config=self.llama_config,
                        # load_in_4bit=True
                    )
                try:
                    self.tokenizer = LlamaTokenizer.from_pretrained(
                        'huggyllama/llama-7b',
                        trust_remote_code=True,
                        local_files_only=True
                    )
                # except EnvironmentError:  # downloads the tokenizer from HF if not already done
                except:  # downloads model from HF is not already done
                    print("Local tokenizer files not found. Atempting to download them..")
                    self.tokenizer = LlamaTokenizer.from_pretrained(
                        'huggyllama/llama-7b',
                        trust_remote_code=True,
                        local_files_only=False
                    )
            elif configs.llm_model == 'LLAMA3':
                # Automatically load the configuration, model, and tokenizer for LLaMA-3-8B
                llama3_path = "meta-llama/Meta-Llama-3-8B-Instruct"
                cache_path = "./"

                # Load the configuration with custom adjustments
                self.config =  LlamaConfig.from_pretrained(llama3_path,token=self.hug_token,cache_dir=cache_path)

                self.config.num_hidden_layers = configs.llm_layers
                self.config.output_attentions = True
                self.config.output_hidden_states = True

                self.llm_model  = LlamaModel.from_pretrained(
                    llama3_path,
                    config=self.config,
                    token=self.hug_token,cache_dir=cache_path
                )
                self.tokenizer = AutoTokenizer.from_pretrained(llama3_path,use_auth_token=self.hug_token,cache_dir=cache_path)
            elif configs.llm_model == 'GPT2':
                self.gpt2_config = GPT2Config.from_pretrained('openai-community/gpt2')

                self.gpt2_config.num_hidden_layers = configs.llm_layers
                self.gpt2_config.output_attentions = True
                self.gpt2_config.output_hidden_states = True
                try:
                    self.llm_model = GPT2Model.from_pretrained(
                        'openai-community/gpt2',
                        trust_remote_code=True,
                        local_files_only=True,
                        config=self.gpt2_config,
                    )
                except:  # downloads model from HF is not already done
                    print("Local model files not found. Attempting to download...")
                    self.llm_model = GPT2Model.from_pretrained(
                        'openai-community/gpt2',
                        trust_remote_code=True,
                        local_files_only=False,
                        config=self.gpt2_config,
                    )

                try:
                    self.tokenizer = GPT2Tokenizer.from_pretrained(
                        'openai-community/gpt2',
                        trust_remote_code=True,
                        local_files_only=True
                    )
                except:  # downloads the tokenizer from HF if not already done
                    print("Local tokenizer files not found. Atempting to download them..")
                    self.tokenizer = GPT2Tokenizer.from_pretrained(
                        'openai-community/gpt2',
                        trust_remote_code=True,
                        local_files_only=False
                    )
            elif configs.llm_model == 'GPT2M':
                self.gpt2_config = GPT2Config.from_pretrained('openai-community/gpt2-medium')

                self.gpt2_config.num_hidden_layers = configs.llm_layers
                self.gpt2_config.output_attentions = True
                self.gpt2_config.output_hidden_states = True
                try:
                    self.llm_model = GPT2Model.from_pretrained(
                        'openai-community/gpt2-medium',
                        trust_remote_code=True,
                        local_files_only=True,
                        config=self.gpt2_config,
                    )
                except EnvironmentError:  # downloads model from HF is not already done
                    print("Local model files not found. Attempting to download...")
                    self.llm_model = GPT2Model.from_pretrained(
                        'openai-community/gpt2-medium',
                        trust_remote_code=True,
                        local_files_only=False,
                        config=self.gpt2_config,
                    )
                try:
                    self.tokenizer = GPT2Tokenizer.from_pretrained(
                        'openai-community/gpt2-medium',
                        trust_remote_code=True,
                        local_files_only=True
                    )
                except EnvironmentError:  # downloads the tokenizer from HF if not already done
                    print("Local tokenizer files not found. Atempting to download them..")
                    self.tokenizer = GPT2Tokenizer.from_pretrained(
                        'openai-community/gpt2-medium',
                        trust_remote_code=True,
                        local_files_only=False
                    )
            elif configs.llm_model == 'GPT2L':
                self.gpt2_config = GPT2Config.from_pretrained('openai-community/gpt2-large')

                self.gpt2_config.num_hidden_layers = configs.llm_layers
                self.gpt2_config.output_attentions = True
                self.gpt2_config.output_hidden_states = True
                try:
                    self.llm_model = GPT2Model.from_pretrained(
                        'openai-community/gpt2-large',
                        trust_remote_code=True,
                        local_files_only=True,
                        config=self.gpt2_config,
                    )
                except EnvironmentError:  # downloads model from HF is not already done
                    print("Local model files not found. Attempting to download...")
                    self.llm_model = GPT2Model.from_pretrained(
                        'openai-community/gpt2-large',
                        trust_remote_code=True,
                        local_files_only=False,
                        config=self.gpt2_config,
                    )
                try:
                    self.tokenizer = GPT2Tokenizer.from_pretrained(
                        'openai-community/gpt2-large',
                        trust_remote_code=True,
                        local_files_only=True
                    )
                except EnvironmentError:  # downloads the tokenizer from HF if not already done
                    print("Local tokenizer files not found. Atempting to download them..")
                    self.tokenizer = GPT2Tokenizer.from_pretrained(
                        'openai-community/gpt2-large',
                        trust_remote_code=True,
                        local_files_only=False
                    )
            elif configs.llm_model == 'GPT2XL':
                self.gpt2_config = GPT2Config.from_pretrained('openai-community/gpt2-xl')

                self.gpt2_config.num_hidden_layers = configs.llm_layers
                self.gpt2_config.output_attentions = True
                self.gpt2_config.output_hidden_states = True
                try:
                    self.llm_model = GPT2Model.from_pretrained(
                        'openai-community/gpt2-xl',
                        trust_remote_code=True,
                        local_files_only=True,
                        config=self.gpt2_config,
                    )
                except EnvironmentError:  # downloads model from HF is not already done
                    print("Local model files not found. Attempting to download...")
                    self.llm_model = GPT2Model.from_pretrained(
                        'openai-community/gpt2-xl',
                        trust_remote_code=True,
                        local_files_only=False,
                        config=self.gpt2_config,
                    )

                try:
                    self.tokenizer = GPT2Tokenizer.from_pretrained(
                        'openai-community/gpt2-xl',
                        trust_remote_code=True,
                        local_files_only=True
                    )
                except EnvironmentError:  # downloads the tokenizer from HF if not already done
                    print("Local tokenizer files not found. Atempting to download them..")
                    self.tokenizer = GPT2Tokenizer.from_pretrained(
                        'openai-community/gpt2-xl',
                        trust_remote_code=True,
                        local_files_only=False
                    )
            elif configs.llm_model == 'BERT':
                self.bert_config = BertConfig.from_pretrained('google-bert/bert-base-uncased')

                self.bert_config.num_hidden_layers = configs.llm_layers
                self.bert_config.output_attentions = True
                self.bert_config.output_hidden_states = True
                try:
                    self.llm_model = BertModel.from_pretrained(
                        'google-bert/bert-base-uncased',
                        trust_remote_code=True,
                        local_files_only=True,
                        config=self.bert_config,
                    )
                # except EnvironmentError:  # downloads model from HF is not already done
                except:  # downloads model from HF is not already done
                    print("Local model files not found. Attempting to download...")
                    self.llm_model = BertModel.from_pretrained(
                        'google-bert/bert-base-uncased',
                        trust_remote_code=True,
                        local_files_only=False,
                        config=self.bert_config,
                    )

                try:
                    self.tokenizer = BertTokenizer.from_pretrained(
                        'google-bert/bert-base-uncased',
                        trust_remote_code=True,
                        local_files_only=True
                    )
                # except EnvironmentError:  # downloads the tokenizer from HF if not already done
                except:  # downloads model from HF is not already done
                    print("Local tokenizer files not found. Atempting to download them..")
                    self.tokenizer = BertTokenizer.from_pretrained(
                        'google-bert/bert-base-uncased',
                        trust_remote_code=True,
                        local_files_only=False
                    )

            else:
                raise Exception('LLM model is not defined')

            if self.tokenizer.eos_token:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                pad_token = '[PAD]'
                self.tokenizer.add_special_tokens({'pad_token': pad_token})
                self.tokenizer.pad_token = pad_token

            for param in self.llm_model.parameters():
                param.requires_grad = False
            self.llm_model=self.llm_model.to(self.device)
        if args.init_method == 'uniform':
            self.weight1 = nn.Embedding(1, self.args.pred_len)
            self.weight2 = nn.Embedding(1, self.args.pred_len)
            nn.init.uniform_(self.weight1.weight)
            nn.init.uniform_(self.weight2.weight)
            self.weight1.weight.requires_grad = True
            self.weight2.weight.requires_grad = True
        elif args.init_method == 'normal':
            self.weight1 = nn.Embedding(1, self.args.pred_len)
            self.weight2 = nn.Embedding(1, self.args.pred_len)
            nn.init.normal_(self.weight1.weight)
            nn.init.normal_(self.weight2.weight)
            self.weight1.weight.requires_grad = True
            self.weight2.weight.requires_grad = True
        else:
            raise ValueError('Unsupported initialization method')

        self.mlp=self.mlp.to(self.device)
        self.learning_rate2=1e-2
        self.learning_rate3=1e-4

        # Learnable log-uncertainty for MI and NCE (Kendall et al. 2018)
        # loss = exp(-2σ)*L + σ  →  auto-balances scale across datasets
        # self.log_sigma_mi  = nn.Parameter(torch.zeros(1, device=self.device))
        # self.log_sigma_nce = nn.Parameter(torch.zeros(1, device=self.device))

    def _info_nce_loss(self, z_ts, z_txt, tau=None):
        if tau is None:
            tau = self.nce_tau
        z_ts = F.normalize(z_ts, dim=-1)
        z_txt = F.normalize(z_txt, dim=-1)

        logits = torch.matmul(z_ts, z_txt.t()) / tau  # (B, B)
        labels = torch.arange(logits.size(0), device=logits.device)

        loss_i2t = F.cross_entropy(logits, labels)
        loss_t2i = F.cross_entropy(logits.t(), labels)
        return 0.5 * (loss_i2t + loss_t2i)

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
            # self.mlp = nn.DataParallel(model, device_ids=self.args.device_ids)
            # self.ca_layer = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag, self.llm_model, self.tokenizer)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim
    def _select_optimizer_mlp(self):
        model_optim = optim.Adam(self.mlp.parameters(), lr=self.args.learning_rate2)
        return model_optim
    def _select_optimizer_ca(self):
        model_optim = optim.Adam([
            {"params": self.ca_layer.parameters(), "lr": 1e-4}
            # {"params": [self.log_sigma_mi, self.log_sigma_nce], "lr": 1e-3},
        ], lr=self.learning_rate3)
        return model_optim
    def _select_optimizer_weight(self):
        model_optim = optim.Adam([{'params': self.weight1.parameters()},
                              {'params': self.weight2.parameters()}], lr=self.args.learning_rate_weight)
        return model_optim
    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion
    def _count_unique_trainable_params(self, optimizers):
        total = 0
        seen = set()

        for optimizer in optimizers:
            for group in optimizer.param_groups:
                for p in group["params"]:
                    if p.requires_grad and id(p) not in seen:
                        seen.add(id(p))
                        total += p.numel()
        return total
    def _reset_peak_memory(self):
        if torch.cuda.is_available():
            if isinstance(self.device, torch.device):
                device_idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
            else:
                device_idx = torch.cuda.current_device()
            torch.cuda.reset_peak_memory_stats(device_idx)
            torch.cuda.empty_cache()
    def _get_peak_memory_mb(self):
        if torch.cuda.is_available():
            if isinstance(self.device, torch.device):
                device_idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
            else:
                device_idx = torch.cuda.current_device()
            return torch.cuda.max_memory_allocated(device_idx) / (1024 ** 2)
        return 0.0

    def _maybe_corrupt_text(self, index, data_provider, corrupt_mode="none", corrupt_frac=0.3, corrupt_noise_std=1.0):
        text_embedding = data_provider.get_text_embeddings(index)
        preds_text_embedding = data_provider.get_preds_text_embeddings(index)
        bsz = text_embedding.shape[0]
        is_corrupted = np.zeros(bsz, dtype=bool)

        if corrupt_mode != "none" and corrupt_frac > 0 and bsz > 1:
            n_corrupt = min(bsz, max(1, int(round(bsz * corrupt_frac))))
            corrupt_idx = np.random.choice(bsz, size=n_corrupt, replace=False)
            is_corrupted[corrupt_idx] = True

            text_embedding = text_embedding.clone()
            preds_text_embedding = preds_text_embedding.clone()

            if corrupt_mode == "shuffle":
                perm = np.random.permutation(bsz)
                text_embedding[corrupt_idx] = text_embedding[perm[corrupt_idx]]
                preds_text_embedding[corrupt_idx] = preds_text_embedding[perm[corrupt_idx]]
            elif corrupt_mode == "noise":
                noise1 = torch.randn_like(text_embedding[corrupt_idx]) * corrupt_noise_std
                noise2 = torch.randn_like(preds_text_embedding[corrupt_idx]) * corrupt_noise_std
                text_embedding[corrupt_idx] = text_embedding[corrupt_idx] + noise1
                preds_text_embedding[corrupt_idx] = preds_text_embedding[corrupt_idx] + noise2

        return text_embedding, preds_text_embedding, is_corrupted

    def run_one_batch(self, batch, data_provider, text_embedding=None, preds_text_embedding=None, prior_y=None, training=False, test=False, return_align_feats=False):
        batch_x, batch_y, batch_x_mark, batch_y_mark, index = batch
        batch_x = batch_x.float().to(self.device)
        batch_y = batch_y.float().to(self.device)
        batch_x_mark = batch_x_mark.float().to(self.device)
        batch_y_mark = batch_y_mark.float().to(self.device)

        if prior_y is None:
            prior_y = torch.from_numpy(data_provider.get_prior_y(index)).float().to(self.device)

        if text_embedding is None:
            text_embedding = data_provider.get_text_embeddings(index)
            preds_text_embedding = data_provider.get_preds_text_embeddings(index)

        prompt_emb = self.mlp(text_embedding)
        preds_prompt_emb = self.mlp(preds_text_embedding)

        # Decoder input
        dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :])
        dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).to(self.device)

        # batch_x is [bsz, seq_len, num_vars], prompt_emb is [bsz, seq_len, text_embedding_dim]. concatenate them in the last dimension
        # batch_x = torch.cat([batch_x, prompt_emb], dim=-1).detach()
        batch_x = batch_x.detach()

        # dec_inp is [bsz, label_len + pred_len, num_vars], where only label_len is the true data, the rest is 0
        # text_dec_inp = torch.zeros((self.args.batch_size, self.args.pred_len, self.text_embedding_dim)).to(self.device)
        # text_dec_inp = torch.cat([prompt_emb[:, :self.args.label_len, :], text_dec_inp], dim=1).float().to(self.device)
        # dec_inp = torch.cat([dec_inp, text_dec_inp], dim=-1).detach()
        dec_inp = dec_inp.detach()

        if self.args.use_amp:
            with torch.cuda.amp.autocast():
                outputs = self.model.module(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                if isinstance(outputs, tuple): outputs = outputs[0]
        else:
            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
            if isinstance(outputs, tuple): outputs = outputs[0]


        # if self.prior_weight > 0:
        #     outputs = (1 - self.prior_weight) * outputs + self.prior_weight * prior_y
        f_dim = -1 if self.args.features == 'MS' else 0
        outputs = outputs[:, -self.args.pred_len:, f_dim:]
        outputs = outputs[:, :, 0].unsqueeze(-1)  # (B, T, 1)
        output_ts = outputs  # fallback / safety net: TS model's own output

        m = self.model.module if hasattr(self.model, 'module') else self.model
        raw_enc = m.get_encoder_embedding()  # (B, enc_in, d_model)

        # --- CA ---
        L_TF = L_TP = MI_loss_f = MI_loss_p = MI_cross = outputs.new_tensor(0.0)
        attn_maps = None
        fus_pred = None
        fus_enc = None

        if self.prompt_weight > 0:
            fus_pred, fus_enc, L_TF, L_TP, MI_loss_f, MI_loss_p, MI_cross, attn_maps = \
                self.ca_layer(prompt_emb, preds_prompt_emb, raw_enc)

        fusion_mode = getattr(self.args, "fusion_mode", "add_pred")

        if self.prompt_weight > 0:
            if fusion_mode == "add_pred":
                outputs = output_ts + fus_pred

            elif fusion_mode in ("decoder_only", "decoder_add"):
                if not hasattr(m, "decode_from_enc_out"):
                    raise RuntimeError(
                        f"fusion_mode='{fusion_mode}' but model '{self.args.model}' does not "
                        f"implement decode_from_enc_out(enc_out, x_enc, ...)."
                    )

                if fus_enc.shape[1] != raw_enc.shape[1]:
                    fus_enc_for_dec = F.adaptive_avg_pool1d(
                        fus_enc.transpose(1, 2), output_size=raw_enc.shape[1]
                    ).transpose(1, 2)
                else:
                    fus_enc_for_dec = fus_enc

                model_name = str(getattr(self.args, "model", "")).lower()
                if model_name in ("fedformer", "autoformer", "informer", "transformer"):
                    pred_from_fus = m.decode_from_enc_out(fus_enc_for_dec, batch_x, batch_x_mark, batch_y_mark)
                else:
                    pred_from_fus = m.decode_from_enc_out(fus_enc_for_dec, batch_x)

                pred_from_fus = pred_from_fus[:, -self.args.pred_len:, f_dim:]
                pred_from_fus = pred_from_fus[:, :, 0].unsqueeze(-1)

                if fusion_mode == "decoder_only":
                    outputs = pred_from_fus
                else:  # decoder_add
                    outputs = output_ts + pred_from_fus

            else:

                outputs = output_ts + fus_pred
        else:
            outputs = output_ts

        cka_stats = None
        if isinstance(attn_maps, dict) and ("z_f" in attn_maps) and ("z_p" in attn_maps):
            zf = attn_maps["z_f"]
            zp = attn_maps["z_p"]
            cka_zf_zp = linear_cka(zf, zp)
            cka_mu_f_mu_p = linear_cka(attn_maps["mu_f"], attn_maps["mu_p"])
            cka_stats = {
                "cka_zf_zp": float(cka_zf_zp.detach().cpu().item()),
                "cka_mu_f_mu_p": float(cka_mu_f_mu_p.detach().cpu().item()),
                "MI_f": float(MI_loss_f.detach().cpu().item()) if torch.is_tensor(MI_loss_f) else float(MI_loss_f),
                "MI_p": float(MI_loss_p.detach().cpu().item()) if torch.is_tensor(MI_loss_p) else float(MI_loss_p),
                "MI_cross": float(MI_cross.detach().cpu().item()) if torch.is_tensor(MI_cross) else float(MI_cross),
            }

        if self.prior_weight > 0:
            outputs = (1 - self.prior_weight) * outputs + self.prior_weight * prior_y

        true = batch_y[:, -self.args.pred_len:, f_dim:]

        z_ts = z_txt = None
        if return_align_feats:
            z_txt = prompt_emb.mean(dim=1)  # (B, d)
            #enc_proj = self.ca_layer.coattn.k_proj(encoder_emb)  # (B, L_ts, d)
            proc_enc = self.ca_layer.pre_emb(raw_enc)          # (B, seq_len, d_model)
            enc_proj = self.ca_layer.coattn.k_proj(proc_enc)   # (B, seq_len, text_dim)
            z_ts = enc_proj.mean(dim=1)  # (B, d)

        if test==True:
            true = true.detach()
            outputs= outputs.detach()
            if data_provider.scale and self.args.inverse:
                outputs = data_provider.inverse_transform(outputs.squeeze(0)).reshape(outputs.shape)
                true = data_provider.inverse_transform(true.squeeze(0)).reshape(true.shape)

        if return_align_feats:
            return outputs, true, L_TF, L_TP, MI_loss_f, MI_cross, MI_loss_p, z_ts, z_txt, attn_maps, cka_stats

        return outputs, true, L_TF, L_TP, MI_loss_f, MI_loss_p


    def _save_heatmap(self, mat, path, title=""):
        # mat: 2D numpy array
        os.makedirs(os.path.dirname(path), exist_ok=True)
        plt.figure()
        plt.imshow(mat, aspect='auto', origin='lower')  # y=queries(rows), x=keys(cols)
        plt.colorbar()
        if title:
            plt.title(title)
        plt.tight_layout()
        plt.savefig(path)
        plt.close()

    def _dump_attn_and_cos(self, setting, epoch, tag="mid"):
        vali_data, probe_batch = self._probe_data

        if probe_batch is None:
            print(f"[ATTN] skip dump at epoch {epoch} ({tag}) - probe_batch is None")
            return

        was_train_model = self.model.training
        was_train_mlp = self.mlp.training
        was_train_ca = self.ca_layer.training
        self.model.eval(); self.mlp.eval(); self.ca_layer.eval()
        try:
            with torch.no_grad():
                ret = self.run_one_batch(probe_batch, vali_data, return_align_feats=True)
                outputs, true, _, _, _, _, _, z_ts, z_txt, attn_maps, cka_stats = ret

                z_ts_n = F.normalize(z_ts, dim=-1)
                z_txt_n = F.normalize(z_txt, dim=-1)
                cos_diag = F.cosine_similarity(z_ts_n, z_txt_n, dim=-1)  # (B,)
                cos_diag_mean = cos_diag.mean().item()

                cos_mat = torch.matmul(z_ts_n, z_txt_n.t()).detach().cpu().numpy()  # (B,B)

                out_dir = os.path.join("./test_results", setting, "attn", f"epoch_{epoch:03d}_{tag}")
                out_dir_cka = os.path.join("./CKA_json")
                os.makedirs(out_dir, exist_ok=True)
                os.makedirs(out_dir_cka, exist_ok=True)
                if cka_stats is not None:
                    with open(os.path.join(out_dir_cka, "cka_stats.json"), "w") as f:
                        json.dump(cka_stats, f, indent=2)
                    print(f"[CKA] epoch {epoch} ({tag}) | zf_zp={cka_stats['cka_zf_zp']:.4f}")

                for name in ["ca1", "ca2"]:
                    if not isinstance(attn_maps, dict) or (name not in attn_maps) or (attn_maps[name] is None):
                        continue
                    attn = attn_maps[name]  # (B,H,L_q,L_kv)
                    attn0 = attn[0].mean(0).detach().cpu().numpy()  # (L_q,L_kv)
                    np.save(os.path.join(out_dir, f"{name}_attn.npy"), attn0)
                    self._save_heatmap(attn0, os.path.join(out_dir, f"{name}_attn.png"),
                                    title=f"{name} mean-head (epoch {epoch})")

                np.save(os.path.join(out_dir, "cos_BxB.npy"), cos_mat)
                self._save_heatmap(cos_mat, os.path.join(out_dir, "cos_BxB.png"),
                                title=f"cos(z_ts,z_txt) (epoch {epoch})")

                print(f"[ATTN] epoch {epoch} ({tag}) | cos_diag_mean={cos_diag_mean:.4f} | saved to {out_dir}")

        finally:

            if was_train_model: self.model.train()
            if was_train_mlp: self.mlp.train()
            if was_train_ca: self.ca_layer.train()

    def vali(self, vali_data, vali_loader, criterion, all_metric=False):
        total_loss = []
        if all_metric:
            total_mae = []
            total_mse = []
            total_rmse = []
            total_mape = []
            total_mspe = []
        self.model.eval()
        self.mlp.eval()
        self.ca_layer.eval()
        with torch.no_grad():
            for i, batch in enumerate(vali_loader):
                pred, true, *_ = self.run_one_batch(batch, vali_data)

                pred = pred.detach().cpu()
                true = true.detach().cpu()

                loss = criterion(pred, true)
                if all_metric:
                    mae, mse, rmse, mape, mspe = metric(np.array(pred), np.array(true))
                    total_mae.append(mae)
                    total_mse.append(mse)
                    total_rmse.append(rmse)
                    total_mape.append(mape)
                    total_mspe.append(mspe)

                total_loss.append(loss)
        total_loss = np.average(total_loss)
        self.model.train()
        self.mlp.train()
        self.ca_layer.train()
        if all_metric:
            total_mae = np.average(total_mae)
            total_mse = np.average(total_mse)
            total_rmse = np.average(total_rmse)
            total_mape = np.average(total_mape)
            total_mspe = np.average(total_mspe)
            return total_loss, total_mae, total_mse, total_rmse, total_mape, total_mspe
        return total_loss

    def _attn_entropy(self, attn):
        """attn: (B, H, Lq, Lk) -> entropy per sample (B,). Shares logic with attn_entropy() in CALayer."""
        return attn_entropy(attn)

    def dump_text_usefulness_csv(self, data_obj, data_loader, setting, split="val", epoch=None, max_batches=None,
                                  corrupt_mode="none", corrupt_frac=0.3, corrupt_noise_std=1.0):
        self.model.eval()
        self.mlp.eval()
        self.ca_layer.eval()

        rows = []
        batch_rows = []

        out_dir = os.path.join("./analysis", setting, "text_usefulness")
        os.makedirs(out_dir, exist_ok=True)

        with torch.no_grad():
            for bi, batch in enumerate(data_loader):
                if (max_batches is not None) and (bi >= max_batches):
                    break


                index = batch[-1]
                if torch.is_tensor(index):
                    index_list = index.detach().cpu().numpy().tolist()
                else:
                    index_list = np.array(index).tolist()

                text_embedding, preds_text_embedding, is_corrupted = self._maybe_corrupt_text(
                    index, data_obj, corrupt_mode=corrupt_mode, corrupt_frac=corrupt_frac,
                    corrupt_noise_std=corrupt_noise_std
                )

                raw_preds_std = preds_text_embedding.std(dim=0).mean().item()
                with torch.no_grad():
                    preds_prompt_emb_dbg = self.mlp(preds_text_embedding)
                mlp_out_std = preds_prompt_emb_dbg.std(dim=0).mean().item()
                h_p_dbg = preds_prompt_emb_dbg.mean(dim=1)  # (B, text_dim), pre-normalize
                h_p_dbg_norm = F.normalize(h_p_dbg, p=2, dim=-1)
                cos_pairwise = (h_p_dbg_norm @ h_p_dbg_norm.t())
                offdiag_mask = ~torch.eye(cos_pairwise.shape[0], dtype=torch.bool, device=cos_pairwise.device)
                mean_pairwise_cos = cos_pairwise[offdiag_mask].mean().item()
                h_p_mean_norm = h_p_dbg.mean(dim=0).norm().item()
                h_p_residual_norm = (h_p_dbg - h_p_dbg.mean(dim=0, keepdim=True)).norm(dim=-1).mean().item()

                ret = self.run_one_batch(batch, data_obj, text_embedding=text_embedding,
                                          preds_text_embedding=preds_text_embedding, return_align_feats=True)

                outputs, true, L_TF, L_TP, MI_f, MI_cross, MI_p, z_ts, z_txt, attn_maps, cka_stats = ret

                sample_mse = ((outputs - true) ** 2).mean(dim=(1, 2)).detach().cpu().numpy()  # (B,)

                z_ts_n = F.normalize(z_ts, dim=-1)
                z_txt_n = F.normalize(z_txt, dim=-1)

                cos_diag = F.cosine_similarity(z_ts_n, z_txt_n, dim=-1)  # (B,)
                cos_diag_np = cos_diag.detach().cpu().numpy()

                # gate
                if isinstance(attn_maps, dict) and ("gate" in attn_maps) and (attn_maps["gate"] is not None):
                    gate_np = attn_maps["gate"].squeeze(-1).detach().cpu().numpy()  # (B,)
                else:
                    gate_np = np.full_like(cos_diag_np, fill_value=np.nan, dtype=np.float32)

                if isinstance(attn_maps, dict) and ("multiplier" in attn_maps) and (attn_maps["multiplier"] is not None):
                    multiplier_np = attn_maps["multiplier"].squeeze(-1).detach().cpu().numpy()  # (B,)
                else:
                    multiplier_np = np.full_like(cos_diag_np, fill_value=np.nan, dtype=np.float32)


                if isinstance(attn_maps, dict) and ("mu_p" in attn_maps) and (attn_maps["mu_p"] is not None):
                    mu_p_std_across_batch = attn_maps["mu_p"].std(dim=0).mean().item()
                else:
                    mu_p_std_across_batch = float("nan")

                # attention entropy
                if isinstance(attn_maps, dict) and ("ca1" in attn_maps) and (attn_maps["ca1"] is not None):
                    ent_ca1 = self._attn_entropy(attn_maps["ca1"]).detach().cpu().numpy()
                else:
                    ent_ca1 = np.full_like(cos_diag_np, np.nan, dtype=np.float32)

                if isinstance(attn_maps, dict) and ("ca2" in attn_maps) and (attn_maps["ca2"] is not None):
                    ent_ca2 = self._attn_entropy(attn_maps["ca2"]).detach().cpu().numpy()
                else:
                    ent_ca2 = np.full_like(cos_diag_np, np.nan, dtype=np.float32)

                batch_rows.append({
                    "split": split,
                    "epoch": -1 if epoch is None else int(epoch),
                    "batch_idx": bi,
                    "corrupt_mode": corrupt_mode,
                    "corrupt_frac_actual": float(is_corrupted.mean()),
                    "cos_diag_mean": float(np.mean(cos_diag_np)),
                    "gate_mean": float(np.nanmean(gate_np)),
                    "gate_std_in_batch": float(np.nanstd(gate_np)),
                    "mu_p_std_across_batch": mu_p_std_across_batch,
                    "raw_preds_text_emb_std": raw_preds_std,
                    "mlp_out_std": mlp_out_std,
                    "mean_pairwise_cos_h_p": mean_pairwise_cos,
                    "h_p_dc_norm": h_p_mean_norm,
                    "h_p_residual_norm": h_p_residual_norm,
                    "mse_mean": float(np.mean(sample_mse)),
                    "ent_ca1_mean": float(np.nanmean(ent_ca1)),
                    "ent_ca2_mean": float(np.nanmean(ent_ca2)),
                    "L_TF": float(L_TF.item()) if torch.is_tensor(L_TF) else float(L_TF),
                    "L_TP": float(L_TP.item()) if torch.is_tensor(L_TP) else float(L_TP),
                    "MI_f": float(MI_f.item()) if torch.is_tensor(MI_f) else float(MI_f),
                    "MI_p": float(MI_p.item()) if torch.is_tensor(MI_p) else float(MI_p),
                    "MI_cross": float(MI_cross.item()) if torch.is_tensor(MI_cross) else float(MI_cross),
                })

                # sample-level rows
                for j, sid in enumerate(index_list):
                    rows.append({
                        "split": split,
                        "epoch": -1 if epoch is None else int(epoch),
                        "sample_id": sid,
                        "cos_ts_txt": float(cos_diag_np[j]),
                        "gate": float(gate_np[j]),
                        "multiplier": float(multiplier_np[j]),
                        "mse": float(sample_mse[j]),
                        "is_corrupted": bool(is_corrupted[j]),
                        "attn_ent_ca1": float(ent_ca1[j]),
                        "attn_ent_ca2": float(ent_ca2[j]),
                    })

        tag = "final" if epoch is None else f"epoch_{int(epoch):03d}"

        df_sample = pd.DataFrame(rows)
        sample_path = os.path.join(out_dir, f"{split}_text_usefulness_{tag}_sample.csv")
        df_sample.to_csv(sample_path, index=False)

        df_batch = pd.DataFrame(batch_rows)
        batch_path = os.path.join(out_dir, f"{split}_text_usefulness_{tag}_batch.csv")
        df_batch.to_csv(batch_path, index=False)

        # summary (dataset-level)
        summary = {
            "split": split,
            "epoch": -1 if epoch is None else int(epoch),
            "corrupt_mode": corrupt_mode,
            "num_samples": int(len(df_sample)),
            "cos_ts_txt_mean": float(df_sample["cos_ts_txt"].mean()) if len(df_sample) else np.nan,
            "gate_mean": float(df_sample["gate"].mean()) if len(df_sample) else np.nan,
            "gate_std": float(df_sample["gate"].std()) if len(df_sample) else np.nan,
            "gate_min": float(df_sample["gate"].min()) if len(df_sample) else np.nan,
            "gate_p10": float(df_sample["gate"].quantile(0.10)) if len(df_sample) else np.nan,
            "gate_p25": float(df_sample["gate"].quantile(0.25)) if len(df_sample) else np.nan,
            "gate_p50": float(df_sample["gate"].quantile(0.50)) if len(df_sample) else np.nan,
            "gate_p75": float(df_sample["gate"].quantile(0.75)) if len(df_sample) else np.nan,
            "gate_p90": float(df_sample["gate"].quantile(0.90)) if len(df_sample) else np.nan,
            "gate_max": float(df_sample["gate"].max()) if len(df_sample) else np.nan,
            "multiplier_mean": float(df_sample["multiplier"].mean()) if len(df_sample) and "multiplier" in df_sample else np.nan,
            "multiplier_min": float(df_sample["multiplier"].min()) if len(df_sample) and "multiplier" in df_sample else np.nan,
            "multiplier_max": float(df_sample["multiplier"].max()) if len(df_sample) and "multiplier" in df_sample else np.nan,
            "mse_mean": float(df_sample["mse"].mean()) if len(df_sample) else np.nan,
            "attn_ent_ca1_mean": float(df_sample["attn_ent_ca1"].mean()) if len(df_sample) else np.nan,
            "attn_ent_ca2_mean": float(df_sample["attn_ent_ca2"].mean()) if len(df_sample) else np.nan,
        }

        if len(df_sample) and df_sample["is_corrupted"].any():
            corrupted = df_sample[df_sample["is_corrupted"]]
            clean = df_sample[~df_sample["is_corrupted"]]
            summary.update({
                "gate_mean_corrupted": float(corrupted["gate"].mean()),
                "gate_mean_clean": float(clean["gate"].mean()) if len(clean) else np.nan,
                "gate_gap_clean_minus_corrupted": (
                    float(clean["gate"].mean() - corrupted["gate"].mean()) if len(clean) else np.nan
                ),
                "mse_mean_corrupted": float(corrupted["mse"].mean()),
                "mse_mean_clean": float(clean["mse"].mean()) if len(clean) else np.nan,
            })

        if len(df_sample) > 1:
            summary["corr_gate_mse"] = float(df_sample["gate"].corr(df_sample["mse"]))
            summary["corr_gate_cos_ts_txt"] = float(df_sample["gate"].corr(df_sample["cos_ts_txt"]))

        df_sum = pd.DataFrame([summary])
        sum_path = os.path.join(out_dir, f"{split}_text_usefulness_{tag}_summary.csv")
        df_sum.to_csv(sum_path, index=False)

        print(f"[TextUsefulness] saved:\n- {sample_path}\n- {batch_path}\n- {sum_path}")

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        probe_batch = None
        for b in vali_loader:
            probe_batch = b
            break
        self._probe_data = (vali_data, probe_batch)

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        model_optim_mlp = self._select_optimizer_mlp()
        model_optiom_ca = self._select_optimizer_ca()

        criterion = self._select_criterion()

        trainable_params = self._count_unique_trainable_params(
            [model_optim, model_optim_mlp, model_optiom_ca]
        )
        print(f"[Profile] trainable parameters: {trainable_params:,}")

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        self._reset_peak_memory()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_train_start = time.time()

        for epoch in range(self.args.train_epochs):
            # ---- Disentanglement annealing weights ----
            w_kl = linear_anneal(
                epoch, self.args.train_epochs,
                start=0.1, end=1.0
            )

            w_mi = linear_anneal(
                epoch, self.args.train_epochs,
                start=0.0, end=1.0
            )

            # MI_cross ramps up later
            w_mi_cross = linear_anneal(
                max(epoch - self.args.train_epochs * 0.5, 0),
                self.args.train_epochs * 0.5,
                start=0.0, end=1.0
            )

            iter_count = 0
            train_loss = []
            train_MI_loss =[]

            self.model.train()
            self.mlp.train()
            self.ca_layer.train()
            epoch_time = time.time()

            is_first = (epoch == 0)
            is_last  = (epoch == self.args.train_epochs - 1)
            is_every20 = ((epoch + 1) % 20 == 0)

            if is_first:
                self._dump_attn_and_cos(setting, epoch, tag="start")
            if is_every20:
                self._dump_attn_and_cos(setting, epoch, tag="mid")
            if is_last:
                self._dump_attn_and_cos(setting, epoch, tag="end")

            for i, batch in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                model_optim_mlp.zero_grad()
                model_optiom_ca.zero_grad()

                index = batch[-1]
                text_embedding, preds_text_embedding, is_corrupted = self._maybe_corrupt_text(
                    index, train_data, corrupt_mode=self.train_corrupt_mode,
                    corrupt_frac=self.train_corrupt_frac, corrupt_noise_std=self.train_corrupt_noise_std
                )


                pred, true, L_TF, L_TP, MI_loss_f, MI_cross, MI_loss_p, z_ts, z_txt, attn_maps, cka_stats = \
                    self.run_one_batch(batch, train_data, text_embedding=text_embedding,
                                        preds_text_embedding=preds_text_embedding, training=True,
                                        return_align_feats=True)

                is_corrupted_t = torch.from_numpy(is_corrupted).to(pred.device)
                if self.exclude_corrupted_from_main_loss and is_corrupted_t.any() and (~is_corrupted_t).any():
                    loss = criterion(pred[~is_corrupted_t], true[~is_corrupted_t])
                else:
                    loss = criterion(pred, true)
                # loss = loss + L_TF + L_TP
                MI_loss = MI_loss_f + MI_loss_p
                # loss = loss + (MI_loss + MI_cross)
                loss_nce = self._info_nce_loss(z_ts, z_txt)
                # loss = loss + self.nce_weight * loss_nce

                mi_term = w_mi * MI_loss + w_mi_cross * MI_cross
                loss = (
                    loss
                    + w_kl * (L_TF + L_TP)
                    + self.mi_weight * mi_term
                    + self.nce_weight * loss_nce
                )
                # Security (warmup x)
                # mi_term = MI_loss +  MI_cross
                # loss = (
                #     loss
                #     + (L_TF + L_TP)
                #     + self.mi_weight * mi_term
                #     + self.nce_weight * loss_nce
                # )

                gate_aux_loss = pred.new_tensor(0.0)
                if self.gate_aux_weight > 0 and isinstance(attn_maps, dict) and (attn_maps.get("gate_raw") is not None):
                    if is_corrupted_t.any() and (~is_corrupted_t).any():
                        gate_raw = attn_maps["gate_raw"].squeeze(-1)  # (B,), gradient stays alive
                        gate_clean_mean = gate_raw[~is_corrupted_t].mean()
                        gate_corrupted = gate_raw[is_corrupted_t]
                        gate_aux_loss = F.relu(gate_corrupted - gate_clean_mean + self.gate_aux_margin).mean()
                        loss = loss + self.gate_aux_weight * gate_aux_loss

                train_MI_loss.append(MI_loss.item())
                train_loss.append(loss.item())

                if (i + 1) % 10 == 0:
                    # eff_w_mi  = torch.exp(-2 * self.log_sigma_mi).item()
                    # eff_w_nce = torch.exp(-2 * self.log_sigma_nce).item()
                    print(f"  L_TF:{L_TF.item():.4f} L_TP:{L_TP.item():.4f} | MI:{MI_loss.item():.4f} NCE:{loss_nce.item():.4f} | gate_aux:{gate_aux_loss.item():.4f}")
                    # print(f"  σ_mi={self.log_sigma_mi.item():.3f}(w={eff_w_mi:.3f})  σ_nce={self.log_sigma_nce.item():.3f}(w={eff_w_nce:.3f})")
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    # for name, param in self.ca_layer.named_parameters():
                    #     if param.grad is not None:
                    #         # print(f"{name}: grad norm = {param.grad.norm().item():.6f}")
                    #         continue
                    #     else:
                    #         print(f"{name}: No gradient")
                    model_optim.step()
                    model_optim_mlp.step()
                    model_optiom_ca.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            epoch_time_spent = time.time() - epoch_time
            train_loss = np.average(train_loss)
            train_MI_loss = np.average(train_MI_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss, test_mae, _, _, _, _ = self.vali(test_data, test_loader, criterion, all_metric=True)

            print(
                f"[Epoch {epoch+1:03d}] "
                f"time: {epoch_time_spent:.2f}s | "
                f"train: {train_loss:.6f} | "
                f"mi: {train_MI_loss:.6f} | "
                f"val: {vali_loss:.6f} | "
                f"test_mse: {test_loss:.6f} | "
                f"test_mae: {test_mae:.6f}"
            )

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} MI Loss: {3:.7f} Vali Loss: {4:.7f} Test Loss (MSE): {5:.7f} Test MAE: {6:.7f}".format(
                epoch + 1, train_steps, train_loss, train_MI_loss, vali_loss, test_loss, test_mae))
            early_stopping(vali_loss, self.model, os.path.join(path, "checkpoint_model.pth"))
            early_stopping(vali_loss, self.mlp, os.path.join(path, "checkpoint_mlp.pth"))
            early_stopping(vali_loss, self.ca_layer, os.path.join(path, "checkpoint_ca_layer.pth"))
            if early_stopping.early_stop:
                print("Early stopping")
                break

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_train_time = time.time() - total_train_start
        peak_mem_mb = self._get_peak_memory_mb()

        print(f"[Profile] total training time: {total_train_time:.4f} sec")
        print(f"[Profile] peak GPU memory: {peak_mem_mb:.2f} MB")

        self.model.load_state_dict(torch.load(os.path.join(path, 'checkpoint_model.pth')))
        self.mlp.load_state_dict(torch.load(os.path.join(path, 'checkpoint_mlp.pth')))
        self.ca_layer.load_state_dict(torch.load(os.path.join(path, 'checkpoint_ca_layer.pth')))

        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint_model.pth')))
            self.mlp.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint_mlp.pth')))
            self.ca_layer.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint_ca_layer.pth')))

        preds = []
        trues = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        self.mlp.eval()
        self.ca_layer.eval()

        inference_total_time = 0.0
        num_test_batches = 0

        with torch.no_grad():
            for i, batch in enumerate(test_loader):
                batch_text = test_data.get_text(batch[-1])  # index
                batch_text_flattened = batch_text_flattened = batch_text.reshape(-1).tolist()
                batch_preds_text_flattened = test_data.get_preds_text(batch[-1]).reshape(-1).tolist()

                if self.Doc2Vec==False:
                    tokenized_output = self.tokenizer(
                        batch_text_flattened,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=256
                    )
                    language_max_len = tokenized_output['input_ids'].shape[1]
                    input_ids = tokenized_output['input_ids'].view(self.args.batch_size, self.args.seq_len, language_max_len).to(self.device)
                    attn_mask = tokenized_output['attention_mask'].view(self.args.batch_size, self.args.seq_len, language_max_len).to(self.device)
                    prompt_embeddings = self.llm_model.get_input_embeddings()(input_ids)

                    tokenized_output2 = self.tokenizer(
                        batch_preds_text_flattened,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=256
                    )
                    language_max_len2 = tokenized_output2['input_ids'].shape[1]
                    input_ids2 = tokenized_output2['input_ids'].view(self.args.batch_size, self.args.seq_len, language_max_len2).to(self.device)
                    attn_mask2 = tokenized_output2['attention_mask'].view(self.args.batch_size, self.args.seq_len, language_max_len2).to(self.device)
                    preds_prompt_embeddings = self.llm_model.get_input_embeddings()(input_ids2)

                else:
                    prompt = batch_text
                    prompt_embeddings = torch.tensor([self.text_model.infer_vector(text) for text in prompt]).to(self.device)
                if self.use_fullmodel:
                    prompt_emb =self.llm_model(inputs_embeds=prompt_embeddings).last_hidden_state
                    preds_prompt_emb = self.llm_model(inputs_embeds=preds_prompt_embeddings).last_hidden_state
                else:
                    prompt_emb=prompt_embeddings
                    preds_prompt_emb = preds_prompt_embeddings

                if self.Doc2Vec == False:
                    # Expand attn_mask to match prompt_emb dimensions
                    expanded_mask = attn_mask.unsqueeze(-1).expand_as(prompt_emb)
                    expanded_mask2 = attn_mask2.unsqueeze(-1).expand_as(preds_prompt_emb)

                    if self.pool_type == "avg":
                        # Mask the embeddings by setting padded tokens to 0
                        masked_emb = prompt_emb * expanded_mask
                        valid_counts = expanded_mask.sum(dim=2, keepdim=True).clamp(min=1)
                        pooled_emb = masked_emb.sum(dim=2) / valid_counts.squeeze(2)
                        prompt_emb = pooled_emb

                        masked_emb = preds_prompt_emb * expanded_mask2
                        valid_counts = expanded_mask2.sum(dim=2, keepdim=True).clamp(min=1)
                        pooled_emb = masked_emb.sum(dim=2) / valid_counts.squeeze(2)
                        preds_prompt_emb = pooled_emb

                    elif self.pool_type == "max":
                        # Mask the embeddings by setting padded tokens to a very small value
                        masked_emb = prompt_emb.masked_fill(expanded_mask == 0, float('-inf'))
                        pooled_emb, _ = masked_emb.max(dim=2)
                        prompt_emb = pooled_emb

                    elif self.pool_type == "min":
                        # Mask the embeddings by setting padded tokens to a very large value
                        masked_emb = prompt_emb.masked_fill(expanded_mask == 0, float('inf'))
                        pooled_emb, _ = masked_emb.min(dim=2)
                        prompt_emb = pooled_emb
                else:
                    prompt_emb = prompt_emb
                    preds_prompt_emb = preds_prompt_emb
                # prompt_emb = self.mlp(prompt_emb)

                prior_y = torch.from_numpy(test_data.get_prior_y(batch[-1])).float().to(self.device)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                infer_start = time.time()

                pred, true, *_ = self.run_one_batch(batch, test_data, text_embedding=prompt_emb, preds_text_embedding=preds_prompt_emb,prior_y=prior_y, test=True)

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                inference_total_time += (time.time() - infer_start)
                num_test_batches += 1

                pred = pred.detach().cpu().numpy()
                true = true.detach().cpu().numpy()

                preds.append(pred)
                trues.append(true)
                if i % 20 == 0:
                    input = batch[0].detach().cpu().numpy() # batch_x
                    if test_data.scale and self.args.inverse:
                        shape = input.shape
                        input = test_data.inverse_transform(input.squeeze(0)).reshape(shape)
                    gt = np.concatenate((input[0, :, -1], true[0, :, -1]), axis=0)
                    pd = np.concatenate((input[0, :, -1], pred[0, :, -1]), axis=0)
                    visual(gt, pd, os.path.join(folder_path, str(i) + '.pdf'))

        avg_infer_time = inference_total_time / max(num_test_batches, 1)
        print(f"[Profile] total inference time: {inference_total_time:.4f} sec")
        print(f"[Profile] avg inference time per batch: {avg_infer_time:.6f} sec")
        print(f"[Profile] avg inference time per sample: {avg_infer_time / self.args.batch_size:.6f} sec")

        preds = np.array(preds)
        trues = np.array(trues)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        print('test shape:', preds.shape, trues.shape)

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        # dtw calculation

        dtw = -999


        mae, mse, rmse, mape, mspe = metric(preds, trues)
        print('mse:{}, mae:{}'.format(mse, mae))
        f = open(self.args.save_name, 'a')
        # f.write(setting + "  \n")
        f.write(f'{self.args.model}\t{self.args.data_path[:-4]}\t{self.args.llm_model}\t{self.args.seq_len}\t{self.args.label_len}\t{self.args.pred_len}\t{self.args.text_emb}\t{self.args.prior_weight}\t{self.args.prompt_weight}\t')
        f.write('{}\t{}\t{}\t{}\t{}'.format(mse, mae, rmse, mape, mspe))
        f.write('\n')
        # f.write('\n')
        f.close()

        np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)

        # ===== text usefulness dump (optional) =====
        if getattr(self.args, "dump_text_usefulness", False):
            split = getattr(self.args, "dump_text_usefulness_split", "test")
            max_batches = getattr(self.args, "dump_text_usefulness_max_batches", None)

            if split == "test":
                d_obj, d_loader = test_data, test_loader
            elif split == "val":
                d_obj, d_loader = self._get_data(flag="val")
            elif split == "train":
                d_obj, d_loader = self._get_data(flag="train")
            else:
                d_obj, d_loader = test_data, test_loader

            # epoch is typically dumped as "final"
            self.dump_text_usefulness_csv(
                d_obj, d_loader, setting,
                split=split,
                epoch=None,
                max_batches=max_batches,
                corrupt_mode=getattr(self.args, "corrupt_text_mode", "none"),
                corrupt_frac=getattr(self.args, "corrupt_text_frac", 0.3),
                corrupt_noise_std=getattr(self.args, "corrupt_noise_std", 1.0),
            )

        return mse