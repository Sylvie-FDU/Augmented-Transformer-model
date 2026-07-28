import math

import torch
import torch.nn as nn
import torch.nn.functional as Fun


# ===== Padding / variable-N helpers (NEW) =====
def infer_valid_mask(x: torch.Tensor) -> torch.Tensor:
    """Infer valid particles from padded [B,N,F] tensor.
    True = valid particle, False = padding.
    """
    # Sum over feature dim; padded rows are all-zeros by construction
    return (x.abs().sum(dim=-1) > 0)

def masked_mean_over_N(x: torch.Tensor, valid_mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Masked mean over N dimension for x: [B,N,F] with valid_mask: [B,N]."""
    w = valid_mask.float().unsqueeze(-1)  # [B,N,1]
    denom = w.sum(dim=1).clamp(min=1.0)   # [B,1]
    return (x * w).sum(dim=1) / (denom + eps)  # [B,F]

def masked_mean_over_NF(mask_like: torch.Tensor, valid_mask: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Masked mean over (N,F) for mask_like: [B,N,F]. Returns [B]."""
    w = valid_mask.float().unsqueeze(-1)  # [B,N,1]
    denom = (w.sum(dim=1).squeeze(-1) * mask_like.size(-1)).clamp(min=1.0)  # [B]
    num = (mask_like * w).sum(dim=(1, 2))
    return num / (denom + eps)

def masked_peak_std(x: torch.Tensor, valid_mask: torch.Tensor, thr: float) -> torch.Tensor:
    """Std of x values where |x|>thr and valid_mask is True. Returns [B]."""
    peak_bool = (x.abs() > thr) & valid_mask.unsqueeze(-1)  # [B,N,F]
    cnt = peak_bool.sum(dim=(1, 2))
    # avoid division by zero; if cnt==0 -> std=0
    safe_cnt = cnt.clamp(min=1)
    vals = x.masked_fill(~peak_bool, 0.0)
    mean = vals.sum(dim=(1, 2)) / safe_cnt
    mean2 = (vals * vals).sum(dim=(1, 2)) / safe_cnt
    var = (mean2 - mean * mean).clamp(min=0.0)
    std = torch.sqrt(var)
    std = torch.where(cnt > 0, std, torch.zeros_like(std))
    return std

# ===== Improved Positional Encoding for ATOFMS =====
class ATOFMSPositionalEncoding(nn.Module):
    """
    ATOFMS专用位置编码:
    - Learned m/z embedding (每个m/z位置有独特特征)
    - 显式极性嵌入 (负离子 vs 正离子)
    - 物理m/z值编码 (实际质量数)
    """
    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        
        # 1. Learned位置嵌入 (替代sinusoidal)
        self.mz_embed = nn.Embedding(max_len, d_model)
        
        # 2. 极性嵌入 (0=负离子, 1=正离子)
        self.polarity_embed = nn.Embedding(2, d_model)
        
        # 3. 物理m/z值编码 [-250, -249, ..., -1, +1, +2, ..., +250]
        mz_values = torch.cat([
            torch.arange(-250, 0, dtype=torch.float32),   # 负离子
            torch.arange(1, 251, dtype=torch.float32)     # 正离子
        ])
        self.register_buffer('mz_values', mz_values)
        self.mz_value_proj = nn.Linear(1, d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, F, d_model] 或 [B*K, F, d_model]
        Returns:
            [B, F, d_model] 添加了位置编码
        """
        F = x.size(1)
        device = x.device
        
        # 位置索引
        pos_ids = torch.arange(F, device=device)
        
        # 极性标记 (前250是负离子, 后250是正离子)
        polarity = (pos_ids >= 250).long()
        
        # 三种编码融合
        pe = self.mz_embed(pos_ids)                                    # 位置特征
        pe = pe + self.polarity_embed(polarity)                        # 极性特征
        pe = pe + self.mz_value_proj(self.mz_values[:F].unsqueeze(-1)) # 物理值
        
        return x + pe.unsqueeze(0)  # [1, F, d_model] broadcast到[B, F, d_model]

# ===== Positional Encoding (sine-cosine) =====
class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, L, d_model]
        L = x.size(1)
        return x + self.pe[:, :L]

# ===== Prototype Aggregator (保持不变) =====
class PrototypeAggregator(nn.Module):
    """从 N 个杂乱的颗粒中，提取 K 个"典型代表" """

    def __init__(self, d_raw_proj: int, num_prototypes: int):
        super().__init__()
        self.num_prototypes = num_prototypes

        self.scout_net = nn.Sequential(
            nn.Linear(500, d_raw_proj),
            nn.LayerNorm(d_raw_proj),
            nn.ReLU(),
            nn.Linear(d_raw_proj, d_raw_proj)
        )

        self.prototype_queries = nn.Parameter(torch.randn(num_prototypes, d_raw_proj))

    def forward(self, x_raw: torch.Tensor, valid_mask: torch.Tensor | None = None):
        """
        Args:
            x_raw: [B, N, F] 原始光谱数据
            valid_mask: [B, N] True=有效粒子, False=padding (可选; 不传则自动推断)
        Returns:
            prototypes: [B, K, F] 聚合后的典型谱图
            attn_weights: [B, K, N] 说明每个典型代表是由哪些 N 贡献的
        """
        B, N, F = x_raw.size()

        if valid_mask is None:
            valid_mask = infer_valid_mask(x_raw)  # [B,N]

        # 防止某些样本全padding导致 softmax(NaN)
        valid_mask = valid_mask.clone()
        empty = (valid_mask.sum(dim=1) == 0)
        if empty.any():
            valid_mask[empty, 0] = True

        keys = self.scout_net(x_raw)  # [B, N, d_proj]
        queries = self.prototype_queries.unsqueeze(0).expand(B, -1, -1)  # [B, K, d_proj]
        scores = torch.matmul(queries, keys.transpose(1, 2)) / math.sqrt(keys.size(-1))  # [B,K,N]

        # ✅关键：mask掉padding粒子，避免padding(全0)被bias变成“伪token”
        scores = scores.masked_fill(~valid_mask.unsqueeze(1), -1e9)

        attn_weights = Fun.softmax(scores, dim=-1)  # [B, K, N]
        prototypes = torch.matmul(attn_weights, x_raw)  # [B, K, F] (padding位x_raw=0, 不贡献)
        return prototypes, attn_weights


# ===== 统一的特征编码器接口 =====
class FeatureEncoder(nn.Module):
    """
    统一接口的特征编码器
    输入: [B, K, F, d_model] - K个原型，每个有F个特征
    输出: [B, K, F, d_model] - 在F维度上建模后的特征
    """
    
    def __init__(self, encoder_type: str, d_model: int, n_layers: int, 
                 n_head: int, dropout: float, max_len: int, 
                 conv_kernel: int, conv_use_residual: bool,
                 use_pos_enc: bool, use_attn_mask: bool = False,
                 dim_feedforward: int | None = None):
        super().__init__()
        self.encoder_type = encoder_type
        self.use_attn_mask = use_attn_mask
        ff_dim = dim_feedforward if dim_feedforward is not None else 4 * d_model
        
        if encoder_type == 'trans':
            # Transformer: 在F维度上做self-attention
            self.pos_enc = PositionalEncoding(d_model, max_len) if use_pos_enc else nn.Identity()
            
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_head,
                dim_feedforward=ff_dim,
                batch_first=True,
                activation="gelu",
                norm_first=True,
                dropout=dropout,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
            
        elif encoder_type == 'conv':
            # 卷积: 在F维度上做1D卷积
            conv_blocks = []
            n_conv_layers = max(1, n_layers)
            for _ in range(n_conv_layers):
                conv_blocks.extend([
                    nn.Conv1d(d_model, d_model, kernel_size=conv_kernel, 
                             padding=conv_kernel // 2),
                    nn.GELU(),
                    nn.Conv1d(d_model, d_model, kernel_size=conv_kernel, 
                             padding=conv_kernel // 2),
                    nn.GELU(),
                ])
            self.conv_enc = nn.Sequential(*conv_blocks)
            self.conv_ln = nn.LayerNorm(d_model)
            self.conv_use_residual = conv_use_residual
            
        elif encoder_type == 'mlp':
            # MLP: 对每个特征独立处理（feature-wise MLP）
            mlp_blocks = []
            n_mlp_layers = max(1, n_layers)
            for _ in range(n_mlp_layers):
                mlp_blocks.extend([
                    nn.Linear(d_model, d_model * 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_model * 2, d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ])
            self.mlp_enc = nn.Sequential(*mlp_blocks)
            self.mlp_ln = nn.LayerNorm(d_model)
            
        elif encoder_type == 'hybrid':
            # Hybrid: Conv捕捉局部 + Transformer捕捉全局
            # Stage 1: 局部特征提取 (卷积层捕捉同位素、氧化态模式)
            self.local_conv = nn.Sequential(
                nn.Conv1d(d_model, d_model, kernel_size=conv_kernel, 
                         padding=conv_kernel // 2),
                nn.GELU(),
                nn.Conv1d(d_model, d_model, kernel_size=conv_kernel, 
                         padding=conv_kernel // 2),
            )
            self.local_ln = nn.LayerNorm(d_model)
            
            # Stage 2: 全局关联建模 (Transformer学习跨极性关联)
            self.pos_enc = PositionalEncoding(d_model, max_len) if use_pos_enc else nn.Identity()
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_head,
                dim_feedforward=ff_dim,
                batch_first=True,
                activation="gelu",
                norm_first=True,
                dropout=dropout,
            )
            self.global_trans = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
            
        elif encoder_type == 'none':
            # 无编码器: 直接过
            pass
        else:
            raise ValueError(f'Unsupported encoder_type: {encoder_type}')
    
    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: [B, K, F, d_model]
            attn_mask: [B*K, F] 可选的attention mask (True的位置会被mask)
        Returns:
            [B, K, F, d_model] - 在F维度上编码后的特征
        """
        B, K, F, D = x.size()
        
        if self.encoder_type == 'trans':
            # 将K个原型独立处理: [B, K, F, d_model] -> [B*K, F, d_model]
            x_flat = x.view(B * K, F, D)
            x_pos = self.pos_enc(x_flat)  # 位置编码
            
            # Transformer支持src_key_padding_mask
            if self.use_attn_mask and attn_mask is not None:
                x_enc = self.encoder(x_pos, src_key_padding_mask=attn_mask)
            else:
                x_enc = self.encoder(x_pos)
            return x_enc.view(B, K, F, D)
            
        elif self.encoder_type == 'conv':
            # 卷积在F维度上操作: [B, K, F, d_model] -> [B*K, d_model, F]
            x_flat = x.view(B * K, F, D).transpose(1, 2)  # [B*K, d_model, F]
            
            # 如果有mask，将masked位置清零
            if self.use_attn_mask and attn_mask is not None:
                mask_weight = (~attn_mask).float().unsqueeze(1)  # [B*K, 1, F]
                x_flat = x_flat * mask_weight
            
            x_conv = self.conv_enc(x_flat)  # [B*K, d_model, F]
            x_conv = x_conv.transpose(1, 2)  # [B*K, F, d_model]
            
            if self.conv_use_residual:
                x_res = x.view(B * K, F, D)
                x_out = self.conv_ln(x_conv + x_res)
            else:
                x_out = self.conv_ln(x_conv)
            return x_out.view(B, K, F, D)
            
        elif self.encoder_type == 'mlp':
            # MLP逐特征处理: [B, K, F, d_model] -> 保持形状
            x_flat = x.view(B * K * F, D)
            x_mlp = self.mlp_enc(x_flat)
            x_out = self.mlp_ln(x_mlp + x_flat)  # 残差连接
            x_out = x_out.view(B, K, F, D)
            
            # 如果有mask，将masked位置清零
            if self.use_attn_mask and attn_mask is not None:
                mask_weight = (~attn_mask).float().view(B, K, F, 1)  # [B, K, F, 1]
                x_out = x_out * mask_weight
            
            return x_out
            
        elif self.encoder_type == 'hybrid':
            # Hybrid: 先局部卷积，再全局Transformer
            x_flat = x.view(B * K, F, D)  # [B*K, F, d_model]
            
            # Stage 1: 局部特征 (Conv捕捉同位素峰、氧化态序列)
            x_local_input = x_flat.transpose(1, 2)  # [B*K, d_model, F]
            
            # 如果有mask，卷积前清零masked位置
            if self.use_attn_mask and attn_mask is not None:
                mask_weight = (~attn_mask).float().unsqueeze(1)  # [B*K, 1, F]
                x_local_input = x_local_input * mask_weight
            
            x_local = self.local_conv(x_local_input).transpose(1, 2)  # [B*K, F, d_model]
            x_local = self.local_ln(x_local + x_flat)  # 残差连接
            
            # Stage 2: 全局特征 (Transformer学习Na+↔Cl-等跨极性关联)
            x_global = self.pos_enc(x_local)  # 位置编码
            
            # Transformer应用attention mask
            if self.use_attn_mask and attn_mask is not None:
                x_global = self.global_trans(x_global, src_key_padding_mask=attn_mask)
            else:
                x_global = self.global_trans(x_global)
            
            return x_global.view(B, K, F, D)
            
        elif self.encoder_type == 'none':
            return x
        
        else:
            raise ValueError(f'Unsupported encoder_type: {self.encoder_type}')


# ===== 主模型 (集成FiLM和Sparsity Mask) =====
class FeatureTransformerModel(nn.Module):
    def __init__(self, d_model: int, num_components: int, d_meteo: int,
                 fuse_mult: int, *, n_layers: int = 2, n_head: int = 8,
                 dim_feedforward: int | None = None,
                 max_len: int = 500, num_prototypes: int = 8,
                 dropout: float = 0.1,
                 use_gate: bool = True, use_residual: bool = True,
                 fusion_mode: str = 'mul', encoder_type: str = 'hybrid',
                 conv_kernel: int = 5, conv_use_residual: bool = True,
                 use_pos_enc: bool = True, shuffle_tokens: bool = False,
                 d_proj: int = 64,
                 # === 新增参数 ===
                 use_film: bool = False,           # 启用FiLM调制
                 use_sparsity_mask: bool = False,  # 启用稀疏性mask
                 sparsity_mask_mode: str = 'soft',  # 'soft'=软加权, 'hard'=硬mask, 'both'=两者结合
                 sparsity_threshold: float = 1e-4,  # 硬mask阈值
                 sparsity_temperature: float = 2.0,  # Soft mask的陡度
                 component_wise_gate: bool =False,   # 组分级gate (推荐True)
                 # === 新增: 基质效应建模 ===
                 use_dynamic_rsf: bool = False,       # 动态RSF学习
                 use_complexity_feat: bool = False,   # 谱图复杂度特征
                 use_polarity_ratio: bool = False     # 极性比例特征
                 ):
        """
        Feature-wise attention model with prototype aggregation.
        
        新增功能:
        - FiLM (Feature-wise Linear Modulation): 用气象特征调制光谱特征
        - Soft/Hard Sparsity Mask: 降低或屏蔽零值/低强度m/z的权重
        - Component-wise Gate: 每个组分独立学习气象敏感性
        - Dynamic RSF: 基质感知的相对灵敏度因子学习
        - Spectral Complexity: 谱图复杂度作为混合态proxy
        - Polarity Ratio: 跨极性比例特征
        
        Args:
            use_film: 是否启用FiLM气象调制
            use_sparsity_mask: 是否启用稀疏性mask
            sparsity_mask_mode: 'soft'=软加权 | 'hard'=attention mask | 'both'=结合
            sparsity_threshold: 硬mask的强度阈值
            sparsity_temperature: 软mask的陡度(越大越平滑)
            component_wise_gate: True=组分级gate [C,d_meteo] | False=共享gate [d_meteo]
            use_dynamic_rsf: 是否启用动态RSF校正
            use_complexity_feat: 是否使用谱图复杂度特征
            use_polarity_ratio: 是否使用极性比例特征
        """
        super().__init__()

        self.shuffle_tokens = shuffle_tokens
        self.encoder_type = encoder_type
        self.num_prototypes = num_prototypes
        self.use_film = use_film
        self.use_sparsity_mask = use_sparsity_mask
        self.sparsity_mask_mode = sparsity_mask_mode
        self.sparsity_threshold = sparsity_threshold
        self.sparsity_temperature = sparsity_temperature
        self.component_wise_gate = component_wise_gate
        self.use_dynamic_rsf = use_dynamic_rsf
        self.use_complexity_feat = use_complexity_feat
        self.use_polarity_ratio = use_polarity_ratio


        # === 1. 原型聚合层 ===
        self.prototype_aggregator = PrototypeAggregator(
            d_raw_proj=d_proj,
            num_prototypes=num_prototypes
        )

        # === 2. 特征投影层 ===
        # self.feature_proj = nn.Linear(1, d_model)
        # 每个 m/z 通道有独立的基础嵌入向量，强度值对其做幅度调制
        self.feature_embed = nn.Embedding(max_len, d_model)  # max_len=500，覆盖全部 m/z 位置
        self.intensity_proj = nn.Linear(1, d_model, bias=False)  # 强度→调制系数，无偏置

        # === 3. 统一的特征编码器 ===
        # 判断是否需要将硬mask传递给encoder
        use_attn_mask = (
            use_sparsity_mask and 
            sparsity_mask_mode in ['hard', 'both']
        )
        
        self.feature_encoder = FeatureEncoder(
            encoder_type=encoder_type,
            d_model=d_model,
            n_layers=n_layers,
            n_head=n_head,
            dropout=dropout,
            max_len=max_len,
            conv_kernel=conv_kernel,
            conv_use_residual=conv_use_residual,
            use_pos_enc=use_pos_enc,
            use_attn_mask=use_attn_mask,  # ← 新增参数
            dim_feedforward=dim_feedforward,
        )

        # === 4. FiLM模块 (新增) ===
        if self.use_film:
            film_hidden = max(d_meteo * 2, 32)  # 至少32维隐藏层
            self.meteo_to_gamma = nn.Sequential(
                nn.Linear(d_meteo, film_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(film_hidden, d_model)
            )
            self.meteo_to_beta = nn.Sequential(
                nn.Linear(d_meteo, film_hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(film_hidden, d_model)
            )

        # === 5. 下游模块 ===
        self.mz_attn = MZAttention(d_model)
        self.p_attn = ParticleAttention(d_model, num_components)

        # === 6. 气象门控 (改进: 组分级gate) ===
        self.use_gate = use_gate
        if component_wise_gate:
            # 每个组分有独立的气象敏感性 [C, d_meteo]
            self.meteo_gate = nn.Parameter(torch.randn(num_components, d_meteo) * 0.1)
        else:
            # 原始方案: 所有组分共享 [d_meteo]
            self.meteo_gate = nn.Parameter(torch.full((d_meteo,), -2.0))

        # === 7. 气象融合模块 ===
        self.meteo_fuse = MeteoFuse(
            d_model, d_meteo, fuse_mult, dropout, 
            use_residual, fusion_mode
        )

        # === 8. 基质效应建模模块 (新增) ===
        if self.use_dynamic_rsf:
            # 动态RSF网络: 从组分特征学习RSF校正因子
            self.rsf_net = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model // 2, 1)
            )
        
        if self.use_complexity_feat:
            # 谱图复杂度投影: 将4维复杂度向量投影到d_model
            self.complexity_proj = nn.Sequential(
                nn.Linear(4, d_model // 4),
                nn.ReLU(),
                nn.Linear(d_model // 4, d_model)
            )
        
        if self.use_polarity_ratio:
            # 极性比例投影: 将正负离子强度比投影到d_model
            self.polarity_proj = nn.Sequential(
                nn.Linear(num_prototypes, d_model // 4),
                nn.ReLU(),
                nn.Linear(d_model // 4, d_model)
            )

        # === 9. 输出投影 ===
        self.out_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
            )

        self.apply(self._init_weights)

    def forward(self, x: torch.Tensor, meteo: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            x: [B, N, F] 原始光谱数据 (F=500: 前250负离子,后250正离子)
            meteo: [B, d_meteo] 气象特征
        Returns:
            logits: [B, C] 各组分的回归输出
        """
        B, N, F = x.size()

        if valid_mask is None:
            valid_mask = infer_valid_mask(x)  # [B,N]
        valid_mask = valid_mask.to(dtype=torch.bool, device=x.device)
        # 防止某些样本全padding导致后续统计/softmax出现NaN
        if (valid_mask.sum(dim=1) == 0).any():
            valid_mask = valid_mask.clone()
            empty = (valid_mask.sum(dim=1) == 0)
            valid_mask[empty, 0] = True

        # === 可选特征打乱 (仅用于消融实验) ===
        if self.shuffle_tokens and self.training:
            perm = torch.randperm(F, device=x.device)
            x = x[:, :, perm]

        # === Step 0: 计算辅助特征 (基质效应建模) ===
        complexity_feat = None
        polarity_feat = None
        
        if self.use_complexity_feat:
            # 谱图复杂度特征 (4维向量) —— 需要忽略padding粒子
            peak_mask = (x.abs() > self.sparsity_threshold).float()  # [B,N,F]

            # 1. 全局峰密度
            global_peak_density = masked_mean_over_NF(peak_mask, valid_mask)  # [B]

            # 2. 负离子峰密度
            neg_peak_density = masked_mean_over_NF(peak_mask[:, :, :250], valid_mask)  # [B]

            # 3. 正离子峰密度
            pos_peak_density = masked_mean_over_NF(peak_mask[:, :, 250:], valid_mask)  # [B]

            # 4. 峰强标准差 (仅对有效粒子 + 超阈值峰)
            peak_intensity_std = masked_peak_std(x, valid_mask, self.sparsity_threshold)  # [B]

            # 组合成复杂度向量 [B,4]
            complexity_vec = torch.stack(
                [global_peak_density, neg_peak_density, pos_peak_density, peak_intensity_std],
                dim=-1
            )

            # 投影到d_model空间 [B, d_model]
            complexity_feat = self.complexity_proj(complexity_vec)

        # === Step 1: 原型聚合 [B, N, F] -> [B, K, F] ===
        prototypes, n_attn = self.prototype_aggregator(x, valid_mask=valid_mask)
        K = prototypes.size(1)
        
        if self.use_polarity_ratio:
            # 极性比例特征: 每个原型的正负离子强度比
            neg_intensity = (prototypes[:, :, :250].abs() > self.sparsity_threshold).float().mean(dim=-1)  # [B, K]
            pos_intensity = (prototypes[:, :, 250:].abs() > self.sparsity_threshold).float().mean(dim=-1)  # [B, K]
            polarity_ratio = torch.log((pos_intensity + 1e-8) / (neg_intensity + 1e-8))  # [B, K]

            # 投影到d_model [B, d_model]
            polarity_feat = self.polarity_proj(polarity_ratio)

        # === Step 1.5: Sparsity Mask 生成 (新增) ===
        soft_mask_weight = None  # 软加权 [B, F]
        hard_attn_mask = None    # 硬mask [B*K, F]
        
        if self.use_sparsity_mask:
            # 计算每个m/z在N个原始颗粒上的平均强度
            intensity = masked_mean_over_N(x, valid_mask)  # [B, F]
            
            # === 模式1: Soft Mask (软加权) ===
            if self.sparsity_mask_mode in ['soft', 'both']:
                # 标准化强度 (batch内标准化)
                intensity_mean = intensity.mean(dim=1, keepdim=True)  # [B, 1]
                intensity_std = intensity.std(dim=1, keepdim=True) + 1e-6  # [B, 1]
                intensity_norm = (intensity - intensity_mean) / intensity_std  # [B, F]
                
                # Sigmoid软mask (高强度→权重接近1, 低强度→权重接近0)
                soft_mask_weight = torch.sigmoid(
                    intensity_norm * self.sparsity_temperature
                )  # [B, F] ∈ [0, 1]
                
                # 应用到原型 [B, K, F]
                prototypes = prototypes * soft_mask_weight.unsqueeze(1)
            
            # === 模式2: Hard Mask (Attention Mask) ===
            if self.sparsity_mask_mode in ['hard', 'both']:
                # 生成二值mask: True表示需要被mask掉的位置
                hard_mask = (intensity.abs() < self.sparsity_threshold)  # [B, F]
                
                # 扩展到所有原型: [B, F] -> [B*K, F]
                hard_attn_mask = hard_mask.unsqueeze(1).expand(B, K, F).reshape(B * K, F)

        # === Step 2: 特征投影 [B, K, F] -> [B, K, F, d_model] ===
        # x_proj = self.feature_proj(prototypes.unsqueeze(-1))  # [B, K, F, d_model]
        # 改动后
        F_actual = prototypes.size(-1)  # 实际特征维度（通常=500）
        mz_ids = torch.arange(F_actual, device=prototypes.device)  # [F]
        base_emb = self.feature_embed(mz_ids)  # [F, d_model]
        # 强度调制：每个通道的嵌入被其强度值缩放
        intensity_scale = self.intensity_proj(prototypes.unsqueeze(-1))  # [B,K,F,d_model]
        x_proj = base_emb.unsqueeze(0).unsqueeze(0) + intensity_scale  # [B,K,F,d_model]

        # === Step 3: 特征编码 (在F维度上建模, 传入hard mask) ===
        x_enc = self.feature_encoder(x_proj, attn_mask=hard_attn_mask)  # [B, K, F, d_model]

        # === Step 3.5: FiLM调制 (新增) ===
        if self.use_film:
            # 生成调制参数
            gamma = torch.sigmoid(self.meteo_to_gamma(meteo))  # [B, d_model] ∈ [0,1]
            gamma = gamma * 1.5 + 0.5  # 缩放到[0.5, 2.0], 避免极端抑制
            beta = self.meteo_to_beta(meteo)  # [B, d_model]
            
            # 应用FiLM: x' = γ ⊙ x + β
            # broadcast: [B, 1, 1, d_model] 到 [B, K, F, d_model]
            x_enc = x_enc * gamma.view(B, 1, 1, -1) + beta.view(B, 1, 1, -1)

        # === Step 4: 展平K和F维度 [B, K, F, d_model] -> [B, K*F, d_model] ===
        x_flat = x_enc.view(B, K * F, -1)

        # === Step 5: MZ Attention (特征级精炼) ===
        mz_feat = self.mz_attn(x_flat)  # [B, K*F, d_model]

        # === Step 6: Particle Attention (组分级聚合) ===
        comp_feat, _ = self.p_attn(mz_feat)  # [B, C, d_model]
        
        # === Step 6.5: 融合辅助特征 (新增) ===
        if complexity_feat is not None:
            # 谱图复杂度特征添加到所有组分
            comp_feat = comp_feat + complexity_feat.unsqueeze(1).expand(B, comp_feat.size(1), -1)
        
        if polarity_feat is not None:
            # 极性比例特征添加到所有组分
            comp_feat = comp_feat + polarity_feat.unsqueeze(1).expand(-1, comp_feat.size(1), -1)
        
        # === Step 6.8: 动态RSF校正 (新增) ===
        rsf_scale = None
        if self.use_dynamic_rsf:
            # 从组分特征学习RSF校正因子
            rsf_logits = self.rsf_net(comp_feat)  # [B, C, 1]
            # 限制到[0.5, 2.0]区间 (避免极端值)
            rsf_scale = torch.sigmoid(rsf_logits) * 1.5 + 0.5  # [B, C, 1] ∈ [0.5, 2.0]
            # 应用RSF校正到组分特征
            comp_feat = comp_feat * rsf_scale

        # === Step 7: 气象融合 (支持组分级gate) ===
        if self.use_gate:
            gate = torch.sigmoid(self.meteo_gate)  # [C, d_meteo] 或 [d_meteo]
            
            if self.component_wise_gate:
                # 组分级gate: [B, 1, d_meteo] × [C, d_meteo] → [B, C, d_meteo]
                m = meteo.unsqueeze(1) * gate  # broadcast自动处理
            else:
                # 原始共享gate: [B, d_meteo] × [d_meteo] → [B, d_meteo]
                m = (meteo * gate).unsqueeze(1).expand(-1, comp_feat.size(1), -1)
        else:
            m = meteo.unsqueeze(1).expand(-1, comp_feat.size(1), -1)
        
        fused = self.meteo_fuse(comp_feat, m)

        # norm_feat = self.norm(comp_feat)
        # logits = self.out_proj(norm_feat).squeeze(-1)

        # === Step 8: 输出投影 ===
        logits = self.out_proj(fused).squeeze(-1)  # [B, C]
        
        # === (可选) 返回RSF用于可视化 ===
        # 如果需要分析RSF,可以return (logits, rsf_scale)
        return logits

    def _init_weights(self, module: nn.Module):
        """Xavier初始化"""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, ParticleAttention):
            nn.init.xavier_uniform_(module.query)
        elif isinstance(module, nn.Conv1d):
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                nn.init.zeros_(module.bias)



# ===== MZ Attention =====
class MZAttention(nn.Module):
    """特征级FFN处理"""
    def __init__(self, d_model):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x):  # [B, L, d_model]
        return self.ffn(x)


# ===== Particle Attention =====
class ParticleAttention(nn.Module):
    """组分级注意力聚合"""
    def __init__(self, d_model, num_components):
        super().__init__()
        self.query = nn.Parameter(torch.randn(num_components, d_model))
        self.post_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, x):  # [B, L, d_model]
        scores = torch.matmul(self.query.unsqueeze(0), x.transpose(1, 2))  # [B, C, L]
        w = Fun.softmax(scores, dim=-1)
        out = torch.matmul(w, x)  # [B, C, d_model]
        return self.post_ffn(out), w


# ===== Meteo Fusion =====
class MeteoFuse(nn.Module):
    """气象特征融合模块"""
    def __init__(self, d_model: int, d_meteo: int, fuse_mult: int,
                 dropout: float = 0.1, use_residual: bool = True,
                 fusion_mode: str = 'concat'):
        super().__init__()
        self.use_residual = use_residual
        self.fusion_mode = fusion_mode

        hidden = d_model * fuse_mult
        in_dim = d_model + d_meteo if fusion_mode == 'concat' else d_model

        self.fc1 = nn.Linear(in_dim, hidden)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hidden)

        self.fc2 = nn.Linear(hidden, hidden)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(hidden)

        if fusion_mode in {'add', 'mul'}:
            self.meteo_proj = nn.Linear(d_meteo, d_model)
        else:
            self.meteo_proj = None

        self.fc3 = nn.Linear(hidden, d_model)
        self.norm_out = nn.LayerNorm(d_model)

    def forward(self, feat: torch.Tensor, meteo: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat: [B, C, d_model]
            meteo: [B, C, d_meteo]
        Returns:
            [B, C, d_model]
        """
        if self.fusion_mode == 'concat':
            inp = torch.cat([feat, meteo], dim=-1)
        else:
            m_proj = self.meteo_proj(meteo)
            if self.fusion_mode == 'add':
                inp = feat + m_proj
            elif self.fusion_mode == 'mul':
                inp = feat * m_proj
            else:
                raise ValueError(f'Unsupported fusion_mode: {self.fusion_mode}')

        x = self.norm1(self.drop1(self.act1(self.fc1(inp))))
        x = self.norm2(self.drop2(self.act2(self.fc2(x))))
        x = self.fc3(x)

        if self.use_residual:
            x = x + feat

        return self.norm_out(x)
