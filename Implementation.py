#Qwen3 Next gated Attention using MLX 
import mlx.core as mx
import mlx.nn as nn

class Qwen3Attention(nn.Module): # GatedAttentionforLarge LanguageModels: Non-linearity,Sparsity, and Attention-Sink-Free ZihanQiu, Zekun Wang, Bo Zheng, KaiyueWen ,ZeyuHuang, Songlin Yang, RuiMen, Le Yu1, Suozhi Huang ,Fei Huang, Dayiheng Liu, Jingren Zhou, Junyang Lin, QwenTeam, Alibaba Group, University of Edinburgh, Stanford University, MIT ,Tsinghua University
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_key_value_heads: Optional[int] = None,
        max_seq_len: int = 2048,
        rope_theta: float = 10000.0,
        use_qk_norm: bool = True,
        headwise_attn_output_gate: bool = True,
        elementwise_attn_output_gate: bool = False,
        rms_norm_eps: float = 1e-6,
        qkv_bias: bool = False,
        attention_dropout: float = 0.0
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_key_value_heads = num_key_value_heads or num_heads
        self.num_key_value_groups = num_heads // self.num_key_value_heads
        self.head_dim = hidden_size // num_heads
        self.max_seq_len = max_seq_len
        self.use_qk_norm = use_qk_norm
        self.headwise_attn_output_gate = headwise_attn_output_gate
        self.elementwise_attn_output_gate = elementwise_attn_output_gate
        self.attention_dropout = attention_dropout
        
        assert self.head_dim * num_heads == hidden_size
        assert not (headwise_attn_output_gate and elementwise_attn_output_gate)
        
        # Query projection with gating
        if headwise_attn_output_gate:
            self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim + num_heads, bias=qkv_bias)
        elif elementwise_attn_output_gate:
            self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim * 2, bias=qkv_bias)
        else:
            self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=qkv_bias)
            
        self.k_proj = nn.Linear(hidden_size, self.num_key_value_heads * self.head_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(hidden_size, self.num_key_value_heads * self.head_dim, bias=qkv_bias)
        self.o_proj = nn.Linear(num_heads * self.head_dim, hidden_size, bias=qkv_bias)
        
        # QK normalization 
        if use_qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim, eps=rms_norm_eps)
            self.k_norm = nn.RMSNorm(self.head_dim, eps=rms_norm_eps)
            
        # Rotary embedding
        self.rope_theta = rope_theta
        
        self.scale = 1.0 / math.sqrt(self.head_dim)

    def repeat_kv(self, x: mx.array, n_rep: int) -> mx.array:
        """Repeat key/value heads to match Q heads"""
        if n_rep == 1:
            return x
        batch, num_kv_heads, seq_len, head_dim = x.shape
        return mx.repeat(x[:, :, None, :, :], n_rep, axis=2).reshape(
            batch, num_kv_heads * n_rep, seq_len, head_dim
        )

    def __call__(
        self,
        hidden_states: mx.array,
        attention_mask: Optional[mx.array] = None,
        position_ids: Optional[mx.array] = None,
        use_causal_mask: bool = False
    ) -> mx.array:
        
        batch_size, seq_len, _ = hidden_states.shape
        
        # Project to Q, K, V
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)
        
        # Handle gating 
        gate_score = None
        if self.headwise_attn_output_gate:
            # Split into queries and gate scores
            query_states = query_states.reshape(batch_size, seq_len, self.num_key_value_heads, -1)
            split_result = mx.split(
                query_states, 
                [self.head_dim * self.num_key_value_groups], 
                axis=-1
            )
            query_states, gate_score = split_result[0], split_result[1]
            gate_score = gate_score.reshape(batch_size, seq_len, -1, 1)
            query_states = query_states.reshape(batch_size, seq_len, -1, self.head_dim)
            
        elif self.elementwise_attn_output_gate:
            query_states = query_states.reshape(batch_size, seq_len, self.num_key_value_heads, -1)
            split_result = mx.split(
                query_states,
                [self.head_dim * self.num_key_value_groups],
                axis=-1
            )
            query_states, gate_score = split_result[0], split_result[1]
            gate_score = gate_score.reshape(batch_size, seq_len, -1, self.head_dim)
            query_states = query_states.reshape(batch_size, seq_len, -1, self.head_dim)
        
        # Reshape for attention computation
        query_states = query_states.reshape(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        key_states = key_states.reshape(batch_size, seq_len, self.num_key_value_heads, self.head_dim).transpose(0, 2, 1, 3)
        value_states = value_states.reshape(batch_size, seq_len, self.num_key_value_heads, self.head_dim).transpose(0, 2, 1, 3)
        
        # Apply QK normalization
        if self.use_qk_norm:
            query_states = self.q_norm(query_states)
            key_states = self.k_norm(key_states)

        # Apply rotary embeddings 
        query_states = mx.fast.rope( #We use mx.fast.rope for speed
            query_states, 
            self.head_dim,
            traditional=False, 
            base=self.rope_theta, #Theta required for fast
            scale=1.0, 
            offset=0
        ) 
        key_states = mx.fast.rope(
            key_states, 
            self.head_dim,
            traditional=False, 
            base=self.rope_theta,
            scale=1.0, 
            offset=0
        )
                
        # Repeat K,V heads to match Q heads for grouped-query attention
        key_states = self.repeat_kv(key_states, self.num_key_value_groups)
        value_states = self.repeat_kv(value_states, self.num_key_value_groups)
        
        # Compute attention scores
        attn_scores = (query_states @ key_states.transpose(0, 1, 3, 2)) * self.scale
        # Apply causal mask 
        if attention_mask is not None: #Option to use for non AR modelling
            attn_scores = mx.where(attention_mask == 0, -65504.0, attn_scores)
        elif use_causal_mask:
            # Create causal mask
            causal_mask = mx.triu(mx.ones((seq_len, seq_len)), k=1).astype(mx.bool_)
            attn_scores = mx.where(causal_mask, -65504.0, attn_scores)
        
        # Apply softmax
        attn_weights = mx.softmax(attn_scores.astype(mx.float32), axis=-1).astype(query_states.dtype)
        
        # Compute attention output
        attn_output = attn_weights @ value_states
        attn_output = attn_output.transpose(0, 2, 1, 3)
        
        # Apply gating
        if gate_score is not None:
            gate = mx.sigmoid(gate_score)
            attn_output = attn_output * gate
        
        # Reshape and project output
        attn_output = attn_output.reshape(batch_size, seq_len, self.hidden_size)
        return self.o_proj(attn_output)
 
