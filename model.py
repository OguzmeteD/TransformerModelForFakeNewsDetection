import torch.nn as nn
import torch
import math
import singleattention
import mlpblock
import torch
import torch.nn as nn
import torch.nn.functional as F

class TransformerModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, context_length, number_transformer_blocks):
        super().__init__()
        self.embed_dim = embed_dim
        self.vocab_size = vocab_size
        self.context_length = context_length

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.posit = nn.Embedding(context_length, embed_dim)

        
        self.transformerBlocks = nn.Sequential(
            *[mlpblock.MLPsublayer(embed_dim) for _ in range(number_transformer_blocks)]
        )

        self.finalLayerNorm = nn.LayerNorm(embed_dim)
        self.finalLinear = nn.Linear(embed_dim, vocab_size, bias=False)

        
        self.finalLinear.weight = self.embedding.weight

    def forward(self, tokenx):  # tokenx: [B, T]
        B, T = tokenx.size()

        
        pos_idx = torch.arange(T, device=tokenx.device).unsqueeze(0).expand(B, T)
        embed = self.embedding(tokenx)           # [B, T, E]
        pos = self.posit(pos_idx)               # [B, T, E]
        x = embed + pos

        x = self.transformerBlocks(x)           # [B, T, E]
        x = self.finalLayerNorm(x)              # [B, T, E]
        logits = self.finalLinear(x)            # [B, T, V]
        return logits

    @torch.no_grad()
    def generate(self, tokx, temperature=1.0, n_new_tokens=50):
        self.eval()
        out = tokx.clone()  # [B, T0]
        for _ in range(n_new_tokens):
            
            x = self(out[:, -self.context_length:])   # [B, t, V]
            logits = x[:, -1, :]                      # [B, V]

            if temperature == 0:
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)  # [B, 1]
            else:
                probs = F.softmax(logits / temperature, dim=-1)        # [B, V]
                next_tok = torch.multinomial(probs, num_samples=1)     # [B, 1]

            out = torch.cat([out, next_tok], dim=1)                     # [B, T+1]
        return out

        
        
        


