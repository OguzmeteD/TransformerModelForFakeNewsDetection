import singleattention
import torch.nn as nn
class MLPsublayer(nn.Module):
    def __init__(self,embed_dim ):
        super().__init__()
        self.embed_dim=embed_dim
        #attention_block
        self.layerNormAttention=nn.LayerNorm(self.embed_dim)
        self.attention=singleattention.OneAttentionHead(self.embed_dim)

        #Mlpblock
        self.mlplayernorm=nn.LayerNorm(self.embed_dim)
        self.linearw1=nn.Linear(self.embed_dim,embed_dim*4)
        self.gelu=nn.GELU()
        self.linearw2=nn.Linear(self.embed_dim*4,self.embed_dim)
    def forward(self,x):
        x=x+self.attention(self.layerNormAttention(x))
        y=x+self.linearw2(self.gelu(self.linearw1(self.mlplayernorm(x))))
        return y

    
