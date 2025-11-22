import torch

class OneAttentionHead(torch.nn.Module):
  def __init__(self,embed_dim):
    super().__init__()

    
    self.key   = torch.nn.Linear(embed_dim,embed_dim,bias=False)
    self.query = torch.nn.Linear(embed_dim,embed_dim,bias=False)
    self.value = torch.nn.Linear(embed_dim,embed_dim,bias=False)
    self.W0    = torch.nn.Linear(embed_dim,embed_dim,bias=False)

  def forward(self,x):

   
    k = self.key(x)
    q = self.query(x)
    v = self.value(x)
    y = torch.nn.functional.scaled_dot_product_attention(q,k,v,is_causal=True)
    y = self.W0(y) 

    return y
