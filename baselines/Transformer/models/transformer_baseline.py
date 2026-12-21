import numpy as np
import torch
from torch import nn


class StandardTransformer(nn.Module):
    """Official TransformerEncoder with causal mask, sinusoidal positions, last-token head.

    Inputs [B,L,11] include historical SOH but never the target row.
    Configurable pre/post-norm; no final encoder LayerNorm; no BatchNorm, no decomposition or latest-SOH output skip.
    No decoder is needed for a single scalar forecast from observed history.
    """
    def __init__(self,config):
        super().__init__()
        width=config['hidden']
        self.embedding=nn.Linear(11,width)
        position=torch.arange(64,dtype=torch.float32).unsqueeze(1)
        frequency=torch.exp(torch.arange(0,width,2,dtype=torch.float32)*(-np.log(10000.)/width))
        pe=torch.zeros(64,width)
        pe[:,0::2]=torch.sin(position*frequency);pe[:,1::2]=torch.cos(position*frequency)
        self.register_buffer('position_encoding',pe.unsqueeze(0))
        self.position_dropout=nn.Dropout(config['dropout'])
        layer=nn.TransformerEncoderLayer(d_model=width,nhead=config['heads'],
            dim_feedforward=config['ff_dim'],dropout=config['dropout'],
            activation='relu',batch_first=True,norm_first=config['norm_first'])
        self.encoder=nn.TransformerEncoder(layer,num_layers=config['layers'],enable_nested_tensor=False)
        self.output=nn.Linear(width,1)
        # Avoid identical cloned encoder layer initializations. Every matrix gets
        # independent Xavier values; biases zero; LayerNorm scale remains one.
        for name,param in self.named_parameters():
            if param.ndim>1:nn.init.xavier_uniform_(param)
            elif name.endswith('bias'):nn.init.zeros_(param)

    def encode(self,x):
        length=x.shape[1]
        h=self.position_dropout(self.embedding(x)+self.position_encoding[:,:length,:])
        mask=torch.triu(torch.ones(length,length,device=x.device,dtype=torch.bool),diagonal=1)
        return self.encoder(h,mask=mask,is_causal=True)

    def forward(self,x):
        return self.output(self.encode(x)[:,-1,:]).squeeze(-1)
