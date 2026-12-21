from torch import nn
from torch.nn import functional as F


class CausalConv(nn.Module):
    """Explicit left padding. No future samples and no batch/time normalization."""
    def __init__(self,cin,cout,kernel):
        super().__init__()
        self.padding=kernel-1
        self.conv=nn.Conv1d(cin,cout,kernel)
    def forward(self,x):return self.conv(F.pad(x,(self.padding,0)))


class PlainCNN(nn.Module):
    """Stacked causal Conv1d followed by a linear change predictor."""
    def __init__(self,config):
        super().__init__();width=config['hidden']
        self.cnn=nn.Sequential(*[
            nn.Sequential(CausalConv(11 if i==0 else width,width,config['kernel']),
                          nn.ReLU(),nn.Dropout(config['dropout']))
            for i in range(config['cnn_layers'])
        ])
        self.token_norm=nn.LayerNorm(width)
        self.output=nn.Linear(width,1)
        for name,param in self.named_parameters():
            if param.ndim>1:nn.init.xavier_uniform_(param)
            elif name.endswith('bias'):nn.init.zeros_(param)

    def encode(self,x):
        return self.token_norm(self.cnn(x.transpose(1,2)).transpose(1,2))
    def forward(self,x):return self.output(self.encode(x)[:,-1]).squeeze(-1)
