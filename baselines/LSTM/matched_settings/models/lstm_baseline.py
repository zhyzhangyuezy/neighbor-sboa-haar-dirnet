import torch
from torch import nn

FEATURES=tuple([f'HI{i}' for i in range(1,11)]+['SOH'])


class StandardLSTM(nn.Module):
    """Unidirectional LSTM -> last time step -> Linear -> standardized SOH change.

    No decomposition, attention or extra difference branch. An external deterministic
    reconstruction adds the predicted change to latest measured SOH. Each window
    starts with torch.nn.LSTM's default zero hidden/cell states.
    """
    def __init__(self,config):
        super().__init__()
        self.lstm=nn.LSTM(input_size=11,hidden_size=config['hidden'],num_layers=config['layers'],
            batch_first=True,bidirectional=False,
            dropout=config['dropout'] if config['layers']>1 else 0.)
        self.output=nn.Linear(config['hidden'],1)
        # Generic gate initialization; no battery/target identity initialization.
        for name,param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                for gate in param.chunk(4,0):nn.init.xavier_uniform_(gate)
            elif 'weight_hh' in name:
                for gate in param.chunk(4,0):nn.init.orthogonal_(gate)
            else:
                nn.init.zeros_(param)
                if 'bias_ih' in name:
                    with torch.no_grad():param[config['hidden']:2*config['hidden']].fill_(1.)
        nn.init.xavier_uniform_(self.output.weight);nn.init.zeros_(self.output.bias)

    def forward(self,x):
        sequence,_=self.lstm(x)
        return self.output(sequence[:,-1,:]).squeeze(-1)
