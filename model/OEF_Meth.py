import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from .layers.PositionalEncoding import PositionalEncoding
from .layers.TransformerBlock import TransformerBlock, TransformerBlockTFP
from .layers.ConcatCLS import ConcatCLS
from .layers.BERTPooler import BERTPooler
from .layers.GlobalAveragePooling1D import GlobalAveragePooling1D
from .layers.LearnedBatchNorm import LearnedEpsBatchNorm1d,EpsBatchNorm1d
from .layers.AttentionPooling import AttentionPooling1D
from pytorch_model_summary import summary
import wandb
# import logging

def initialize_weights(*models):
    for model in models:
        for module in model.modules():
            if isinstance(module, nn.Embedding):
                init_range=0.05
                init.uniform_(module.weight.data, -init_range, init_range)
            if isinstance(module, nn.Conv1d):
                init.xavier_normal_(module.weight) # xavier_uniform_
                if module.bias is not None:
                    init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    init.constant_(module.bias, 0) 


class OEF_Meth(nn.Module):
    def __init__(self, mlp_neurons=128, output_neurons=1, dropout_rate=0.1,
                    halflife=False, features_meth = True):
        super(OEF_Meth, self).__init__()
        
        self.halflife = halflife
        self.features_meth = features_meth
        
        
        if self.halflife:
            self.num_halflife_features = 8
        else:
            self.num_halflife_features = 0

        if self.features_meth:
            self.num_features_meth = 5
        else:
            self.num_features_meth = 0
                
        
        self.fc_layers = nn.Sequential(
            nn.Linear(self.num_halflife_features+self.num_features_meth, mlp_neurons),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(mlp_neurons, mlp_neurons),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(mlp_neurons, output_neurons),
        )

        # Initialize parameters
        initialize_weights(self) 
        print(summary(self, {'halflife':(torch.randn(16, 8)),
                              "features_meth":(torch.randn(16, 5))}))

    def forward(self, data):        

        features = []
        if self.halflife:
            halflife = data["halflife"]
            features.append(halflife)

        if self.features_meth:
            features_meth = data["features_meth"]
            features.append(features_meth)

        if len(features) == 0:
            raise ValueError("No input features provided to the model.")
        x = torch.cat(features, dim=1)

        x = self.fc_layers(x)           # N, 1
        return x

if __name__=="__main__":
    seq_len = 2**4
    model = OEF_Meth(seq_len=seq_len,expand_dim=4, mlp_neurons=256, max_pool=2)

    # input = torch.randint(0, 5, (2, seq_len))
    # output = model(input)
    # print(output)

