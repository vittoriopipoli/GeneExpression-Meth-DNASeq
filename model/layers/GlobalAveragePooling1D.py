import torch
import torch.nn as nn

class GlobalAveragePooling1D(nn.Module):
    def __init__(self):
        super(GlobalAveragePooling1D, self).__init__()

    def forward(self, x):
        # x has shape (batch_size, seq_len, d_model)
        return torch.mean(x, dim=1)  # Perform mean across seq_len (dim=1)