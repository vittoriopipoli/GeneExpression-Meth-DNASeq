import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionPooling1D(nn.Module):
    """Pooling operation with optional weights."""

    def __init__(self, pool_size=2, per_channel=True, w_init_scale=2.0, name='attention_pooling', channel_last=True):
        """
        Softmax pooling.

        Args:
            pool_size: Pooling size, same as in Max/AvgPooling.
            per_channel: If True, the logits/softmax weights will be computed for
                each channel separately. If False, same weights will be used across all channels.
            w_init_scale: When 0.0 is equivalent to avg pooling, and when
                ~2.0 and `per_channel=False` it's equivalent to max pooling.
            name: Module name.
        """
        super().__init__()
        self.pool_size = pool_size
        self.per_channel = per_channel
        self.w_init_scale = w_init_scale
        self.name = name
        self.logit_linear = None
        self.channel_last = channel_last

    def forward(self, inputs):
        if self.logit_linear is None:
            if self.channel_last:
                num_features = inputs.shape[-1]
            else:
                num_features = inputs.shape[-2]
            output_size = num_features if self.per_channel else 1
            self.logit_linear = nn.Linear(num_features, output_size, bias=False)
            # Initialize weights to identity scaled by w_init_scale
            nn.init.eye_(self.logit_linear.weight)
            self.logit_linear.weight.data *= self.w_init_scale

        if not self.channel_last:
            inputs = inputs.permute(0,2,1)

        batch_size, length, num_features = inputs.shape
        inputs = inputs.view(batch_size, length // self.pool_size, self.pool_size, num_features)
        
        # Apply the linear transformation
        logits = self.logit_linear(inputs)
        weights = F.softmax(logits, dim=-2)
        
        # Weighted sum of inputs
        output =  torch.sum(inputs * weights, dim=-2)

        if not self.channel_last:
            output = output.permute(0,2,1) 
                   
        return output


