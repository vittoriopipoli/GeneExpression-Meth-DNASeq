import torch
import torch.nn as nn
import torch.nn.init as init
from pytorch_model_summary import summary
import torch.nn.functional as F
# import logging


class Xpresso(nn.Module):
    def __init__(self, seq_len=10500, in_channels=4, batch_size=None, features_meth=True, last_hidden=2):
        super(Xpresso, self).__init__()
        self.seq_len = seq_len
        self.in_channels = in_channels
        
        #add methylation
        self.features_meth = features_meth

        if self.features_meth:
            self.num_features_meth = 5
        else:
            self.num_features_meth = 0

        
        self.conv_layers = nn.Sequential(
            nn.Conv1d(in_channels=self.in_channels, out_channels=128, kernel_size=6, stride=1, padding="same"),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=30, stride=None),
            nn.Conv1d(in_channels=128, out_channels=32, kernel_size=9, stride=1, padding="same"), 
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=10, stride=None)
        )
        final_sequence_length = seq_len // 300
        
        self.fc_layers = nn.Sequential(
            nn.Linear(32 * final_sequence_length + self.num_features_meth, 64),
            nn.ReLU(),
            nn.Dropout(0.00099),
            nn.Linear(64, last_hidden),
            nn.ReLU(),
            nn.Dropout(0.01546),
            nn.Linear(last_hidden, 1)
        ) 

        for layer in self.conv_layers:
            if isinstance(layer, nn.Conv1d):
                init.xavier_normal_(layer.weight)
                if layer.bias is not None:
                    init.constant_(layer.bias, 0)

        for layer in self.fc_layers:
            if isinstance(layer, nn.Linear):
                init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    init.constant_(layer.bias, 0)   

        # summary(self, (torch.randint(0, 4, (1, seq_len)))) 

    def forward(self, data):

        x = data["sequence"]
        x = F.one_hot(x.long(), num_classes=5)
        x = x[:, :, :-1].float()
        x = torch.permute(x, (0, 2, 1))
        
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1) 

        
        if self.features_meth:
            features_meth = data["features_meth"]
            x = torch.cat((x, features_meth), 1)

        
        x = self.fc_layers(x)
        return x



if __name__=="__main__":
    seq_len = 10500
    model = Xpresso(seq_len)
    seq = torch.randint(0, 4, (1, seq_len))
    # seq[0, -1] = 4
    # print(seq, seq.size())
    # one_hot = F.one_hot(seq, num_classes=5)
    # one_hot = one_hot[:, :, :-1].float()
    # print(one_hot, one_hot.size())
    output = model(seq)
    print(output)

