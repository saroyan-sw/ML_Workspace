import torch
import torch.nn as nn
from ML.blocks.RowLSTM import RowLSTM
from ML.blocks.ColumnLSTM import ColumnLSTM
from torch.nn import LSTM, Flatten, Linear 

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1_1 = RowLSTM(image_width=50,
                                image_channels=3,
                                hidden_size=10,
                                num_layers=1,
                                dropout=0.5)
        
        self.layer1_2 = ColumnLSTM(image_height=80,
                                image_channels=3,
                                hidden_size=10,
                                num_layers=1,
                                dropout=0.5)
        
        self.flatten = Flatten(1)
        self.fc_1 = Linear(80, 3)
        self.fc_2 = Linear(50, 3)
        self.dropout = nn.Dropout1d(0.5)
        self.avgpool1_1 = nn.AdaptiveAvgPool1d(1)
        self.avgpool1_2 = nn.AdaptiveAvgPool1d(1)
        self.fc = Linear(6, 3)

    def forward(self, x):
        x_1 = self.layer1_1(x)
        x_2 = self.layer1_2(x)
        x_1 = self.avgpool1_1(x_1)
        x_2 = self.avgpool1_2(x_2)
        # print(x_1.shape, x_2.shape)
        x_1 = self.flatten(x_1)
        x_2 = self.flatten(x_2)
        x_1 = self.dropout(x_1)
        x_2 = self.dropout(x_2)
        x_1 = self.fc_1(x_1)
        x_2 = self.fc_2(x_2)
        x = torch.concatenate([x_1, x_2], dim=1)
        x = self.fc(x)
        return x

# # Usage Example 
# model = Model()
# image = torch.randn((8, 3, 80, 50))
# output = model(image)
# from ML.utils.count_parameters import count_parameters
# count_parameters(model, True)
# print(output)
# print(output.shape)
# # print(str(model))