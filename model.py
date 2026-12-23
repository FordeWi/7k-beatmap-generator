import torch
import torch.nn as nn

class CRNN_AutoMapper(nn.Module):
    def __init__(self, num_lanes=7, num_classes=3):
        super(CRNN_AutoMapper, self).__init__()
        self.num_lanes = num_lanes
        self.num_classes = num_classes
        
        self.cnn = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3, padding=1), 
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2)), 
            
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2)), 
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(1, 2)), 
        )
        
        cnn_out_size = 640
        
        # --- STYLE CONDITIONING UPGRADE ---
        difficulty_size = 3 # OD, Density, and Variance!
        
        lstm_input_size = cnn_out_size + difficulty_size
        
        self.lstm = nn.LSTM(
            input_size=lstm_input_size, 
            hidden_size=256, 
            num_layers=2, 
            batch_first=True, 
            bidirectional=True,
            dropout=0.5
        )
        
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(512, self.num_lanes * self.num_classes)

    def forward(self, x, d):
        batch_size, channels, time_steps, freqs = x.size()
        
        c_out = self.cnn(x) 
        c_out = c_out.permute(0, 2, 1, 3).contiguous()
        c_out = c_out.view(batch_size, time_steps, -1) 
        
        d_expanded = d.unsqueeze(1).expand(-1, time_steps, -1)
        
        lstm_in = torch.cat((c_out, d_expanded), dim=2)
        lstm_out, _ = self.lstm(lstm_in) 
        lstm_out = self.dropout(lstm_out)
        out = self.fc(lstm_out) 
        
        out = out.view(batch_size, time_steps, self.num_lanes, self.num_classes)
        return out