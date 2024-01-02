import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

#class ResidualBlock(nn.Module):
#    def __init__(self, channels, kernel_size, l2_reg):
#        super(ResidualBlock, self).__init__()
#        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding='same', bias=False)
#        self.bn1 = nn.BatchNorm1d(channels)
#        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding='same', bias=False)
#        self.bn2 = nn.BatchNorm1d(channels)
#        self.relu = nn.ReLU(inplace=True)
#
#        self.l2_reg = l2_reg
#
#    def forward(self, x):
#        residual = x
#        out = self.conv1(x)
#        out = self.bn1(out)
#        out = self.relu(out)
#        out = self.conv2(out)
#        out = self.bn2(out)
#        out += residual
#        out = self.relu(out)
#        return out

#class MLP_FModel(nn.Module):
#    def __init__(self, state_size, action_size, device='cpu'):
#        super(MLP_FModel, self).__init__()
#        self.conv = nn.Conv1d(2, 128, 3, padding='same', bias=False)
#        self.bn = nn.BatchNorm1d(128)
#        self.relu = nn.ReLU(inplace=True)
#        self.res_blocks = nn.Sequential(*[ResidualBlock(128, 3, 1e-4) for _ in range(2)])
#
#        # Policy head
#        self.policy_conv = nn.Conv1d(128, 2, 1, bias=False)
#        self.policy_bn = nn.BatchNorm1d(2)
#        self.policy_fc = nn.Linear(28, action_size)  # Assuming the flattened size is 28
#
#        # Value head
#        self.value_conv = nn.Conv1d(128, 1, 1, bias=False)
#        self.value_bn = nn.BatchNorm1d(1)
#        self.value_fc1 = nn.Linear(14, 256)  # Assuming the flattened size is 14
#        self.value_fc2 = nn.Linear(256, 1)
#
#    def forward(self, x):
#        if isinstance(x, list):
#            x = torch.tensor(x, dtype=torch.float32, device=self.device)
#        elif isinstance(x, np.ndarray):
#            x = torch.tensor(x, dtype=torch.float32, device=self.device)
#        elif not isinstance(x, torch.Tensor):
#            raise TypeError("Input must be a list, numpy array, or torch tensor")
#        x = self.conv(x)
#        x = self.bn(x)
#        x = self.relu(x)
#        x = self.res_blocks(x)
#
#        # Policy head
#        policy = self.policy_conv(x)
#        policy = self.policy_bn(policy)
#        policy = self.relu(policy)
#        policy = policy.view(policy.size(0), -1)  # Flatten
#        policy = self.policy_fc(policy)
#        policy = F.softmax(policy, dim=1)
#
#        # Value head
#        value = self.value_conv(x)
#        value = self.value_bn(value)
#        value = self.relu(value)
#        value = value.view(value.size(0), -1)  # Flatten
#        value = self.value_fc1(value)
#        value = self.relu(value)
#        value = self.value_fc2(value)
#        value = torch.tanh(value)
#
#        return policy, value

# F accoring to MuZero paper
class MLP_FModel(nn.Module):
    def __init__(self, state_size, action_size, dropout_rate=0.1):
        super(MLP_FModel, self).__init__()
        self.fc1 = nn.Linear(state_size, 96)
        self.dropout1 = nn.Dropout(p=dropout_rate)
        self.fc2 = nn.Linear(96, 64)
        self.dropout2 = nn.Dropout(p=dropout_rate)
        self.fc3 = nn.Linear(64, 32)
        self.dropout3 = nn.Dropout(p=dropout_rate)

        # batch norm layers
        self.bn1 = nn.BatchNorm1d(96)
        self.bn2 = nn.BatchNorm1d(64)
        self.bn3 = nn.BatchNorm1d(32)

        # define a policy head
        self.policy_head = nn.Linear(32, action_size)

        # define a value head
        self.value_head = nn.Linear(32, 1)

    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be a list, numpy array, or torch tensor")

        # batch normalization
        x = F.relu(self.bn1(self.fc1(x)))
        x = self.dropout1(x)
        x = F.relu(self.bn2(self.fc2(x)))
        x = self.dropout2(x)
        x = F.relu(self.bn3(self.fc3(x)))
        x = self.dropout3(x)
        
        #x = F.relu(self.fc1(x))
        #x = self.dropout1(x)
        #x = F.relu(self.fc2(x))
        #x = self.dropout2(x)
        #x = F.relu(self.fc3(x))
        #x = self.dropout3(x)

        # policy head
        action_logits = self.policy_head(x)
        #print("Shape of action_logits:", action_logits.shape)
        action_probs = F.softmax(action_logits, dim=1)

        #action_probs = F.softmax(action_logits, dim=0)

        # value head with sigmoid activation
        state_value = torch.sigmoid(self.value_head(x))

        return action_probs, state_value
