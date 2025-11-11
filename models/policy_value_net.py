# models/policy_value_net.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class PolicyValueNet(nn.Module):
    """
    Simple MLP policy-value network.
    Input: state vector length 7
    Outputs: log-probs over actions and scalar value in [-1,1]
    """
    def __init__(self, state_dim=7, action_dim=5):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.policy = nn.Linear(64, action_dim)
        self.value = nn.Linear(64, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        logp = F.log_softmax(self.policy(x), dim=1)
        v = torch.tanh(self.value(x)).squeeze(1)
        return logp, v

