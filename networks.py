import torch
import torch.nn as nn
import torch.nn.functional as F


class PolicyNet(nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(PolicyNet, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)

        self.fc_mean = nn.Linear(hidden_dim, action_dim)

        # 多元高斯分布，要求协方差矩阵PositiveDefinite()
        # 所以fc_cov还不能随便生成nxn个数字
        # 对于我们这个2-dim的action space，实际上可以假设是个对称正定矩阵
        # 这里采用Cholesky分解，我只需要fc_cov输出3个值即可
        self.action_dim = action_dim
        self.cholesky_dim = action_dim * (action_dim + 1) // 2
        self.fc_cov_chol = nn.Linear(hidden_dim, self.cholesky_dim)
        # self.fc_cov_ind = nn.Linear(hidden_dim, self.action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))

        mean = F.tanh(self.fc_mean(x))

        # 由chol构建cov
        # 为保证正定性，对L的对角线做softplus操作
        chol = F.softplus(self.fc_cov_chol(x)) + 1e-6
        L = torch.zeros(
            *chol.shape[:-1],
            self.action_dim,
            self.action_dim,
            dtype=chol.dtype,
            device=chol.device
        )
        L_xy_idx = torch.tril_indices(
            self.action_dim, self.action_dim, device=chol.device
        )
        L[..., L_xy_idx[0], L_xy_idx[1]] = chol

        # 计算最后的协方差矩阵
        cov = L @ L.transpose(-1, -2)

        # # 改成独立多元高斯分布
        # cov_ind = F.softplus(self.fc_cov_ind(x)) + 1e-6
        return mean, cov


# PPO使用的是价值函数V，而非动作价值函数Q
class ValueNet(nn.Module):
    def __init__(self, state_dim, hidden_dim):
        super(ValueNet, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
