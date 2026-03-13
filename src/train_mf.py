import numpy as np

class FeatureAugmentedMF:
    def __init__(self, n_factors=20, n_features=118, lr=0.01, reg=0.02, n_epochs=15):
        self.n_factors = n_factors
        self.n_features = n_features
        self.lr = lr
        self.reg = reg
        self.n_epochs = n_epochs

    def fit(self, train_data_array, item_features, item_map, user_map, global_mean):
        n_users, n_items = len(user_map), len(item_map)
        np.random.seed(42)
        
        self.P = np.random.normal(0, 0.1, (n_users, self.n_factors))
        self.Q = np.random.normal(0, 0.1, (n_items, self.n_factors))
        self.b_u, self.b_i = np.zeros(n_users), np.zeros(n_items)
        self.theta = np.zeros(self.n_features)
        
        for epoch in range(self.n_epochs):
            for u, i, r, f_i in train_data_array:
                pred = global_mean + self.b_u[u] + self.b_i[i] + self.P[u].dot(self.Q[i]) + np.dot(self.theta, f_i)
                err = r - pred
                
                self.b_u[u] += self.lr * (err - self.reg * self.b_u[u])
                self.b_i[i] += self.lr * (err - self.reg * self.b_i[i])
                
                p_u_temp = self.P[u].copy()
                self.P[u] += self.lr * (err * self.Q[i] - self.reg * self.P[u])
                self.Q[i] += self.lr * (err * p_u_temp - self.reg * self.Q[i])
                self.theta += self.lr * (err * f_i - self.reg * self.theta)