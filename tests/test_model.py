import numpy as np
from src.train_mf import FeatureAugmentedMF

def test_mf_initialization():
    """Unit test to ensure model weights are initialized to correct shapes."""
    model = FeatureAugmentedMF(n_factors=10, n_features=50)
    
    dummy_train = [[0, 0, 4.0, np.zeros(50)]]
    item_map = {0: 0}
    user_map = {0: 0}
    
    model.fit(dummy_train, np.zeros((1, 50)), item_map, user_map, global_mean=3.5)
    
    assert model.P.shape == (1, 10), "User latent matrix shape mismatch"
    assert model.Q.shape == (1, 10), "Item latent matrix shape mismatch"
    assert model.theta.shape == (50,), "Feature weight vector shape mismatch"