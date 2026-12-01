"""RSL-RL PPO configuration of the sparse 3D-LiDAR navigation policy with 2 columns (2 x 10 range image, 20 rays;
spatial-resolution study, NAV24). Copy of Navigation/training/sparse/agent_cfg_sparse.py: identical PPO hyper-parameters,
rollout length, heads and distribution; only the encoder (Sparse2RangeEncoder, input (1, 10, 2), flatten 384) differs.
"""
from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class Sparse2LidarCNNModelCfg(RslRlMLPModelCfg):
    """Model config of Sparse2LidarCNNModel (the encoder is defined in code; no cnn_cfg)."""
    class_name: str = "Navigation.training.sparse2.lidar_cnn_sparse2:Sparse2LidarCNNModel"
    projection_dim: int = 128
    projection_activation: str = "relu"
    cnn_activation: str = "relu"


@configclass
class NavSparse2CNNPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 32
    max_iterations = 1500
    save_interval = 100
    experiment_name = "stnav_tb4_sectioned_lidar3d_sparse2"
    obs_groups = {"actor": ["lidar", "policy"], "critic": ["lidar", "policy"]}
    clip_actions = 1.0
    actor = Sparse2LidarCNNModelCfg(hidden_dims=[256, 128], activation="elu", obs_normalization=True,
                                   distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0))
    critic = Sparse2LidarCNNModelCfg(hidden_dims=[256, 128], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        share_cnn_encoders=False,
    )
