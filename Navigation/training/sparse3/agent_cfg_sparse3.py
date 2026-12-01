"""RSL-RL PPO configuration of the sparse 3D-LiDAR navigation policy with 3 columns (3 x 10 range image, 30 rays;
spatial-resolution study, NAV22). Copy of Navigation/training/sparse/agent_cfg_sparse.py: identical PPO hyper-parameters,
rollout length, heads and distribution; only the encoder (Sparse3RangeEncoder, input (1, 10, 3), flatten 576) differs.
"""
from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class Sparse3LidarCNNModelCfg(RslRlMLPModelCfg):
    """Model config of Sparse3LidarCNNModel (the encoder is defined in code; no cnn_cfg)."""
    class_name: str = "Navigation.training.sparse3.lidar_cnn_sparse3:Sparse3LidarCNNModel"
    projection_dim: int = 128
    projection_activation: str = "relu"
    cnn_activation: str = "relu"


@configclass
class NavSparse3CNNPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 32
    max_iterations = 1500
    save_interval = 100
    experiment_name = "stnav_tb4_sectioned_lidar3d_sparse3"
    obs_groups = {"actor": ["lidar", "policy"], "critic": ["lidar", "policy"]}
    clip_actions = 1.0
    actor = Sparse3LidarCNNModelCfg(hidden_dims=[256, 128], activation="elu", obs_normalization=True,
                                   distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0))
    critic = Sparse3LidarCNNModelCfg(hidden_dims=[256, 128], activation="elu", obs_normalization=True)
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
