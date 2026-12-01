"""RSL-RL PPO configuration of the sparse 3D-LiDAR navigation policy (5 x 10 range image, 50 rays).

Actor and critic (separate encoders): range image (1, 10, 5) -> SparseRangeEncoder (3 convolutions, flatten 960,
Linear 128, ReLU; Navigation/training/sparse/lidar_cnn_sparse.py), concatenated with the 7 navigation features
(empirically normalized) -> MLP 256, 128 (ELU). Gaussian policy over (v, w) in [-1, 1]^2 (clipped; scaled by v_max /
w_max in the env). PPO hyper-parameters, rollout length and iteration budget: as the existing 3D CNN agent
(st_nav.tasks.nav2d.agents.rsl_rl_ppo_cnn_cfg.CorridorNavCNNPPORunnerCfg), copied here so that this experiment does not
depend on it. Only the image encoder differs.
"""
from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class SparseLidarCNNModelCfg(RslRlMLPModelCfg):
    """Model config of SparseLidarCNNModel (the encoder is defined in code; no cnn_cfg)."""
    class_name: str = "Navigation.training.sparse.lidar_cnn_sparse:SparseLidarCNNModel"
    projection_dim: int = 128
    projection_activation: str = "relu"
    cnn_activation: str = "relu"


@configclass
class NavSparseCNNPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 32
    max_iterations = 1500
    save_interval = 100
    experiment_name = "stnav_tb4_sectioned_lidar3d_sparse"
    obs_groups = {"actor": ["lidar", "policy"], "critic": ["lidar", "policy"]}
    clip_actions = 1.0
    actor = SparseLidarCNNModelCfg(hidden_dims=[256, 128], activation="elu", obs_normalization=True,
                                   distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0))
    critic = SparseLidarCNNModelCfg(hidden_dims=[256, 128], activation="elu", obs_normalization=True)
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
