# Local evaluation config (mirrors Fine_tune/configs/train/evaluate.py with local paths)
# Usage:
#   python Fine_tune/eval/evaluate_checkpoints.py \
#       --config Fine_tune/configs/train/evaluate_local.py \
#       --specific_checkpoint f:/project_2026/best_ema.pt \
#       --validation_data_dir f:/project_2026/sunspot-with-sora/dataset/validation \
#       --results_dir f:/project_2026/evaluation_results --batch_size 1
dataset = dict(
    type="SunObservationDataset",
    transform_name="center",
    time_series_dir="dataset_report_v2/validation/figure/360p/L16-S8/",
    brightness_dir="dataset_report_v2/validation/brightness/L16-S8/",
)
bucket_config = {
    "360p": {
        16: (1.0, 3),
    },
}
grad_checkpoint = True

batch_size = 1

# Acceleration settings
num_workers = 0
num_bucket_build_workers = 1
dtype = "bf16"
plugin = "zero1"

# Model settings
model = dict(
    type="Sunspot_STDiT3-XL/2",
    from_pretrained="f:/project_2026/ema.pt",
    qk_norm=True,
    enable_flash_attn=True,
    enable_layernorm_kernel=False,
    ignore_mismatched_sizes=True,
    kernel_size=(8, 8, -1),  # H W T
    use_spatial_rope=True,
    training=False,
)
vae = dict(
    type="OpenSoraVAE_V1_3",
    from_pretrained="f:/project_2026/saved-model/OpenSora-VAE-v1.3",
    z_channels=16,
    micro_batch_size=1,
    micro_batch_size_2d=1,
    micro_frame_size=1,
    use_tiled_conv3d=False,
    tile_size=2,
    normalization="video",
    temporal_overlap=False,
    force_huggingface=True,
)
text_encoder = dict(
    type="fourier",
    from_pretrained=None,
    model_max_length=64,
    mapping_size=256,
    shardformer=True,
)
scheduler = dict(
    type="rflow",
    sample_method="logit-normal",
    use_timestep_transform=True,
)

seed = 42
outputs = "outputs"
wandb = False
