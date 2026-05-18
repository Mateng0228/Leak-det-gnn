# python -u data_gen/normal_generation.py \
#   --config configs/sim_LTA.yaml \
#   --output_root data/simulate/L-TOWN-A/normal/dataset_v1 \
#   --n_windows 200

# python -u src/data_gen/leak_generation.py \
#   --config configs/sim_LTA.yaml \
#   --output_root data/simulate/L-TOWN-A/leakage/single_sc36_v2 \
#   --seed 101 \
#   --abrupt_per_pipe 36 \
#   --pre_list 12h --post_list 24h \
#   --groups_per_shard 5000 \
#   --num_workers 28

# python -u src/data_gen/multi_leak_generation.py \
#   --config configs/sim_LTA.yaml \
#   --output_root data/simulate/L-TOWN-A/leakage/multi_k2_cov12_rep12 \
#   --seed 42 \
#   --n_leaks 2 \
#   --train_coverage 12 --train_rep 12 \
#   --val_seen_coverage 2 --val_unseen_coverage 2 --val_seen_rep 2 --val_unseen_rep 2 \
#   --test_seen_coverage 2 --test_unseen_coverage 2 --test_seen_rep 2 --test_unseen_rep 2 \
#   --groups_per_shard 5000 \
#   --pre_list 6h --post_list 24h \
#   --near_hops_max 4 --mid_hops_max 7 \
#   --num_workers 16


# python -u models/train_predictor.py \
#   --normal_root data/simulate/L-TOWN-A/normal/dataset_v1 \
#   --out_dir results/L-TOWN-A \
#   --arch tcn \
#   --epochs 8 \
#   --steps_per_epoch 100000 \
#   --val_steps 8000 \
#   --test_steps 8000


# python -u scripts/train_detector.py \
# 	--data_root data/simulate/L-TOWN-A/leakage/single_sc36 \
# 	--predictor_ckpt results/L-TOWN-A/predictor_v1.ckpt \
# 	--inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
#   --train_scene_count 24 --val_scene_count 6 --test_scene_count 6 --train_samples_per_scene 30 \
# 	--residual_sources oracle \
#   --eval_stride 16 --test_stride 8 \
#   --epochs 10 --log_every 500

python -u scripts/train_detector.py \
  --data_root data/simulate/L-TOWN-A/leakage/single_sc36 \
  --predictor_ckpt results/L-TOWN-A/predictor_v1.ckpt \
  --inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
  --residual_sources oracle \
  --train_scene_count 24 --val_scene_count 6 --test_scene_count 6 --leak_samples_per_scene 30 --noleak_samples_per_scene 15 \
  --severity_scale 32.0 \
  --det_weight 1.0 --loc_weight 1.0 --severity_weight 1.0 \
  --eval_stride 8 --test_stride 8 \
  --select_metric severity_mae_m3h \
  --epochs 10 --seed 42 --log_every 500

python -u scripts/train_detector.py \
  --data_root data/simulate/L-TOWN-A/leakage/single_sc36 \
  --predictor_ckpt results/L-TOWN-A/predictor_v1.ckpt \
  --inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
  --residual_sources oracle \
  --train_scene_count 24 --val_scene_count 6 --test_scene_count 6 --leak_samples_per_scene 30 --noleak_samples_per_scene 15 \
  --severity_scale 32.0 \
  --det_weight 1.0 --loc_weight 1.0 --severity_weight 2.0 \
  --eval_stride 8 --test_stride 8 \
  --epochs 10 --seed 42 --log_every 500