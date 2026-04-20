# python -u data_gen/normal_generation.py \
#   --config configs/sim_LTA.yaml \
#   --output_root data/simulate/L-TOWN-A/normal/dataset_v1 \
#   --n_windows 200

# python -u data_gen/leak_generation.py \
#   --config configs/sim_LTA.yaml \
#   --output_root data/simulate/L-TOWN-A/leakage/dataset_sc48 \
#   --seed 102 \
#   --pipe_sample_ratio 1 --abrupt_per_pipe 48 \
#   --pre_list 6h --post_list 24h \
#   --tier_mode balanced --num_workers 16

# python -u src/data_gen/multi_leak_generation.py \
#   --config configs/sim_LTA.yaml \
#   --output_root data/simulate/L-TOWN-A/leakage/multi_k3_cov3_rep3 \
#   --n_leaks 3 \
#   --near_hops_max 4 --mid_hops_max 7 \
#   --train_coverage 3 --train_rep 3 \
#   --val_seen_coverage 1 --val_unseen_coverage 1 \
#   --test_seen_coverage 1 --test_unseen_coverage 1 \
#   --pre_list 6h --post_list 24h \
#   --seed 42 --num_workers 8


# python -u models/train_predictor.py \
#   --normal_root data/simulate/L-TOWN-A/normal/dataset_v1 \
#   --out_dir results/L-TOWN-A \
#   --arch tcn \
#   --epochs 8 \
#   --steps_per_epoch 100000 \
#   --val_steps 8000 \
#   --test_steps 8000


# python -u -m models.train_detector \
#   --leak_root data/simulate/L-TOWN-A/leakage/dataset(old) \
#   --inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
#   --predictor_ckpt results/L-TOWN-A/predictor_v1.ckpt \
#   --out_dir results/L-TOWN-A \
#   --epochs 10 \
#   --steps_per_epoch 100000 \
#   --batch_size 256 \
#   --dt_input_mode residual \
#   --seed 432 --quiet


# python -u scripts/train_detector_v2.py \
# 	--data_root data/simulate/L-TOWN-A/leakage/dataset_sc48 \
# 	--predictor_ckpt results/L-TOWN-A/predictor_v1.ckpt \
# 	--inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
# 	--residual_sources oracle \
#   --train_scene_count 12 --val_scene_count 6 --test_scene_count 6 \
#   --epochs 15 --train_scenes_per_pipe 0 --train_samples_per_scene 60 \
#   --eval_stride 16 --test_stride 8 \
#   --quiet --dt_version v2


python -u scripts/train_detector_v2.py \
	--single_root data/simulate/L-TOWN-A/leakage/single_sc48 \
  --double_root data/simulate/L-TOWN-A/leakage/multi_k2_cov12_rep3 \
  --triple_root data/simulate/L-TOWN-A/leakage/multi_k3_cov3_rep3 \
  --mix_weights 7 3 1 \
	--predictor_ckpt results/L-TOWN-A/predictor_v1.ckpt \
	--inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
	--residual_sources oracle \
  --train_scene_count 12 --val_scene_count 6 --test_scene_count 6 --train_samples_per_scene 60 \
  --eval_stride 16 --test_stride 8 \
  --pipe_loss_type bce \
  --epochs 10 --log_every 400