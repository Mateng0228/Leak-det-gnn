# python -u data_gen/normal_generation.py \
#   --config configs/sim_LTA.yaml \
#   --output_root data/simulate/L-TOWN-A/normal/dataset_v1 \
#   --n_windows 200

# python -u src/data_gen/leak_generation.py \
#   --config configs/sim_LTA.yaml \
#   --output_root data/simulate/L-TOWN-A/leakage/single_sc36 \
#   --seed 42 \
#   --abrupt_per_pipe 36 \
#   --pre_list 6h --post_list 24h \
#   --groups_per_shard 5000 \
#   --num_workers 16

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



# python -u scripts/train_detector_v2.py \
# 	--single_root data/simulate/L-TOWN-A/leakage/single_sc48 \
#   --double_root data/simulate/L-TOWN-A/leakage/multi_k2_cov12_rep3 \
#   --triple_root data/simulate/L-TOWN-A/leakage/multi_k3_cov3_rep3 \
#   --mix_weights 7 3 1 \
# 	--predictor_ckpt results/L-TOWN-A/predictor_v1.ckpt \
# 	--inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
# 	--residual_sources oracle \
#   --train_scene_count 12 --val_scene_count 6 --test_scene_count 6 --train_samples_per_scene 60 \
#   --eval_stride 16 --test_stride 8 \
#   --pipe_loss_type bce \
#   --epochs 10 --log_every 400



echo ===============================pipe_hidden_256,sensor_hidden_256===============================
python -u scripts/train_detector_v2.py \
  --single_root data/simulate/L-TOWN-A/leakage/single_sc36 \
  --double_root data/simulate/L-TOWN-A/leakage/multi_k2_cov12_rep12 \
  --triple_root data/simulate/L-TOWN-A/leakage/multi_k3_cov3_rep24 \
  --train_combo_weights 1 2 0 --val_combo_weights 7 3 0 --test_combo_weights 7 3 0 \
  --train_scene_count 12 12 0 --val_scene_count 6 -1 0 --test_scene_count 6 -1 0 \
  --train_samples_per_scene 60 \
  --eval_stride 16 --test_stride 8 \
  --predictor_ckpt results/L-TOWN-A/predictor_v1.ckpt \
  --inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
  --residual_sources oracle \
  --pipe_loss_type bce \
  --dt_pipe_hidden 256 --dt_sensor_hidden 256 \
  --epochs 8 --seed 42 --log_every 1000

echo ===============================head_hidden_448===============================
python -u scripts/train_detector_v2.py \
  --single_root data/simulate/L-TOWN-A/leakage/single_sc36 \
  --double_root data/simulate/L-TOWN-A/leakage/multi_k2_cov12_rep12 \
  --triple_root data/simulate/L-TOWN-A/leakage/multi_k3_cov3_rep24 \
  --train_combo_weights 1 2 0 --val_combo_weights 7 3 0 --test_combo_weights 7 3 0 \
  --train_scene_count 12 12 0 --val_scene_count 6 -1 0 --test_scene_count 6 -1 0 \
  --train_samples_per_scene 60 \
  --eval_stride 16 --test_stride 8 \
  --predictor_ckpt results/L-TOWN-A/predictor_v1.ckpt \
  --inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
  --residual_sources oracle \
  --pipe_loss_type bce \
  --dt_head_hidden 448 \
  --epochs 8 --seed 42 --log_every 1000
echo ===============================head_hidden_512===============================
python -u scripts/train_detector_v2.py \
  --single_root data/simulate/L-TOWN-A/leakage/single_sc36 \
  --double_root data/simulate/L-TOWN-A/leakage/multi_k2_cov12_rep12 \
  --triple_root data/simulate/L-TOWN-A/leakage/multi_k3_cov3_rep24 \
  --train_combo_weights 1 2 0 --val_combo_weights 7 3 0 --test_combo_weights 7 3 0 \
  --train_scene_count 12 12 0 --val_scene_count 6 -1 0 --test_scene_count 6 -1 0 \
  --train_samples_per_scene 60 \
  --eval_stride 16 --test_stride 8 \
  --predictor_ckpt results/L-TOWN-A/predictor_v1.ckpt \
  --inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
  --residual_sources oracle \
  --pipe_loss_type bce \
  --dt_head_hidden 512 \
  --epochs 8 --seed 42 --log_every 1000

echo ===============================refine_3===============================
python -u scripts/train_detector_v2.py \
  --single_root data/simulate/L-TOWN-A/leakage/single_sc36 \
  --double_root data/simulate/L-TOWN-A/leakage/multi_k2_cov12_rep12 \
  --triple_root data/simulate/L-TOWN-A/leakage/multi_k3_cov3_rep24 \
  --train_combo_weights 1 2 0 --val_combo_weights 7 3 0 --test_combo_weights 7 3 0 \
  --train_scene_count 12 12 0 --val_scene_count 6 -1 0 --test_scene_count 6 -1 0 \
  --train_samples_per_scene 60 \
  --eval_stride 16 --test_stride 8 \
  --predictor_ckpt results/L-TOWN-A/predictor_v1.ckpt \
  --inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
  --residual_sources oracle \
  --pipe_loss_type bce \
  --dt_refine_layers 3 \
  --epochs 8 --seed 42 --log_every 1000
echo ===============================refine_4===============================
python -u scripts/train_detector_v2.py \
  --single_root data/simulate/L-TOWN-A/leakage/single_sc36 \
  --double_root data/simulate/L-TOWN-A/leakage/multi_k2_cov12_rep12 \
  --triple_root data/simulate/L-TOWN-A/leakage/multi_k3_cov3_rep24 \
  --train_combo_weights 1 2 0 --val_combo_weights 7 3 0 --test_combo_weights 7 3 0 \
  --train_scene_count 12 12 0 --val_scene_count 6 -1 0 --test_scene_count 6 -1 0 \
  --train_samples_per_scene 60 \
  --eval_stride 16 --test_stride 8 \
  --predictor_ckpt results/L-TOWN-A/predictor_v1.ckpt \
  --inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
  --residual_sources oracle \
  --pipe_loss_type bce \
  --dt_refine_layers 4 \
  --epochs 8 --seed 42 --log_every 1000