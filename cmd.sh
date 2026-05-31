# python -u data_gen/normal_generation.py \
#   --config configs/sim_LTA.yaml \
#   --output_root data/simulate/L-TOWN-A/normal/dataset_v1 \
#   --n_windows 200
python -u src/data_gen/predictor_generation.py \
  --config configs/sim_LTA.yaml \
  --output_root data/simulate/L-TOWN-A/predictor/pretrain_normal_200x14d \
  --n_scenarios 200 --disable_onset \
  --pre_list 14d --post_list 0h \
  --num_workers 20 \
  --groups_per_shard 100 \
  --seed 42 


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
#   --data_root data/simulate/L-TOWN-A/leakage/single_sc36 \
#   --predictor_ckpt results/L-TOWN-A/predictor_v1.ckpt \
#   --inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
#   --residual_sources predictor \
#   --train_scene_count 24 --val_scene_count 6 --test_scene_count 6 --leak_samples_per_scene 30 --noleak_samples_per_scene 15 \
#   --det_weight 1.0 --loc_weight 1.0 --severity_weight 0.5 \
#   --eval_stride 8 --test_stride 8 \
#   --select_metric success_at_300 \
#   --epochs 10 --seed 42 --log_every 500


# # --sample_source noleak \
# python tests/compare_predictor_outputs.py \
#   --data_root data/simulate/L-TOWN-A/leakage/single_sc36 \
#   --inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
#   --old_predictor_ckpt results/L-TOWN-A/predictor_v1.ckpt \
#   --new_predictor_ckpt results/Tmp/best.pt \
#   --scene_count 20 \
#   --samples_per_scene 5 \
#   --l_pred 36 \
#   --l_det 36 \
#   --time_length 2.0 \
#   --out_dir results/Analysis/temp


# python -u scripts/train_lightweight_predictor.py \
#   --data_path data/simulate/L-TOWN-A/predictor/pretrain_normal_2400x1d \
#   --train_scene_count 1800 --val_scene_count 300 --test_scene_count 300 \
#   --train_samples_clean 64 --train_samples_cross_onset 0 --train_samples_post_onset 0 \
#   --output_mode absolute --adapter_dim 0 \
#   --adapt_mode full \
#   --eval_stride 4 --best_metric clean_mae \
#   --epochs 8 --seed 42 --log_every 500




# python -u scripts/train_lightweight_predictor.py \
#   --data_path data/simulate/L-TOWN-A/predictor/pretrain_normal_2400x1d \
#   --train_scene_count 1800 --val_scene_count 300 --test_scene_count 300 \
#   --train_samples_clean 64 --train_samples_cross_onset 0 --train_samples_post_onset 0 \
#   --output_mode absolute --adapter_dim 0 \
#   --loss_type mse \
#   --input_source observed --target_source known_state_gt \
#   --eval_stride 4 --best_metric clean_rmse \
#   --best_suffix baseline \
#   --epochs 8 --seed 101 --quiet
# python -u scripts/train_detector.py \
#   --data_root data/simulate/L-TOWN-A/leakage/single_sc36 \
#   --predictor_ckpt results/Tmp/best_baseline.pt \
#   --inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
#   --residual_sources predictor --precompute_predictor \
#   --train_scene_count 24 --val_scene_count 6 --test_scene_count 6 --leak_samples_per_scene 30 --noleak_samples_per_scene 15 \
#   --det_weight 1.0 --loc_weight 1.0 --severity_weight 0.5 \
#   --eval_stride 8 --test_stride 8 \
#   --select_metric success_at_300 \
#   --epochs 10 --seed 42 --log_every 500 --quiet

