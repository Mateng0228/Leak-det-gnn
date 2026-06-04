# python -u src/data_gen/normal_generation.py \
#   --config configs/sim_LTA.yaml \
#   --output_root data/simulate/L-TOWN-A/normal/p598_200x14d \
#   --known_state data/temp/known_state.json \
#   --n_scenarios 200 --duration_list 14d \
#   --num_workers 20 \
#   --groups_per_shard 100 \
#   --seed 42  


# python -u src/data_gen/leak_generation.py \
#   --config configs/sim_LTA.yaml \
#   --output_root data/simulate/L-TOWN-A/leakage/single_sc36 \
#   --seed 101 \
#   --abrupt_per_pipe 36 \
#   --pre_list 12h --post_list 24h \
#   --groups_per_shard 5000 \
#   --num_workers 28


# python -u src/data_gen/inc_leak_generation.py \
#   --config configs/sim_LTA.yaml \
#   --output_root data/simulate/L-TOWN-A/leakage/inc_p598_sc6 \
#   --known_state data/temp/known_state.json \
#   --new_pipe_sample_ratio 1.0 --new_per_pipe 6 \
#   --pre_list 12h --post_list 24h \
#   --num_workers 24 \
#   --groups_per_shard 1024 \
#   --seed 42


# python -u scripts/train_detector.py \
#   --data_root data/simulate/L-TOWN-A/leakage/single_sc36 \
#   --predictor_ckpt results/L-TOWN-A/predictor_normal.pt \
#   --init_detector_ckpt results/L-TOWN-A/detector_normal.ckpt \
#   --inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
#   --out_dir results/Tmp \
#   --residual_sources predictor --precompute_predictor --severity_calibrate \
#   --train_scene_count 24 --val_scene_count 6 --test_scene_count 6 --leak_samples_per_scene 60 --noleak_samples_per_scene 0 \
#   --lr 5e-5 \
#   --det_weight 0.0 --loc_weight 0.0 --severity_weight 1.0 \
#   --eval_stride 8 --test_stride 8 \
#   --select_metric severity_mae_m3h \
#   --epochs 10 --seed 42 --log_every 500


# python -u scripts/train_lightweight_predictor.py \
#   --data_path data/simulate/L-TOWN-A/normal/normal_200x14d \
#   --train_scene_count 160 --val_scene_count 20 --test_scene_count 20 \
#   --sampling_mode epoch_random --samples_per_epoch 100000 --eval_stride 4 \
#   --loss_type mse \
#   --best_metric rmse \
#   --epochs 10 --seed 42 --log_every 100
# python -u scripts/train_detector.py \
#   --data_root data/simulate/L-TOWN-A/leakage/single_sc36 \
#   --predictor_ckpt results/Tmp/best.pt \
#   --inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
#   --residual_sources predictor --precompute_predictor \
#   --train_scene_count 24 --val_scene_count 6 --test_scene_count 6 --leak_samples_per_scene 30 --noleak_samples_per_scene 15 \
#   --det_weight 1.0 --loc_weight 1.0 --severity_weight 0.5 \
#   --eval_stride 8 --test_stride 8 \
#   --select_metric success_at_300 \
#   --epochs 10 --seed 42 --log_every 500



# python -u scripts/train_lightweight_predictor.py \
#   --data_path data/simulate/L-TOWN-A/normal/p223_200x14d \
#   --checkpoint results/L-TOWN-A/predictor_normal.pt \
#   --train_scene_count 160 --val_scene_count 20 --test_scene_count 20 \
#   --sampling_mode epoch_random --samples_per_epoch 100000 --eval_stride 4 \
#   --loss_type mse --best_metric rmse \
#   --lr 5e-5 \
#   --best_suffix v1 \
#   --epochs 30 --seed 42 --log_every 100
# python -u scripts/train_detector.py \
#   --data_root data/simulate/L-TOWN-A/leakage/inc_p223_sc6 \
#   --predictor_ckpt results/Tmp/best_v1.pt \
#   --init_detector_ckpt results/L-TOWN-A/detector_normal.ckpt \
#   --inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
#   --residual_sources predictor --precompute_predictor --eval_only \
#   --test_scene_count 6 --test_stride 8 \
#   --select_metric success_at_300 \
#   --seed 42
# python -u scripts/train_detector.py \
#   --data_root data/simulate/L-TOWN-A/leakage/inc_p223_sc9 \
#   --predictor_ckpt results/Tmp/best_v1.pt \
#   --init_detector_ckpt results/L-TOWN-A/detector_normal.ckpt \
#   --inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
#   --residual_sources predictor --precompute_predictor \
#   --train_scene_count 5 --val_scene_count 2 --test_scene_count 2 --leak_samples_per_scene 30 --noleak_samples_per_scene 15 \
#   --eval_stride 8 --test_stride 8 \
#   --select_metric success_at_300 \
#   --epochs 5 --lr 5e-5 --seed 42 --log_every 100


python -u tests/calibration_sanity_check.py \
  --data_root data/simulate/L-TOWN-A/leakage/single_sc36 \
  --config configs/sim_LTA.yaml \
  --inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
  --out_dir results/Tmp/calibration_check \
  --calibrate_script scripts/calibrate_known_state.py \
  --modes detector_event \
  --scene_index 50 --max_detector_windows 32 \
  --predictor_ckpt results/L-TOWN-A/predictor_normal.pt \
  --detector_ckpt results/L-TOWN-A/detector_normal.ckpt \
  --severity_output_mode normalized --severity_scale 32 \
  --topk 30 \
  --probe_pre 1h --calib_window_mode duration --calib_offset 15min --calib_duration 2h --rolling_steps 3 \
  --sim_noise_mode config_noise \
  --diameter_scale_min 0.5 --diameter_scale_max 1.5 \
  --num_diameter_grid 30 --selection_tie_rel_tol 0.05