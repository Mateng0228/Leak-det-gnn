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


# python -u src/data_gen/pipeline_generation.py \
#   --config configs/sim_LTA.yaml \
#   --output_dir data/simulate/L-TOWN-A/pipeline/l4_i1d \
#   --seed 101 --num_leaks 4 --event_interval 1d \
#   --pipe_sampling_mode random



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



# python -u scripts/run_pipeline.py \
#   --scenario_dir data/simulate/L-TOWN-A/pipeline/l4_i1d \
#   --config configs/sim_LTA.yaml \
#   --inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
#   --run_dir results/Pipeline/l4_i1d \
#   --init_predictor_ckpt results/L-TOWN-A/predictor_normal.pt \
#   --init_detector_ckpt results/L-TOWN-A/detector_normal.ckpt \
#   --det_threshold 0.5 --trigger_window_count 8 --trigger_min_hits 6 --event_aggregation_duration 3h --cooldown_duration 3h \
#   --event_min_avg_det_prob 0.95 --event_min_drop_cos 0.95 --event_min_flow_m3h 5.0 \
#   --shadow_post_check_det_prob_ratio 0.75 \
#   --shadow_normal_n_scenarios 200 --shadow_train_scene_count 160 --shadow_val_scene_count 20 --shadow_test_scene_count 20 \
#   --shadow_samples_per_epoch 100000 --shadow_predictor_epochs 30 \
#   --shadow_inc_new_per_pipe 8 --shadow_inc_pre_list 12h --shadow_inc_post_list 24h \
#   --shadow_detector_train_scene_count 5 --shadow_detector_val_scene_count 2 --shadow_detector_test_scene_count 1 \
#   --data_gen_num_workers 36 \
#   --seed 42




# python -u scripts/train_detector.py \
#   --data_root data/simulate/L-TOWN/leakage/single_sc36 \
#   --predictor_ckpt results/L-TOWN/predictor_normal.pt \
#   --init_detector_ckpt results/L-TOWN/detector_normal.ckpt \
#   --inp_path data/raw/L-TOWN/L-TOWN.inp \
#   --out_dir results/Tmp \
#   --residual_sources predictor --precompute_predictor \
#   --severity_calibrate \
#   --train_scene_count 24 --val_scene_count 6 --test_scene_count 6 --leak_samples_per_scene 60 --noleak_samples_per_scene 0 \
#   --detector_task full_network --region_names "Area A,Area B,Area C" \
#   --det_weight 0 --loc_weight 0 --severity_weight 1.0 --region_weight 0 \
#   --lr 5e-5 --grad_clip_epochs -1 --grad_clip_max_norm 5.0 \
#   --eval_stride 8 --test_stride 8 \
#   --select_metric severity_mae_m3h --eval_by_area \
#   --epochs 10 --seed 42 --log_every 500

# python -u src/data_gen/normal_generation.py \
#   --config configs/sim_LT-Real.yaml \
#   --output_root data/simulate/L-TOWN-Real/normal/normal_200x14d \
#   --seed 42 \
#   --simulator_backend ltown --inp_info_dir data/temp/ltown_inp_info \
#   --n_scenarios 200 --duration_list 14d \
#   --num_workers 20 \
#   --groups_per_shard 100
# python -u src/data_gen/leak_generation.py \
#   --config configs/sim_LT-Real.yaml \
#   --output_root data/simulate/L-TOWN-Real/leakage/single_sc36 \
#   --seed 101 \
#   --simulator_backend ltown --inp_info_dir data/temp/ltown_inp_info \
#   --pipe_sample_ratio 1.0 --abrupt_per_pipe 36 \
#   --pre_list 12h --post_list 24h \
#   --num_workers 28 \
#   --groups_per_shard 5000


python -u scripts/train_lightweight_predictor.py \
  --data_path data/simulate/L-TOWN-Real/normal/normal_200x14d_clean \
  --inp_path data/raw/L-TOWN/L-TOWN-Real.inp \
  --seed 42 \
  --train_scene_count 160 --val_scene_count 20 --test_scene_count 20 \
  --sampling_mode epoch_random --samples_per_epoch 100000 --eval_stride 4 \
  --loss_type mse --best_metric rmse \
  --save_dir results/Tmp \
  --epochs 15 --log_every 100
python -u scripts/train_detector.py \
  --data_root data/simulate/L-TOWN-Real/leakage/single_sc36_clean \
  --predictor_ckpt results/Tmp/best.pt \
  --inp_path data/raw/L-TOWN/L-TOWN-Real.inp \
  --out_dir results/Tmp \
  --residual_sources oracle \
  --train_scene_count 24 --val_scene_count 6 --test_scene_count 6 --leak_samples_per_scene 30 --noleak_samples_per_scene 15 \
  --detector_task full_network --region_names "Area A,Area B,Area C" \
  --det_weight 1.0 --loc_weight 1.0 --severity_weight 0.5 --region_weight 0.25 \
  --lr 5e-4 --grad_clip_epochs -1 --grad_clip_max_norm 5.0 \
  --eval_stride 8 --test_stride 8 \
  --select_metric success_at_300 --eval_by_area \
  --epochs 20 --seed 42 --log_every 500

echo "-------------------------------------------------------------------------------------------------------"
python -u scripts/train_lightweight_predictor.py \
  --data_path data/simulate/L-TOWN-Real/normal/normal_200x14d \
  --inp_path data/raw/L-TOWN/L-TOWN-Real.inp \
  --seed 42 \
  --train_scene_count 160 --val_scene_count 20 --test_scene_count 20 \
  --sampling_mode epoch_random --samples_per_epoch 100000 --eval_stride 4 \
  --loss_type mse --best_metric rmse \
  --save_dir results/Tmp \
  --epochs 15 --log_every 100
python -u scripts/train_detector.py \
  --data_root data/simulate/L-TOWN-Real/leakage/single_sc36 \
  --predictor_ckpt results/Tmp/best.pt \
  --inp_path data/raw/L-TOWN/L-TOWN-Real.inp \
  --out_dir results/Tmp \
  --residual_sources oracle \
  --train_scene_count 24 --val_scene_count 6 --test_scene_count 6 --leak_samples_per_scene 30 --noleak_samples_per_scene 15 \
  --detector_task full_network --region_names "Area A,Area B,Area C" \
  --det_weight 1.0 --loc_weight 1.0 --severity_weight 0.5 --region_weight 0.25 \
  --lr 5e-4 --grad_clip_epochs -1 --grad_clip_max_norm 5.0 \
  --eval_stride 8 --test_stride 8 \
  --select_metric success_at_300 --eval_by_area \
  --epochs 20 --seed 42 --log_every 500