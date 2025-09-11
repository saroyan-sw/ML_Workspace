from ML.utils.configs import AdaptiveTrainingConfig, TrainingConfig, OptimizerConfig, SchedulerConfig
from ML.models.ColumnPlusRowLSTMN.model_0_3_0 import Model
from ML.utils.adaptive_training import run_adaptive_training
from ML.utils.early_stoping import EarlyStopping


optimzer_config = OptimizerConfig(
    name='AdamW',
    params={'lr': 1e-3, 'weight_decay': 1e-5}
)

scheduler_config = SchedulerConfig(
    name='reducelronplateau',
    params={'factor': 0.1, 'patience': 7}

)

early_stop = EarlyStopping(patience=12,
                           min_delta=1e-7,
                           restore_best_weights=True)

train_config = TrainingConfig(
    train_split=0.7,
    test_split=0.2,
    val_split=0.1,
    batch_size=84,
    shuffle=True,
    seed=42,
    num_classes=3,
    start_epoch=0,
    num_epochs=800,
    learning_rate=1e-3,
    weight_decay=1e-5,
    device='cuda:0',
    checkpoints_dir=r"D:\Checkpoints\Models on Image Data\Fully LSTM Classifier",
    use_tensorboard=True,
    use_early_stop=True,
    early_stopping=early_stop,
    save_all_checkpoints=False,
    checkpoint_frequency=10,
    print_detailed_metrics=True,
    metrics_frequency=5,
    optimizer=optimzer_config,
    scheduler=scheduler_config
    )

adaptive_config = AdaptiveTrainingConfig(
    min_epochs_before_retry = 10,
    max_retries = 3,
    min_improvement_threshold = 0.01,
    patience_multiplier = 1.5,
    lr_reduction_factor = 0.5,
    patience_increase = 5,
    batch_size_reduction_factor = 0.75,
    enable_lr_adjustment = True,
    enable_patience_adjustment = True,
    enable_optimizer_change = True,
    enable_batch_size_adjustment = False,
    enable_scheduler_adjustment = True,
    enable_weight_decay_adjustment = True,
    optimizer_sequence = ['adam', 'adamw', 'adam', 'adamw'],
    lr_noise_range = (0.9, 1.1),
    reset_model_weights = True
)

model = Model()
results = run_adaptive_training(model=model,
                                make_data_1channel_fromRGB=False,
                      data_path=r'D:\All Datasets\#Filtered Data  No Folders\#Filtered Data with Noice  No Folders',
                      log_path=r'D:\Logs\Models on Image Data\LSTMN\training.log',
                      config=train_config,
                      adaptive_config=adaptive_config)