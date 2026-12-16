from ML.models.ColumnLSTMN.PixelByPixel.model_0_0_1 import Model
from ML.scripts.run_gradcam_on_dataset import run_on_imagefolder_data
from ML.scripts.run_layer_analysis_on_dataset import analyze_layers

model = Model()
checkpoint_path = r"D:\Checkpoints\Models on Image Data\ColumnLSTM\PixelbyPixel\model_0_0_1\saved_model_ipy_609.pth"
data_path = r'D:\All Datasets\#Filtered Data  No Folders\#Filtered Data with Noice  No Folders'
output_dir = r'D:\LayerAnalysis\ColByColPixelByPixel\Small_Hidden_Size_5'

# import torch
# checkpoint = torch.load(checkpoint_path, weights_only=True)
# model.load_state_dict(checkpoint)

# model.eval().cuda()

# from ML.test import evaluate_model_comprehensive
# from ML.utils.get_dataset import UniversalDataLoader, DataType

# dataloader = UniversalDataLoader(data_path=data_path,
#                                  data_type=DataType.IMAGE_DATA, compute_stats=False)

# splits, metadata = dataloader.load_data()
# loaders = splits['loaders']
# test_loader = loaders['test']
# train_loader = loaders['train']
# val_loader = loaders['val']


# splits, metadata = dataloader.load_data()
# class_names = metadata['class_names']
# data_loaders = {
#     'train': train_loader,
#     'val': val_loader,
#     'test': test_loader
# }
# evaluator = evaluate_model_comprehensive(model, data_loaders, class_names)

analyze_layers(model=model,
               data_path=data_path,
               checkpoint_path=checkpoint_path,
               output_dir=output_dir,
               layer_name=None,
               checkpoint_contains_model_state=True,
               trained_with_scaling=True, ######################## Important 
               save_all=True,
               is_lstm_model=True, 
               max_feature_maps=50)

# run_on_imagefolder_data(model=model, 
#                         checkpoint_path=checkpoint_path,
#                         layer_name=None,
#                         data_path=data_path,
#                         output_dir=r'C:\Users\Erik\ML_Workspace\GradCam Results\ColumnLSTM\results',
#                         end=10000,
#                         save_all=True,
#                         is_lstm_model=True)
