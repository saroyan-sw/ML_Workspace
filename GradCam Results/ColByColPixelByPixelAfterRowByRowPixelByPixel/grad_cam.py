from ML.models.ColByColPixelByPixelAfterRowByRowPixelByPixel.model_0_0_0 import Model
from ML.scripts.run_gradcam_on_dataset import run_on_imagefolder_data
from ML.scripts.run_layer_analysis_on_dataset import analyze_layers

model = Model()
checkpoint_path = r"C:\Users\Erik\ML_Workspace\Models\ColByColPixelByPixelAfterRowByRowPixelByPixel\model_0_0_1\results\model_weights_1b7a68d43b7e.pth"
data_path = r'D:\All Datasets\#Filtered Data  No Folders\#Filtered Data with Noice  No Folders'

analyze_layers(model=model,
               data_path=data_path,
               checkpoint_path=checkpoint_path,
               output_dir=r'results',
               layer_name=None,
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
