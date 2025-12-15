# Google Colab Setup Guide

This guide will help you set up and run the pneumonia detection project in Google Colab.

## Step 1: Upload Project to Google Drive

1. **Compress your project folder** (optional but recommended):
   - Create a zip file of your entire project folder
   - Or upload the folder directly

2. **Upload to Google Drive**:
   - Go to [Google Drive](https://drive.google.com)
   - Create a folder (e.g., "AI Capstone Project")
   - Upload your project folder or extract the zip file there
   - Ensure the structure is:
     ```
     AI Capstone Project/
       models/
         resnet_model.py
         __init__.py
       utils/
         data_loader.py
         training.py
         metrics.py
         visualization.py
         gradcam.py
         advanced_augmentation.py
         __init__.py
       data/
         chest_xray/
           train/
           val/
           test/
       notebooks/
         pneumonia_detection.ipynb
       results/  (will be created automatically)
     ```

## Step 2: Open Notebook in Colab

1. **Option A: Upload notebook directly**:
   - Go to [Google Colab](https://colab.research.google.com)
   - Click "File" → "Upload notebook"
   - Upload `notebooks/pneumonia_detection.ipynb`

2. **Option B: Open from Drive**:
   - Right-click the notebook in Google Drive
   - Select "Open with" → "Google Colab"

## Step 3: Configure the Notebook

1. **Update the PROJECT_PATH** (in Cell 0):
   - Find the line: `PROJECT_PATH = '/content/drive/MyDrive/AI Capstone Project'`
   - Change it to match your actual Google Drive folder path
   - Example: If your folder is "My Drive/COMP3057 Project", use:
     ```python
     PROJECT_PATH = '/content/drive/MyDrive/COMP3057 Project'
     ```

## Step 4: Run the Notebook

1. **Mount Google Drive** (Cell 0):
   - Run the first cell
   - Click the authorization link
   - Copy the authorization code
   - Paste it in the text box
   - Press Enter

2. **Run cells sequentially**:
   - The notebook will check if all files are in place
   - If the dataset is already uploaded, it will use it
   - If not, you can use the optional download cell

## Step 5: Dataset Options

### Option A: Upload Dataset to Drive (Recommended)
- Upload the `data/chest_xray/` folder to your Drive project folder
- The notebook will automatically find it

### Option B: Download in Colab
- Uncomment the download cell in Section 2
- Set your `KAGGLE_API_TOKEN` environment variable
- Run the cell to download directly to Drive

## Step 6: Training

1. **For Progress Report** (Quick run):
   - Change `NUM_EPOCHS = 2` or `3` in the training configuration cell
   - This will give you quick results for your report

2. **For Full Training**:
   - Keep `NUM_EPOCHS = 15`
   - Training will take 30-60 minutes on Colab's free GPU

## Step 7: Access Results

- All results (plots, model checkpoints) are saved to:
  - `{PROJECT_PATH}/results/` in Google Drive
- You can download them directly from Drive
- Or access them in Colab using the file browser

## Tips

1. **GPU Access**:
   - Colab provides free GPU (T4 or similar)
   - Go to "Runtime" → "Change runtime type" → Select "GPU"
   - GPU sessions may disconnect after inactivity

2. **Session Management**:
   - Colab sessions disconnect after ~90 minutes of inactivity
   - Save your work frequently
   - Model checkpoints are saved automatically

3. **File Access**:
   - Use the file browser on the left sidebar
   - You can upload/download files directly

4. **Sharing**:
   - You can share the Colab notebook link
   - Make sure to set appropriate sharing permissions on Google Drive

## Troubleshooting

**Issue: "Module not found" errors**
- Make sure `PROJECT_PATH` is correct
- Verify that `models/` and `utils/` folders are in the Drive folder
- Check that `sys.path.append(PROJECT_PATH)` ran successfully

**Issue: "Dataset not found"**
- Verify the dataset is in `{PROJECT_PATH}/data/chest_xray/`
- Check folder structure matches expected format
- Use the optional download cell if needed

**Issue: GPU not available**
- Go to "Runtime" → "Change runtime type" → Select "GPU"
- Free tier has usage limits; you may need to wait

**Issue: Session disconnected**
- Re-run the Drive mount cell
- Re-run all cells from the beginning
- Checkpoints are saved, so you can resume training

## Quick Start Checklist

- [ ] Project folder uploaded to Google Drive
- [ ] Notebook opened in Colab
- [ ] PROJECT_PATH updated in Cell 0
- [ ] Drive mounted successfully
- [ ] Dataset available (uploaded or downloaded)
- [ ] GPU runtime selected
- [ ] All cells run successfully

Happy training! 🚀

