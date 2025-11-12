# Model Training Guide

## Overview
This project uses a **ResNet50** deep learning model for plant disease classification. The model can classify 39 different plant diseases.

## Current Status
- ✅ **Trained Model**: `trained_model.pth` (ResNet50, 39 classes)
- ❌ **Training Code**: Missing (you need to create this)
- ❌ **Dataset**: Not included (you need to obtain it)

## What You Need for Your Final Year Project

### 1. **Training Code** ✅ (Created: `train_model.py`)
I've created a complete training script for you. This includes:
- Data loading and preprocessing
- ResNet50 model setup with transfer learning
- Training loop with validation
- Model evaluation and metrics
- Visualization of training history and confusion matrix

### 2. **Dataset**
You need to obtain the plant disease dataset. Common sources:
- **PlantVillage Dataset**: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
- **Plant Pathology Dataset**: https://www.kaggle.com/c/plant-pathology-2020-fgvc7
- **Custom Dataset**: Collect your own images

**Dataset Structure Required:**
```
dataset/
├── train/
│   ├── Apple___Apple_scab/
│   ├── Apple___Black_rot/
│   ├── ...
└── val/
    ├── Apple___Apple_scab/
    ├── Apple___Black_rot/
    ├── ...
```

### 3. **Training the Model**

1. **Update the dataset paths** in `train_model.py`:
   ```python
   TRAIN_DATA_PATH = 'path/to/your/train/dataset'
   VAL_DATA_PATH = 'path/to/your/val/dataset'
   ```

2. **Run the training script**:
   ```bash
   python train_model.py
   ```

3. **Monitor training**:
   - Training/validation loss and accuracy will be printed
   - Training history plot will be saved as `training_history.png`
   - Confusion matrix will be saved as `confusion_matrix.png`

### 4. **Model Architecture Details**

- **Base Model**: ResNet50 (pretrained on ImageNet)
- **Transfer Learning**: Uses pretrained weights for better performance
- **Final Layer**: Custom fully connected layer for 39 disease classes
- **Input Size**: 224x224 RGB images
- **Data Augmentation**: Random flips, rotations, color jitter

### 5. **What to Document for Your Project**

1. **Dataset Information**:
   - Source of dataset
   - Number of images per class
   - Train/validation/test split
   - Data preprocessing steps

2. **Model Architecture**:
   - Why ResNet50?
   - Transfer learning approach
   - Hyperparameters (learning rate, batch size, epochs)

3. **Training Results**:
   - Training/validation curves
   - Final accuracy metrics
   - Confusion matrix
   - Per-class performance

4. **Comparison** (Optional but recommended):
   - Compare with other architectures (VGG, MobileNet, etc.)
   - Ablation studies (with/without transfer learning)

### 6. **Project Report Sections**

Your final year project report should include:

1. **Introduction**: Problem statement, objectives
2. **Literature Review**: Related work on plant disease detection
3. **Methodology**: 
   - Dataset description
   - Model architecture
   - Training procedure
4. **Results**: 
   - Training metrics
   - Validation results
   - Test results
   - Visualizations
5. **Discussion**: Analysis of results, limitations
6. **Conclusion**: Summary and future work

### 7. **Quick Start Checklist**

- [ ] Download/obtain plant disease dataset
- [ ] Organize dataset in train/val folders
- [ ] Update paths in `train_model.py`
- [ ] Run training script
- [ ] Review training metrics and plots
- [ ] Test the trained model with `app.py`
- [ ] Document everything in your report

## Important Notes

1. **Academic Integrity**: 
   - Make sure you understand the code
   - Document all sources
   - If using someone else's code, cite it properly
   - Train the model yourself to show your work

2. **Model Performance**:
   - Aim for >85% validation accuracy
   - Document any issues or challenges
   - Show improvement over baseline

3. **Presentation**:
   - Prepare a demo video
   - Create slides explaining your approach
   - Be ready to explain your code

## Need Help?

If you need to:
- Modify the architecture
- Add more features
- Improve accuracy
- Handle specific requirements

Feel free to ask for assistance!

