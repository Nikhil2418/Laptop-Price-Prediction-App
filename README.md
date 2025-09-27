# 💻 Laptop Price Prediction App

A machine learning-powered web application that predicts laptop prices based on specifications. Built with scikit-learn and Streamlit, featuring an elegant UI and currency conversion capabilities.

![Python](https://img.shields.io/badge/python-v3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/streamlit-v1.28+-red.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-v1.3+-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## 🌟 Features

- **Interactive Web Interface**: Modern, responsive UI built with Streamlit
- **Real-time Predictions**: Instant price estimates based on laptop specifications
- **Currency Conversion**: Displays prices in both EUR and INR
- **Feature Engineering**: Automated PPI calculation from screen resolution and size
- **Model Validation**: Comprehensive input validation and error handling
- **Professional Design**: Clean, modern interface with visual enhancements

## 🎯 Project Overview

This project implements a complete machine learning pipeline for laptop price prediction:

1. **Data Ingestion & Analysis**: Comprehensive EDA on laptop specifications
2. **Data Preprocessing**: Feature engineering, encoding, and scaling
3. **Model Training**: Multiple regression algorithms with hyperparameter tuning
4. **Model Evaluation**: Performance comparison using R², MAE, and RMSE
5. **Deployment**: Interactive web application for real-time predictions

## 📊 Model Performance

| Model | R² Score | MAE (EUR) | RMSE (EUR) |
|-------|----------|-----------|------------|
| **Random Forest** | **0.8277** | **185.02** | **247.33** |
| Linear Regression | 0.7142 | 298.45 | 378.92 |
| Decision Tree | 0.7889 | 234.67 | 321.45 |
| Support Vector Regression | 0.7634 | 267.23 | 345.78 |

*Random Forest Regressor achieved the best performance and is used in the final application.*

## 📁 Dataset Overview

The dataset contains laptop specifications and their corresponding prices in Euros.

| Column Name | Description | Type |
|-------------|-------------|------|
| Company | Laptop manufacturer | Categorical |
| TypeName | Type of laptop (Notebook, Ultrabook, etc.) | Categorical |
| RAM (GB) | RAM size in GB | Numerical |
| Weight (kg) | Weight of the laptop in kilograms | Numerical |
| Touchscreen | Touchscreen support (0/1) | Binary |
| Ips | IPS panel support (0/1) | Binary |
| ppi | Pixels per inch (computed) | Numerical |
| Cpu brand | CPU manufacturer | Categorical |
| HDD | Hard disk capacity in GB | Numerical |
| SSD | Solid-state drive capacity in GB | Numerical |
| Gpu brand | GPU manufacturer | Categorical |
| os | Operating system | Categorical |
| Price (Euro) | Target variable - laptop price | Numerical |

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Nikhil2418/Laptop-Price-Prediction-App.git
   cd Laptop-Price-Prediction-App
   ```

2. **Create virtual environment**
   ```bash
   python -m venv myvenv
   ```

3. **Activate virtual environment**
   - Windows:
     ```bash
     myvenv\Scripts\activate
     ```
   - macOS/Linux:
     ```bash
     source myvenv/bin/activate
     ```

4. **Install dependencies**
   ```bash
   pip install streamlit pandas numpy scikit-learn pickle-mixin
   ```

5. **Run the application**
   ```bash
   streamlit run app.py
   ```

6. **Open in browser**
   - Navigate to `http://localhost:8501`

## 💡 Usage Guide

### Making Predictions

1. **Configure Laptop Specs**:
   - Select manufacturer, type, and RAM size
   - Set weight, touchscreen, and IPS preferences
   - Choose screen size and resolution

2. **Set Performance Options**:
   - Pick CPU and GPU brands
   - Configure storage (HDD/SSD)
   - Select operating system

3. **Get Price Estimate**:
   - Click "Predict Price"
   - View results in both INR and EUR
   - Examine feature breakdown

### Example Configuration

```
Company: Dell
Type: Notebook
RAM: 8 GB
Weight: 2.0 kg
Screen: 15.6" 1920x1080
CPU: Intel
Storage: 256 GB SSD
GPU: Intel
OS: Windows
```

**Predicted Price**: ₹94,780 (€1,053)

## 🧠 Machine Learning Pipeline

### 1. Data Preprocessing
- **Missing Value Handling**: Mean imputation for numerical, mode for categorical
- **Feature Engineering**: PPI calculation, storage separation
- **Encoding**: OneHotEncoder for categorical variables
- **Scaling**: StandardScaler for numerical features

### 2. Model Training
- **Train-Test Split**: 85% training, 15% testing
- **Cross-Validation**: 5-fold CV for model selection
- **Hyperparameter Tuning**: GridSearchCV optimization
- **Feature Selection**: Correlation analysis and importance ranking

### 3. Model Evaluation
```python
# Final Model Performance
R² Score: 0.8277
Mean Absolute Error: 185.02 EUR
Root Mean Square Error: 247.33 EUR
```

## 📝 Code Structure

```
Laptop-Price-Prediction-App/
├── app.py                          # Main Streamlit application
├── Laptop_Price_Prediction.ipynb   # Jupyter notebook with full analysis
├── pipe.pkl                        # Trained model pipeline
├── df.pkl                          # Processed dataset
├── requirements.txt                # Python dependencies
├── .gitignore                      # Git ignore rules
└── README.md                       # Project documentation
```

## 🔧 Technical Details

### Model Architecture
- **Preprocessing**: ColumnTransformer with OneHotEncoder
- **Algorithm**: RandomForestRegressor
- **Parameters**:
  - `n_estimators=100`
  - `random_state=42`
  - `n_jobs=-1`

### Feature Engineering
- **PPI Calculation**: `sqrt(width² + height²) / screen_size`
- **Storage Combination**: Separate HDD and SSD inputs
- **Boolean Encoding**: Touchscreen and IPS as binary features

### Currency Conversion
- **Exchange Rate**: 1 EUR ≈ 90 INR (configurable)
- **Display**: Primary in INR, reference in EUR

## 📈 Model Comparison

Detailed analysis of different algorithms:

| Algorithm | Training Time | Prediction Time | Memory Usage | Accuracy |
|-----------|---------------|-----------------|--------------|----------|
| Random Forest | 2.3s | 0.05s | 15MB | ★★★★★ |
| Linear Regression | 0.1s | 0.01s | 2MB | ★★★☆☆ |
| Decision Tree | 0.8s | 0.02s | 5MB | ★★★★☆ |
| SVR | 8.7s | 0.3s | 25MB | ★★★☆☆ |

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

**Nikhil**
- GitHub: [@Nikhil2418](https://github.com/Nikhil2418)
- LinkedIn: [Connect with me](https://linkedin.com/in/nikhil-kumar-80aaa41aa)

## 🙏 Acknowledgments

- Dataset source: Kaggle Laptop Price Dataset
- Streamlit team for the amazing framework
- scikit-learn contributors for robust ML tools
- Open source community for inspiration

## 🔮 Future Enhancements

- [ ] Real-time currency conversion API
- [ ] Model retraining pipeline
- [ ] Advanced feature engineering
- [ ] Mobile-responsive design improvements
- [ ] Price trend analysis
- [ ] Comparative laptop recommendations

---

⭐ **Star this repository if you found it helpful!**

**Built with ❤️ using Python, scikit-learn, and Streamlit**
