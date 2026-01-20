# Customer Pulse: Churn Predictor

A sophisticated machine learning application with a premium glassmorphism UI that predicts customer churn risk for telecom companies. Built with Streamlit and featuring a dark fintech-inspired design.

![Python](https://img.shields.io/badge/python-v3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/streamlit-v1.0+-red.svg)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-latest-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## Features

- **Premium UI/UX**: Dark glassmorphism design with animated backgrounds and smooth interactions
- **Machine Learning Predictions**: Logistic regression model trained on telecom customer data
- **Real-time Analysis**: Instant churn probability calculation with risk assessment
- **Professional Interface**: Clean, modern design suitable for enterprise use
- **Responsive Design**: Optimized for desktop and tablet viewing

## Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/customer-churn-predictor.git
   cd customer-churn-predictor
   ```

2. **Create and activate virtual environment**
   ```bash
   python -m venv .venv
   
   # On Windows
   .venv\Scripts\activate
   
   # On macOS/Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install streamlit pandas scikit-learn joblib numpy
   ```

4. **Run the application**
   ```bash
   streamlit run app.py
   ```

The app will open in your browser at `http://localhost:8501`

## Model Training

To retrain the model with your own data:

1. **Ensure your dataset follows the expected format** (see Data Format section)

2. **Run the training script**
   ```bash
   python train.py
   ```

This will generate a new `churn_model.pkl` file with the trained model.

## Project Structure

```
customer-churn-predictor/
├── app.py                                    # Main Streamlit application
├── train.py                                  # Model training script
├── churn_model.pkl                          # Trained ML model
├── WA_Fn-UseC_-Telco-Customer-Churn.csv    # Training dataset
├── README.md                                # Project documentation
└── .venv/                                   # Virtual environment
```

## Data Format

The model expects the following customer features:

### Input Features
- **Tenure**: Number of months the customer has stayed with the company
- **Monthly Charges**: The amount charged to the customer monthly
- **Total Charges**: The total amount charged to the customer
- **Gender**: Customer's gender (Male/Female)
- **Partner**: Whether the customer has a partner (Yes/No)
- **Dependents**: Whether the customer has dependents (Yes/No)
- **Contract**: The contract term (Month-to-month/One year/Two year)
- **Internet Service**: Internet service provider (DSL/Fiber optic/No)
- **Online Security**: Whether online security is enabled
- **Tech Support**: Whether tech support is enabled
- **Payment Method**: Payment method used
- **Paperless Billing**: Whether paperless billing is enabled

### Output
- **Churn Probability**: Percentage likelihood of customer churning
- **Risk Level**: HIGH RISK (≥30%) or Low Risk (<30%)
- **Recommendation**: Suggested action based on risk level

## UI Features

### Design Elements
- **Background**: Professional gradient from Deep Slate Blue to Void Black
- **Glass Cards**: Frosted carbon appearance with backdrop blur effects
- **Interactive Elements**: Electric teal accents with smooth hover animations
- **Typography**: Clean Inter font with proper hierarchy
- **Animations**: Subtle glowing orb and gradient mesh effects

### User Experience
- **Intuitive Form**: Organized two-column layout for easy data entry
- **Real-time Feedback**: Immediate visual feedback on form interactions
- **Clear Results**: Color-coded risk assessment with actionable recommendations
- **Professional Metrics**: Clean display of probability scores

## Technical Details

### Machine Learning Pipeline
- **Algorithm**: Logistic Regression with L2 regularization
- **Preprocessing**: StandardScaler for numerical features, OneHotEncoder for categorical
- **Features**: 19 customer attributes processed through scikit-learn pipeline
- **Performance**: Optimized for binary classification (churn vs. no churn)

### Technology Stack
- **Frontend**: Streamlit with custom CSS styling
- **Backend**: Python with pandas for data processing
- **ML Framework**: scikit-learn for model training and prediction
- **Deployment**: Local hosting with option for cloud deployment

## Usage Examples

### Basic Prediction
1. Launch the application
2. Fill in customer details in the form
3. Click "PREDICT CHURN RISK"
4. View results with probability percentage and recommendations

### Batch Processing
For processing multiple customers, modify the `app.py` to accept CSV uploads or integrate with your existing customer database.

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## Acknowledgments

- Dataset sourced from Kaggle's Telco Customer Churn dataset
- UI/UX inspired by modern fintech applications
- Built with the amazing Streamlit framework

