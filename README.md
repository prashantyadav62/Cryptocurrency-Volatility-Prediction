# Cryptocurrency Volatility Prediction

This project implements a Machine Learning pipeline to predict the future volatility of cryptocurrencies.

## 📂 Project Structure
- `data/`: Raw and processed data.
- `src/`: Source code for data collection, processing, training, and EDA.
- `app/`: Streamlit web application.
- `docs/`: Documentation and Reports.
- `model_artifacts/`: Saved models and scalers.

## 🚀 How to Run

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Data Collection**:
   ```bash
   python src/data_collection.py
   ```

3. **Preprocessing**:
   ```bash
   python src/preprocessing.py
   ```

4. **Train Model**:
   ```bash
   python src/train_model.py
   ```
   *Metrics and plots will be saved to `model_artifacts/`*

5. **Generate EDA Report**:
   ```bash
   python src/eda.py
   ```
   *Check `docs/EDA_Report.md`*

6. **Run Web App**:
   ```bash
   streamlit run app/app.py
   ```

## 📊 Documentation
Check the `docs/` folder for:
- [High Level Design](docs/HLD.md)
- [Low Level Design](docs/LLD.md)
- [Pipeline Architecture](docs/Pipeline_Architecture.md)
- [Final Report](docs/Final_Report.md)
