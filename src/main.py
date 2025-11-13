import os
from eda import run_eda
from preprocessing import preprocess_data
from model_gbm import train_and_evaluate

def main():
    # Ensure folder structure exists
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    print("=== Step 1: Exploratory Data Analysis ===")
    run_eda(save_path="figures/")

    print("\n=== Step 2: Preprocessing ===")
    X_train, X_test, y_train, y_test = preprocess_data()

    print("\n=== Step 3: Model Training and Evaluation ===")
    train_and_evaluate(X_train, X_test, y_train, y_test, save_path="figures/")

    print("\nPipeline complete. Check the 'figures/' and 'data/processed/' folders for results.")

if __name__ == "__main__":
    main()
