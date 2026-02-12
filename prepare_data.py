"""
Script to prepare train/test data from heart.csv and save as .npy files.
Run this script once to generate the data files needed by the Streamlit app.
"""

from utils.data_utils import prepare_train_test_data, save_train_test_data

if __name__ == "__main__":
    print("Loading heart disease dataset...")
    
    # Prepare train/test split
    X_train, X_test, y_train, y_test = prepare_train_test_data(
        csv_path="data/heart.csv",
        test_size=0.2,
        random_state=42
    )
    
    print(f"\nDataset split:")
    print(f"  Training samples: {X_train.shape[0]}")
    print(f"  Test samples: {X_test.shape[0]}")
    print(f"  Features: {X_train.shape[1]}")
    
    # Save as .npy files
    print("\nSaving data files...")
    save_train_test_data(X_train, y_train, X_test, y_test)
    
    print("\nData preparation complete!")
