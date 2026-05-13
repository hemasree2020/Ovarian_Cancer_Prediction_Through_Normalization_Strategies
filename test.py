import pandas as pd
import numpy as np
import joblib
import warnings
import os
import glob
import shutil

warnings.filterwarnings('ignore')

def split_every_row_to_csv(source_file='Supplementary data 1.xlsx', output_folder='input_csvs'):
    """Reads the primary raw dataset and saves every single row as an individual CSV file."""
    print(f"--- Reading '{source_file}' and splitting every row into individual CSVs ---")
    
    # Clean previous test runs to ensure accuracy is based ONLY on current files
    if os.path.exists(output_folder):
        shutil.rmtree(output_folder)
    os.makedirs(output_folder, exist_ok=True)
    
    try:
        # Load the primary raw data
        df = pd.read_excel(source_file)
    except Exception as e:
        print(f"Error loading Excel: {e}")
        return False
        
    total_rows = len(df)
    print(f"Found {total_rows} rows. Generating files...")

    for index, row in df.iterrows():
        single_row_df = pd.DataFrame([row])
        file_path = os.path.join(output_folder, f'patient_record_{index + 1}.csv')
        single_row_df.to_csv(file_path, index=False)
        
        if (index + 1) % 100 == 0 or (index + 1) == total_rows:
            print(f"   Progress: {index + 1}/{total_rows} files created.")
            
    print(f"--- Successfully generated {total_rows} CSV files in '{output_folder}/' ---\n")
    return True

def run_batch_inference(input_folder='input_csvs', output_folder='output_predictions'):
    """Loads CSV files from an input folder, processes them, and saves results to an output folder."""
    print(f"--- Starting Batch Inference ---")
    
    if os.path.exists(output_folder):
        shutil.rmtree(output_folder)
    os.makedirs(output_folder, exist_ok=True)

    # Load artifacts once
    try:
        scaler = joblib.load('minmax_scaler.pkl')
        selected_features = joblib.load('selected_features_d1.pkl')
        stacking_model = joblib.load('best_stacking_model_d1.pkl')
        bagged_svm_model = joblib.load('best_bagged_svm_d1.pkl')
        print("Successfully loaded models and preprocessing artifacts.")
    except FileNotFoundError as e:
        print(f"Error loading artifacts: {e}")
        return

    csv_files = sorted(glob.glob(os.path.join(input_folder, '*.csv')))
    
    if not csv_files:
        print(f"\nNo CSV files found in '{input_folder}'.")
        return

    print(f"Processing {len(csv_files)} individual files...\n")

    # Accuracy tracking
    total_processed = 0
    stacking_correct = 0
    bagged_svm_correct = 0

    # Determine Target Mapping from user input and model training:
    # Supplementary Data 1 Target is likely 'TYPE'
    # User defined for Data 5: 0 = OC (Cancer), 1 = BOT (Benign)
    # Model training mapped: Cancer -> 1, Benign -> 0

    for test_file in csv_files:
        base_name = os.path.basename(test_file)
        
        try:
            df = pd.read_csv(test_file)
        except Exception:
            continue
        
        # Target logic (Adjusted for standard Cancer=1 mapping)
        y_actual_val = None
        actual_label_text = "Unknown"
        
        # Check for 'TYPE' or other common target names in raw data
        target_col = 'TYPE' if 'TYPE' in df.columns else None
        
        if target_col:
            val = df[target_col].iloc[0]
            # Mapping based on typical dataset orientation (0=Cancer, 1=Benign)
            y_actual_val = 1 if val == 0 else 0
            actual_label_text = 'Ovarian Cancer' if y_actual_val == 1 else 'Benign'

        # Preprocess features to match exactly what the scaler saw
        expected_features = scaler.feature_names_in_
        X_raw = pd.DataFrame(columns=expected_features)
        
        # Fill data from CSV into expected columns
        for col in expected_features:
            if col in df.columns:
                X_raw.loc[0, col] = df[col].iloc[0]
            else:
                X_raw.loc[0, col] = 0
        
        X_raw = X_raw.apply(pd.to_numeric, errors='coerce').fillna(0)

        # Scale and Select
        X_scaled = pd.DataFrame(scaler.transform(X_raw), columns=expected_features)
        X_final = X_scaled[selected_features]
        
        # Predict
        stacking_preds = stacking_model.predict(X_final)[0]
        bagged_svm_preds = bagged_svm_model.predict(X_final)[0]
        
        # Results Mapping
        stacking_text = 'Ovarian Cancer' if stacking_preds == 1 else 'Benign'
        bagged_svm_text = 'Ovarian Cancer' if bagged_svm_preds == 1 else 'Benign'

        # Update Accuracy Counters
        if y_actual_val is not None:
            total_processed += 1
            if stacking_preds == y_actual_val:
                stacking_correct += 1
            if bagged_svm_preds == y_actual_val:
                bagged_svm_correct += 1

        # Save individual result
        results_df = pd.DataFrame({
            'Actual Label': [actual_label_text],
            'Stacking Result': [stacking_text],
            'Bagged SVM Result': [bagged_svm_text]
        })
        
        output_df = pd.concat([results_df, X_raw], axis=1)
        output_filepath = os.path.join(output_folder, f"prediction_{base_name}")
        output_df.to_csv(output_filepath, index=False)

    # Final Accuracy Report
    if total_processed > 0:
        stacking_acc = (stacking_correct / total_processed) * 100
        svm_acc = (bagged_svm_correct / total_processed) * 100
        print("\n" + "="*50)
        print("OVERALL BATCH ACCURACY REPORT (Data 1)")
        print("="*50)
        print(f"Total Files Processed: {total_processed}")
        print(f"Stacking Classifier:  {stacking_acc:.2f}% ({stacking_correct}/{total_processed})")
        print(f"Bagged SVM:           {svm_acc:.2f}% ({bagged_svm_correct}/{total_processed})")
        print("="*50)
    else:
        print("\nBatch Processing Complete. Target column not found for accuracy.")

    print(f"\nDetailed individual results saved in '{output_folder}/'")

if __name__ == "__main__":
    # Now taking inputs from the 1st dataset (Raw Data)
    test_data_source = 'Supplementary data 1.xlsx'
    
    if split_every_row_to_csv(source_file=test_data_source):
        run_batch_inference()
