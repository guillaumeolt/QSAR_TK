import os
import argparse
import pandas as pd
import numpy as np
import pickle
import subprocess
import tempfile
import json
from catboost import CatBoostRegressor, CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import DataStructs
import joblib
from mordred import Calculator, descriptors

# Define the path to the models
dict_path_models = {
    "vdss": {
        "regression" : {
            "model_algorithm": "RF",
            "model_path": "models/VDss/VDss_R-RF.sav",
            "model_name": "VDss_R-RF",
            "model_type": "regression",
            "descriptors_path": "models/VDss/vdss_descriptors.txt",
            "threshold_3NN": 0.34,
            "threshold_sarpy": 2.40
        },
        "classification": {
            "model_algorithm": "Chemprop", 
            "model_path": "models/VDss/VDss_BC-Chemprop",
            "model_name": "VDss_BC-Chemprop",
            "model_type": "classification",
            "descriptors_path": None,
            "threshold_3NN": 0.34,
            "threshold_sarpy": 2.40
        },
        "multiclass": {
            "model_algorithm": "Chemprop",
            "model_path": "models/VDss/VDss_MC-Chemprop",
            "model_name": "VDss_MC-Chemprop",
            "model_type": "multiclass",
            "descriptors_path": None,
            "threshold_3NN": 0.34,
            "threshold_sarpy": 2.40
        }
    },
    "oral_bioavailability": {
        "regression" : {
            "model_algorithm": "CatBoost",
            "model_path": "models/oral_bioavailability/oral_bioavailability_R-CatBoost.sav",
            "model_name": "oral_bioavailability_R-CatBoost",
            "model_type": "regression",
            "descriptors_path": "models/oral_bioavailability/oral_bioavailability_descriptors_R.txt",
            "threshold_3NN": 0.35,
            "threshold_sarpy": 1.90
        },
        "classification": {
            "model_algorithm": "CatBoost",
            "model_path": "models/oral_bioavailability/oral_bioavailability_BC-CatBoost.sav",
            "model_name": "oral_bioavailability_BC-CatBoost",
            "model_type": "classification",
            "descriptors_path": "models/oral_bioavailability/oral_bioavailability_descriptors_BC.txt",
            "threshold_3NN": 0.35,
            "threshold_sarpy": 1.90
        },
        "multiclass": {
            "model_algorithm": "CatBoost",
            "model_path": "models/oral_bioavailability/oral_bioavailability_MC-CatBoost.sav",
            "model_name": "oral_bioavailability_MC-CatBoost",
            "model_type": "multiclass",
            "descriptors_path": "models/oral_bioavailability/oral_bioavailability_descriptors_MC.txt",
            "threshold_3NN": 0.35,
            "threshold_sarpy": 1.90
        }
    }
}

def compute_mordred_descriptors(smiles):
    """Compute Mordred descriptors for a SMILES string"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        # Calculate 2D descriptors (faster and more reliable than 3D)
        calc = Calculator(descriptors, ignore_3D=True)
        
        # Calculate descriptors
        result = calc(mol)
        # Convert to dictionary
        descriptors_dict = {str(d): result[d] for d in calc.descriptors}
                
        return descriptors_dict
    
    except Exception as e:
        print(f"Error computing Mordred descriptors: {e}")
        return None

def load_descriptors_list(descriptors_path):
    """Load list of descriptors from a txt file"""
    return pd.read_csv(descriptors_path, header=None)[0].tolist()

def prepare_features_for_model(smiles, descriptors_list):
    """Prepare features for model prediction based on the required descriptors"""
    # Compute all Mordred descriptors
    all_descriptors = compute_mordred_descriptors(smiles)
    if all_descriptors is None:
        return None
    
    # Filter descriptors based on the list
    features = []
    for desc_name in descriptors_list:
        if desc_name in all_descriptors:
            # Handle None/NaN values
            value = all_descriptors[desc_name]
            if value is None or pd.isna(value) or np.isinf(value):
                print(f"Descriptor {desc_name} is None or invalid, using default value.")
                value = 0.0  # Replace with a default value
            features.append(value)
        else:
            # If descriptor is missing, add a default value
            print(f"Descriptor {desc_name} not found, using default value.")
            features.append(0.0)
    return pd.DataFrame([features], columns=descriptors_list)

def smiles_to_fp(smiles, radius=2, n_bits=2048):
    """Convert a SMILES string to a Morgan fingerprint bit vector."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)

def calculate_similarity(fps1, fps2):
    """Compute Tanimoto similarity matrix between two lists of RDKit fingerprints."""
    similarity_matrix = [
        [DataStructs.TanimotoSimilarity(fp1, fp2) for fp2 in fps2]
        for fp1 in fps1
    ]
    return similarity_matrix
def calculate_nn_ad(smiles, training_data_path='data/training_data.csv', n_neighbors=3, threshold=0.6):
    """Calculate applicability domain using nearest neighbors approach"""
    # Load training data
    try:
        training_data = pd.read_csv(training_data_path, sep='\t')
        training_smiles = training_data['SMILE_CANONIQUE'].tolist()
        
        # Convert to fingerprints
        fp_query = smiles_to_fp(smiles)
        if fp_query is None:
            return False, 0
        
        fp_training = [smiles_to_fp(s) for s in training_smiles]
        fp_training = [fp for fp in fp_training if fp is not None]
        
        # Calculate similarities

        similarities = calculate_similarity([fp_query], fp_training)[0]
        # Get average of top n similarities
        if len(similarities) < n_neighbors:
            return False, 0
        
        top_n_similarities = sorted(similarities, reverse=True)[:n_neighbors]
        avg_similarity = sum(top_n_similarities) / n_neighbors
        
        return avg_similarity >= threshold, avg_similarity
    
    except Exception as e:
        print(f"Error calculating NN-AD: {e}")
        return False, 0

def predict_with_chemprop(smiles, model_path, prediction_type):
    """Run prediction with Chemprop using a Conda environment."""
    # Create temporary input CSV file
    with tempfile.NamedTemporaryFile(mode='w+', suffix='.csv', delete=False) as temp_input:
        temp_input.write("smiles\n")
        temp_input.write(f"{smiles}\n")
        temp_input_path = temp_input.name
    # Create temporary output CSV file
    with tempfile.NamedTemporaryFile(mode='w+', suffix='.csv', delete=False) as temp_output:
        temp_output_path = temp_output.name
    try:
        # Build the command using conda run
        cmd = [
            "conda", "run",
            "-n", "chemprop",
            "chemprop_predict",
            "--test_path", temp_input_path,
            "--preds_path", temp_output_path,
            "--checkpoint_dir", model_path,
            "--features_generator", "rdkit_2d_normalized",
            "--no_features_scaling",
            "--no_cuda"
        ]

        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True
        )
        
        # Read the predictions
        predictions = pd.read_csv(temp_output_path)

        # Clean up temporary files
        os.unlink(temp_input_path)
        os.unlink(temp_output_path)

        if prediction_type == "classification":
            return 1 if float(predictions.iloc[0, 1]) > 0.5 else 0, float(predictions.iloc[0, 1])
        else:  # multiclass
            class_probs = predictions.iloc[0].values[1:]  # Skip the first column (SMILES)
            return class_probs.tolist(), int(np.argmax(class_probs))
    
    except subprocess.CalledProcessError as e:
        print(f"Error running chemprop: {e}")
        print("chemprop STDOUT:\n", e.stdout)
        print("chemprop STDERR:\n", e.stderr)
        os.unlink(temp_input_path)
        if os.path.exists(temp_output_path):
            os.unlink(temp_output_path)
        return None

def load_model(model_config):
    """Load the model based on the configuration"""
    algorithm = model_config["model_algorithm"]
    model_path = model_config["model_path"]
    model_type = model_config["model_type"]
    
    if algorithm == "Chemprop":
        # For Chemprop models, we just return the path as they're handled differently
        return model_path, None
    
    # For scikit-learn or CatBoost models, load them directly
    try:
        # Load the list of descriptors if available
        descriptors_list = None
        # if model_config["descriptors_path"] not none
        if model_config["descriptors_path"] is not None:
            descriptors_list = load_descriptors_list(model_config["descriptors_path"])
        if algorithm == "RF":
            # Use pickle for RF models
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            return model, descriptors_list
        elif algorithm == "CatBoost":
            # Initialize the appropriate CatBoost model type
            if model_type == "regression":
                model = CatBoostRegressor()
            elif model_type in ["classification", "multiclass"]:
                model = CatBoostClassifier()
            else:
                raise ValueError(f"Unsupported model type for CatBoost: {model_type}")
            
            model.load_model(model_path)
            return model, descriptors_list
        else:
            raise ValueError(f"Unsupported model algorithm: {algorithm}")
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None

def run_sarpy_ad(smiles, model_path, prediction_type, threshold=2):
    """Run SARpy applicability domain check"""
    # Create temporary input CSV file
    with tempfile.NamedTemporaryFile(mode='w+', suffix='.csv', delete=False) as temp_input:
        temp_input.write("SMILES\n")
        temp_input.write(f"{smiles}\n")
        temp_input_path = temp_input.name
    # Create temporary output CSV file
    with tempfile.NamedTemporaryFile(mode='w+', suffix='.csv', delete=False) as temp_output:
        temp_output_path = temp_output.name
    try:
        # Build the command using conda run
        cmd = [ #python run_sarpy.py <classification_type> <val_file> <val_rules> <val_output>
            "conda", "run",
            "-n", "SARpy", "python",
            "run_sarpy_ad.py",
            prediction_type,
            temp_input_path,
            model_path,
            temp_output_path
        ]

        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True
        )
        # Read the predictions
        predictions = pd.read_csv(temp_output_path, sep='\t')
        # Clean up temporary files
        os.unlink(temp_input_path)
        os.unlink(temp_output_path)
        return 1 if float(predictions.iloc[0, 2]) > threshold else 0, float(predictions.iloc[0, 2]), predictions.iloc[0, 3]
    except subprocess.CalledProcessError as e:
        print(f"Error running chemprop: {e}")
        print("sarpy STDOUT:\n", e.stdout)
        print("sarpy STDERR:\n", e.stderr)
        os.unlink(temp_input_path)
        if os.path.exists(temp_output_path):
            os.unlink(temp_output_path)
        return None

def main():
    parser = argparse.ArgumentParser(description='Start the prediction API server')
    parser.add_argument('--smi', type=str, required=True,
                        help='SMILES string of the compound to predict')
    parser.add_argument('--model', type=str, required=True,
                        choices=['vdss', 'oral_bioavailability'],
                        help='Model to use for prediction')
    parser.add_argument('--prediction_type', type=str, default='regression',
                        choices=['regression', 'classification', 'multiclass'],
                        help='Type of prediction to perform among regression, classification, or multiclass')
    parser.add_argument('--output', type=str, default='results.csv',
                        help='Output file name')
    parser.add_argument('--training_data', type=str, default='data/',
                        help='Path to training data for AD calculation')
    args = parser.parse_args()
    
    # Check if the SMILES is valid
    mol = Chem.MolFromSmiles(args.smi)
    if mol is None:
        print(f"Error: Invalid SMILES string: {args.smi}")
        return
    
    # Get model configuration
    if args.model not in dict_path_models:
        print(f"Error: Model '{args.model}' not found. Available models: {list(dict_path_models.keys())}")
        return
    
    if args.prediction_type not in dict_path_models[args.model]:
        print(f"Error: Prediction type '{args.prediction_type}' not available for model '{args.model}'")
        return
    
    model_config = dict_path_models[args.model][args.prediction_type]
    
    # Load the model
    model, descriptors_list = load_model(model_config)
    if model is None:
        print("Error: Failed to load model")
        return
    
    # Prepare input for prediction
    smiles = args.smi
    
    # Calculate 3NN-AD
    if args.model == "vdss":
        training_data_path = os.path.join(args.training_data, "vdss_training_data.csv")
    else:
        if args.prediction_type == "regression":
            training_data_path = os.path.join(args.training_data, "oral_bioavailability_training_data_R.csv")
        elif args.prediction_type == "classification":
            training_data_path = os.path.join(args.training_data, "oral_bioavailability_training_data_BC.csv")
        else:
            training_data_path = os.path.join(args.training_data, "oral_bioavailability_training_data_MC.csv")
    in_domain_nn, similarity_nn = calculate_nn_ad(smiles, training_data_path=training_data_path, threshold=model_config["threshold_3NN"])
    
    # Calculate SARpy-AD
    if args.model == "vdss":
        sarpy_model_path = "models/VDss/vdss_sarpy_ruleset_MC.txt"
    else:
        sarpy_model_path = "models/oral_bioavailability/oral_bioavailability_sarpy_ruleset_MC.txt"
    in_domain_sarpy, confidence_sarpy, rule_sarpy = run_sarpy_ad(smiles, sarpy_model_path, args.prediction_type, threshold=model_config["threshold_sarpy"])
    
    # Make prediction
    prediction = None
    pred_prob = None
    
    if model_config["model_algorithm"] == "Chemprop":
        prediction, pred_prob = predict_with_chemprop(smiles, model, args.prediction_type)
    else:
        # For RF and CatBoost models
        #fp = smiles_to_fp(smiles)
        dt_descriptors = prepare_features_for_model(smiles, descriptors_list)
        if dt_descriptors is None:
            print("Error: Could not generate descriptors from SMILES")
            return
        
        if args.prediction_type == "regression":
            # Regression prediction is straightforward for both RF and CatBoost
            prediction = model.predict(dt_descriptors)[0]
            if args.model == "vdss": # VERY IMPORTANT TO TRANSFORM THE PREDICTION TO EXPONENTIAL
                prediction = (np.exp(prediction), "NA")
        elif args.prediction_type == "classification":
            # Binary classification
            if model_config["model_algorithm"] == "CatBoost":
                pred_probs = model.predict_proba(dt_descriptors)[0]   # e.g., [0.2, 0.8]
                prediction = model.predict(dt_descriptors)[0]         # e.g., 1
                pred_prob = pred_probs[int(prediction)]    # get probability for class 1
                prediction = (int(prediction), pred_prob)
        else:  # multiclass
            if model_config["model_algorithm"] == "RF":
                # RandomForest multiclass
                pred_probs = model.predict_proba(dt_descriptors)[0]
                pred_prob = np.max(pred_probs)
                prediction = (pred_probs.tolist(), np.argmax(pred_probs))
            elif model_config["model_algorithm"] == "CatBoost":
                # CatBoost multiclass
                pred_probs = model.predict_proba(dt_descriptors)[0]
                pred_prob = np.argmax(pred_probs)
                prediction = (pred_probs.tolist(), np.argmax(pred_probs))
    
    # Prepare results
    results = {
        "SMILES": smiles,
        "Model": args.model,
        "Model_Name": model_config["model_name"],
        "Prediction_Type": args.prediction_type,
        "Prediction": prediction,
        "Probability": pred_prob,
        "In_Domain_NN": in_domain_nn,
        "Similarity_NN": similarity_nn,
        "In_Domain_SARpy": in_domain_sarpy,
        "Confidence_LR_SARpy": confidence_sarpy
    }
    
    # Convert to DataFrame
    results_df = pd.DataFrame([results])
    
    # Write to file
    results_df.to_csv(args.output, index=False)
    print(f"Results saved to {args.output}")
    
    # Print results to console
    if args.prediction_type == "regression":
        print(f"Predicted value: {prediction}")
    elif args.prediction_type == "classification":
        pred_class, probs = prediction, pred_prob
        print(f"Predicted class: {pred_class}")
        print(f"Probability: {probs:.4f}")
    else:  # multiclass
        pred_class, probs = prediction, pred_prob
        print(f"Predicted class: {pred_class}")
        print(f"Class probabilities: {probs}")
    
    print(f"Applicability Domain (NN): {'In domain' if in_domain_nn else 'Out of domain'} (similarity: {similarity_nn:.4f})")
    print(f"Applicability Domain (SARpy): {'In domain' if in_domain_sarpy else 'Out of domain'} (LR Ratio: {confidence_sarpy:.4f}; Srtuctural Alert: {rule_sarpy})")

if __name__ == '__main__':
    main()