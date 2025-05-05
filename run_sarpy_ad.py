import sys
sys.path.append('SARpy')
import SARpy
import operator
import os


if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Usage: python run_sarpy.py <classification_type> <val_file> <val_rules> <val_output>")
        sys.exit(1)

    classification_type = sys.argv[1]  # 'binary' or 'multiclass'
    val_file = sys.argv[2]
    val_rules = sys.argv[3]
    val_output = sys.argv[4]

    if not os.path.isfile(val_file):
        print("Error: Validation dataset file does not exist.")
        sys.exit(1)
    
    if not os.path.isfile(val_rules):
        print("Error: Validation rules file does not exist.")
        sys.exit(1)

    dataset_val = SARpy.loadDataset(val_file, ext="csv",  smilesKey="SMILES")
    rules_val = SARpy.loadSmarts(val_rules)
    pred_val = SARpy.predict(rules_val, dataset_val)
    SARpy.savePredictions(dataset_val, val_output)
