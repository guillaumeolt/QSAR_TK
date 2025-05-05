# QSAR TK: ADME Property Prediction Tool for VDss and Oral Bioavailability

## Overview

QSAR is a command-line tool for predicting important pharmacokinetic properties of drug-like compounds based on their molecular structure. The tool currently supports predictions for:

- **Volume of Distribution at Steady State (VDss)**
- **Oral Bioavailability**

Each property can be predicted using different prediction types:
- **Regression**: Numerical value prediction
- **Binary Classification**: Yes/No or High/Low categorization [Oral Bioavailability : 50% Threshold; VDss : 1 L/Kg Threshold]
- **Multiclass Classification**: Categorization into multiple classes [Oral Bioavailability : 30% and 60% Thresholds; VDss : 0.6 and 5 L/Kg Thresholds]

## Features

- Simple command-line interface for quick predictions
- Multiple prediction modes (regression, binary classification, multiclass)
- Support for different machine learning algorithms (Random Forest, CatBoost, Chemprop)
- Applicability Domain assessment using:
  - 3 Nearest Neighbor (NN) similarity-based approach
  - SARpy structural alert-based approach
- Output in CSV format for easy integration with other tools

## Available models

- VDss:
    - Regression: **R-RF**
    - Classification: **BC-Chemprop**
    - Multiclass: **MC-Chemprop**
- Oral Bioavailability:
    - Regression: **R-CatBoost**
    - Classification: **BC-CatBoost**
    - Multiclass: **MC-CatBoost**

## Installation

### Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/pharmapred.git
   cd pharmapred
   ```

2. Create and activate conda virtual environment:
   ```bash
   conda env create -f environment.yml
   conda activate env-qsar
   ```

3. (Optional) Create conda virtual environment to support Applicability Domain (AD):
   ```bash
   conda env create -f environment_chemprop.yml
   conda env create -f environment_sarpy.yml
   ```
   This will create two conda environment named `SARpy`  that will be used during the applicability domain generation and `chemprop` that is needed for VDss classification and multiclass prediction.


## Usage

The basic command structure is:

```bash
python predict.py --smi SMILES_STRING --model MODEL_NAME --prediction_type PREDICTION_TYPE [OPTIONS]
```

### Required Arguments

- `--smi`: SMILES string of the compound to predict
- `--model`: Model to use for prediction (`vdss` or `oral_bioavailability`)
- `--prediction_type`: Prediction to use for prediction (`regression` or `classification` or `multiclass`). Default is `regression`.

### Optional Arguments

- `--output`: Output file name for results. Default is `results.csv`.
- `--training_data`: Path to training data for applicability domain calculation. Default is `data/`.

### Examples

1. Predict VDss as a numerical value:
   ```bash
   python run_qsar.py --smi 'CC(C1=CC=C(C=C1)CC2CCCC2=O)C(=O)O' --model vdss --prediction_type regression
   ```

2. Predict oral bioavailability using binary classification:
   ```bash
   python predict.py --smi "CC(=O)OC1=CC=CC=C1C(=O)O" --model oral_bioavailability --prediction_type classification
   ```

3. Predict VDss with multiclass classification and save results to a custom file:
   ```bash
   python predict.py --smi "CC(=O)OC1=CC=CC=C1C(=O)O" --model vdss --prediction_type multiclass --output my_results.csv
   ```

## Output

Results are saved to the specified output file (default: `results.csv`) and also displayed in the console. The output includes:

- SMILES string
- Selected model
- Prediction type
- Predicted value/class
- Applicability Domain information:
  - 3-NN-based domain assessment (in/out of domain)
  - NN similarity score
  - SARpy-based domain assessment (in/out of domain)
  - SARpy Log Ratio score

## Technical Details

### Molecular Representation

The tool uses Mordred descriptors and Morgan fingerprints (ECFP) for molecule similarity (3-NN AD approach), depending on the model:

- Models with descriptor files use specific Mordred descriptors
- Chemprop models use their internal representation

### Applicability Domain

Two different approaches are used to assess if a new molecule is within the applicability domain:

1. **3-Nearest Neighbor (NN)**: Calculates mean fingerprint tanimoto similarity of the 3 most similar chemicals in the training set
2. **SARpy**: Uses structural alerts to determine if the molecule contains known structural alert and the associated alert is aassociated with a high Log Ratio Threshold


## License

[Specify license information here]

## Citation

For more details see:

*QSAR models for Oral Bioavailability and volume of distribution and their application to the mapping of the TK space of Endocrine Disruptors*
