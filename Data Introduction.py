# ---------------------------
# Module Imports & Configuration
# ---------------------------
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import hashlib
import warnings

warnings.filterwarnings("ignore")

# ---------------------------
# Data Loading & Integration
# ---------------------------
# Load initial molecular dataset
initial_data = pd.read_csv("initial_dataset.csv",
                           usecols=["SMILES", "MolWt", "LogP", "TPSA", "F_Count", "Ring_Flag"])

# Load filtered training set with DFT properties
filtered_training = pd.read_csv("filtered_training_set.csv",
                                dtype={"Li_Binding_Energy": np.float32,
                                       "Dipole_Moment": np.float16})

# Merge datasets
merged_data = pd.merge(
    initial_data,
    filtered_training[["SMILES", "Li_Binding_Energy", "Dipole_Moment"]],
    on="SMILES",
    how="inner"
).drop_duplicates(subset="SMILES").reset_index(drop=True)


# ---------------------------
# Molecular Descriptor Calculation
# ---------------------------
def compute_molecular_features(smiles):
    """Calculate essential molecular descriptors"""
    mol = Chem.MolFromSmiles(smiles)
    if not mol: return None

    return {
        "ExactMass": Descriptors.ExactMolWt(mol),
        "CrippenLogP": Chem.Crippen.MolLogP(mol),
        "TPSA": Chem.rdMolDescriptors.CalcTPSA(mol),
        "HBD": Lipinski.NumHDonors(mol),
        "HBA": Lipinski.NumHAcceptors(mol),
        "RotatableBonds": Lipinski.NumRotatableBonds(mol)
    }


# Generate descriptor matrix
descriptor_df = merged_data["SMILES"].progress_apply(
    compute_molecular_features
).apply(pd.Series)

# ---------------------------
# Data Validation & Cleaning
# ---------------------------
# Merge descriptors with original data
full_dataset = pd.concat([merged_data, descriptor_df], axis=1)

# Molecular validity checks
valid_mask = (
        (full_dataset["ExactMass"].between(50, 500)) &
        (full_dataset["CrippenLogP"].between(-2, 5)) &
        (full_dataset["TPSA"] > 40) &
        (full_dataset["F_Count"] >= 0) &
        (full_dataset["Li_Binding_Energy"] < 0)
)
cleaned_data = full_dataset[valid_mask].copy()

# ---------------------------
# Feature Engineering
# ---------------------------
cleaned_data["Fluorine_Ratio"] = cleaned_data["F_Count"] / cleaned_data["ExactMass"] * 100
cleaned_data["Polarity_Index"] = cleaned_data["TPSA"] * cleaned_data["Dipole_Moment"]
cleaned_data["Ring_Enhanced"] = cleaned_data["Ring_Flag"] * cleaned_data["TPSA"]

# ---------------------------
# Data Normalization
# ---------------------------
scaler = StandardScaler()
numerical_features = ["ExactMass", "CrippenLogP", "TPSA", "Li_Binding_Energy"]
cleaned_data[numerical_features] = scaler.fit_transform(cleaned_data[numerical_features])


# ---------------------------
# Dataset Version Control
# ---------------------------
def generate_data_hash(df):
    """Generate MD5 hash for dataset integrity check"""
    return hashlib.md5(pd.util.hash_pandas_object(df).values).hexdigest()


print(f"\nDataset Integrity Hashes:")
print(f"Raw Data: {generate_data_hash(merged_data)}")
print(f"Cleaned Data: {generate_data_hash(cleaned_data)}")

# ---------------------------
# Data Splitting
# ---------------------------
train_df, temp_df = train_test_split(
    cleaned_data,
    test_size=0.3,
    stratify=pd.qcut(cleaned_data["Li_Binding_Energy"], 5),
    random_state=42
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    stratify=pd.qcut(temp_df["Polarity_Index"], 3),
    random_state=42
)

# ---------------------------
# Data Persistence
# ---------------------------
train_df.to_parquet("train_dataset.parquet")
val_df.to_parquet("validation_dataset.parquet")
test_df.to_csv("holdout_test_set.csv", index=False)

# ---------------------------
# Execution Report
# ---------------------------
print(f"\nData Processing Summary:")
print(f"Initial Records: {len(initial_data):,}")
print(f"Filtered Training Records: {len(filtered_training):,}")
print(f"Merged Dataset: {len(merged_data):,}")
print(f"Cleaned Dataset: {len(cleaned_data):,}")
print(f"\nFinal Split Sizes:")
print(f"Training: {len(train_df):,} ({len(train_df) / len(cleaned_data):.1%})")
print(f"Validation: {len(val_df):,} ({len(val_df) / len(cleaned_data):.1%})")
print(f"Testing: {len(test_df):,} ({len(test_df) / len(cleaned_data):.1%})")
