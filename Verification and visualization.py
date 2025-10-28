# ---------------------------
# Validation Imports
# ---------------------------
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# ---------------------------
# Load Pre-trained QSAR Models
# ---------------------------
conductivity_model = tf.keras.models.load_model('conductivity_predictor.h5')
thermal_model = RandomForestRegressor().read('thermal_stability.joblib')


# ---------------------------
# Generated Molecule Validation
# ---------------------------
class ElectrolyteValidator:
    def __init__(self):
        self.scaler = StandardScaler()
        self.fp_length = 2048
        self.fp_radius = 3

    def _morgan_fingerprint(self, smiles):
        mol = Chem.MolFromSmiles(smiles)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, self.fp_radius, self.fp_length)
        arr = np.zeros((1,))
        DataStructs.ConvertToNumpyArray(fp, arr)
        return arr

    def predict_conductivity(self, smiles_list):
        fps = np.array([self._morgan_fingerprint(s) for s in smiles_list])
        return conductivity_model.predict(self.scaler.fit_transform(fps))

    def predict_thermal_stability(self, smiles_list):
        features = []
        for s in smiles_list:
            mol = Chem.MolFromSmiles(s)
            features.append([
                Descriptors.MolWt(mol),
                Descriptors.NumRotatableBonds(mol),
                Descriptors.TPSA(mol),
                Descriptors.NumHalogens(mol)
            ])
        return thermal_model.predict(features)

    def validate_molecules(self, generated_smiles, conditions):
        # Initial Filtering
        valid_mols = [s for s in generated_smiles if Chem.MolFromSmiles(s)]

        # Property Prediction
        cond_pred = self.predict_conductivity(valid_mols)
        thermal_pred = self.predict_thermal_stability(valid_mols)

        # Experimental Comparison
        exp_data = val_df[val_df['SMILES'].isin(valid_mols)]

        results = []
        for smi, cond, therm in zip(valid_mols, cond_pred, thermal_pred):
            match = exp_data[exp_data['SMILES'] == smi]
            if not match.empty:
                results.append({
                    'SMILES': smi,
                    'Predicted_Conductivity': cond[0],
                    'Actual_Conductivity': match['Conductivity'].values[0],
                    'Predicted_Thermal': therm,
                    'Actual_Thermal': match['Thermal_Stability'].values[0],
                    'Conditions': conditions
                })
        return pd.DataFrame(results)


# ---------------------------
# Validation Pipeline
# ---------------------------
def run_validation(generator, conditions, num_samples=1000):
    # Generate new molecules
    new_molecules = generate_molecules(conditions, num_samples)

    # Validate properties
    validator = ElectrolyteValidator()
    results = validator.validate_molecules(new_molecules, conditions)

    # Calculate metrics
    cond_mae = mean_absolute_error(results['Actual_Conductivity'],
                                   results['Predicted_Conductivity'])
    therm_mae = mean_absolute_error(results['Actual_Thermal'],
                                    results['Predicted_Thermal'])

    # Generate reports
    report = f"""
    Validation Report for Condition {conditions}:
    --------------------------------------------
    - Generated Molecules: {len(new_molecules)}
    - Valid Molecules: {len(results)}
    - Conductivity MAE: {cond_mae:.2f} mS/cm
    - Thermal Stability MAE: {therm_mae:.2f} °C
    - Validity Rate: {len(results) / len(new_molecules):.1%}
    - Novelty: {len(results[~results['SMILES'].isin(train_df['SMILES'])]) / len(results):.1%}
    """
    print(report)

    # Visualization
    plt.figure(figsize=(12, 5))
    plt.subplot(121)
    sns.regplot(x='Predicted_Conductivity', y='Actual_Conductivity', data=results)
    plt.title(
        f'Conductivity Validation\nR²={r2_score(results["Actual_Conductivity"], results["Predicted_Conductivity"]):.2f}')

    plt.subplot(122)
    sns.regplot(x='Predicted_Thermal', y='Actual_Thermal', data=results)
    plt.title(
        f'Thermal Stability Validation\nR²={r2_score(results["Actual_Thermal"], results["Predicted_Thermal"]):.2f}')

    plt.savefig(f'validation_report_{hash(conditions)}.png')
    return results


# ---------------------------
# Experimental Validation Setup
# ---------------------------
# Load trained generator
generator.load_weights('electrolyte_gan.ckpt')

# Define target conditions (F_count, TPSA, MolWt, LogP, RingFlag)
target_conditions = np.array([
    [3, 85.6, 156.2, 1.2, 1],  # Fluorinated cyclic compound
    [5, 92.3, 201.5, 0.8, 0],  # Perfluorinated chain
    [2, 78.9, 142.1, 1.5, 1]  # Partially fluorinated
])

# ---------------------------
# Execution Workflow
# ---------------------------
validation_results = []
for cond in target_conditions:
    result = run_validation(generator, cond, num_samples=1000)
    validation_results.append(result)

    # Save novel candidates
    novel_molecules = result[~result['SMILES'].isin(train_df['SMILES'])]
    novel_molecules.to_csv(f'novel_candidates_{cond[0]}F.csv', index=False)

# ---------------------------
# Final Report Generation
# ---------------------------
final_report = pd.concat(validation_results)
final_summary = final_report.groupby('Conditions').agg({
    'Predicted_Conductivity': ['mean', 'std'],
    'Actual_Conductivity': ['mean', 'std'],
    'Predicted_Thermal': ['mean', 'std'],
    'Actual_Thermal': ['mean', 'std']
})

print("\nFinal Validation Summary:")
print(final_summary)

# Save comprehensive results
final_report.to_parquet('full_validation_results.parquet')
# ---------------------------
# Analysis Imports
# ---------------------------
import shap
import networkx as nx
from rdkit.Chem import Draw
from sklearn.inspection import permutation_importance
from tensorflow.keras.models import Model as KerasModel


# ---------------------------
# Feature Importance Analysis
# ---------------------------
def analyze_feature_importance():
    # Load validation data
    val_data = pd.read_parquet('full_validation_results.parquet')

    # Prepare data
    X = val_data[['F_Count', 'TPSA', 'MolWt', 'LogP', 'Ring_Flag']]
    y = val_data['Actual_Conductivity']

    # Train interpretable model
    rf = RandomForestRegressor(n_estimators=100)
    rf.fit(X, y)

    # Permutation importance
    result = permutation_importance(rf, X, y, n_repeats=10)
    importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': result.importances_mean,
        'Std': result.importances_std
    }).sort_values('Importance', ascending=False)

    # Plot importance
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', data=importance_df)
    plt.title('Feature Importance for Ionic Conductivity')
    plt.savefig('feature_importance.png')

    return importance_df


# ---------------------------
# Generator Condition Analysis
# ---------------------------
def analyze_condition_effects(generator):
    # Create probe inputs
    condition_ranges = {
        'F_Count': np.linspace(1, 6, 5),
        'TPSA': np.linspace(50, 120, 5),
        'MolWt': np.linspace(100, 300, 5),
        'LogP': np.linspace(-1, 3, 5),
        'Ring_Flag': [0, 1]
    }

    # Generate molecules across condition ranges
    analysis_results = []
    for param, values in condition_ranges.items():
        for val in values:
            base_cond = np.array([[3, 85, 150, 1.0, 1]])
            modified_cond = base_cond.copy()
            modified_cond[0, list(condition_ranges.keys()).index(param)] = val

            molecules = generate_molecules(modified_cond, 50)
            valid_mols = [m for m in molecules if m]

            analysis_results.append({
                'Parameter': param,
                'Value': val,
                'Validity_Rate': len(valid_mols) / 50,
                'Avg_Conductivity': validator.predict_conductivity(valid_mols).mean()
            })

    # Plot condition effects
    analysis_df = pd.DataFrame(analysis_results)
    g = sns.FacetGrid(analysis_df, col='Parameter', col_wrap=3, sharey=False)
    g.map(sns.lineplot, 'Value', 'Avg_Conductivity')
    g.savefig('condition_effects.png')

    return analysis_df


# ---------------------------
# Latent Space Visualization
# ---------------------------
def visualize_latent_space(generator):
    # Extract encoder outputs
    latent_model = KerasModel(
        inputs=generator.inputs,
        outputs=generator.layers[4].output
    )

    # Generate latent vectors
    latent_vectors = latent_model.predict(
        [np.random.normal(size=(1000, 128)),
         val_df[['F_Count', 'TPSA', 'MolWt', 'LogP', 'Ring_Flag']].values[:1000]]
    )

    # UMAP projection
    reducer = umap.UMAP()
    embedding = reducer.fit_transform(latent_vectors)

    # Plot with conductivity coloring
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(
        embedding[:, 0], embedding[:, 1],
        c=val_df['Conductivity'].values[:1000],
        cmap='viridis'
    )
    plt.colorbar(scatter, label='Conductivity (mS/cm)')
    plt.title('Generator Latent Space Projection')
    plt.savefig('latent_space.png')


# ---------------------------
# Molecular Similarity Analysis
# ---------------------------
def analyze_molecular_similarity():
    # Load generated molecules
    novel_mols = pd.read_csv('novel_candidates_3F.csv')['SMILES']

    # Calculate similarity matrix
    fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2)
           for s in novel_mols]
    similarity_matrix = np.zeros((len(fps), len(fps)))

    for i in tqdm(range(len(fps))):
        for j in range(i + 1, len(fps)):
            similarity_matrix[i, j] = DataStructs.TanimotoSimilarity(fps[i], fps[j])

    # Cluster analysis
    plt.figure(figsize=(12, 10))
    sns.clustermap(similarity_matrix, cmap='viridis')
    plt.title('Tanimoto Similarity Clustering of Novel Molecules')
    plt.savefig('similarity_clustering.png')

    return similarity_matrix


# ---------------------------
# Execution Workflow
# ---------------------------
if __name__ == "__main__":
    # Load required components
    generator = ConditionalGenerator()
    generator.load_weights('electrolyte_gan.ckpt')
    val_df = pd.read_parquet('validation_dataset.parquet')
    validator = ElectrolyteValidator()

    # Run analyses
    print("\nRunning Feature Importance Analysis...")
    feat_importance = analyze_feature_importance()

    print("\nAnalyzing Condition Effects...")
    condition_effects = analyze_condition_effects(generator)

    print("\nVisualizing Latent Space...")
    visualize_latent_space(generator)

    print("\nPerforming Similarity Analysis...")
    similarity_matrix = analyze_molecular_similarity()

    # Generate final report
    report = f"""
    Model Analysis Report
    ====================
    1. Feature Importance:
    {feat_importance.to_markdown()}

    2. Condition Effects Summary:
    {condition_effects.groupby('Parameter').agg({'Avg_Conductivity': ['mean', 'std']}).to_markdown()}

    3. Novel Molecules Similarity:
    - Average Similarity: {np.nanmean(similarity_matrix):.2f}
    - Maximum Similarity: {np.nanmax(similarity_matrix):.2f}
    """

    with open('analysis_report.md', 'w') as f:
        f.write(report)

    print("\nAnalysis complete! Results saved to:")
    print("- feature_importance.png")
    print("- condition_effects.png")
    print("- latent_space.png")
    print("- similarity_clustering.png")
    print("- analysis_report.md")
