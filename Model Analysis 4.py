# ---------------------------
# Visualization Imports
# ---------------------------
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from rdkit.Chem import Draw
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet


# ---------------------------
# Performance Visualization
# ---------------------------
def plot_performance_comparison():
    # Load experimental vs generated data
    val_data = pd.read_parquet('full_validation_results.parquet')

    plt.figure(figsize=(14, 6))

    # Conductivity comparison
    plt.subplot(121)
    sns.violinplot(data=val_data, x='Conditions', y='Actual_Conductivity',
                   inner="quartile", palette="viridis")
    sns.swarmplot(data=val_data, x='Conditions', y='Predicted_Conductivity',
                  color='red', size=5, alpha=0.7)
    plt.title('Ionic Conductivity Distribution')
    plt.ylabel('mS/cm')

    # Thermal stability comparison
    plt.subplot(122)
    sns.scatterplot(data=val_data, x='Actual_Thermal', y='Predicted_Thermal',
                    hue='Conditions', palette="viridis", s=100)
    plt.plot([150, 300], [150, 300], 'r--')
    plt.title('Thermal Stability Correlation')
    plt.xlabel('Experimental (°C)')
    plt.ylabel('Predicted (°C)')

    plt.tight_layout()
    plt.savefig('performance_comparison.png')


# ---------------------------
# Molecular Visualization
# ---------------------------
def visualize_top_molecules(top_n=10):
    # Load top candidates
    candidates = pd.read_csv('novel_candidates_3F.csv').sort_values(
        'Predicted_Conductivity', ascending=False).head(top_n)

    # Generate molecule images
    mols = [Chem.MolFromSmiles(s) for s in candidates['SMILES']]
    img = Draw.MolsToGridImage(mols, molsPerRow=5, subImgSize=(300, 300))

    # Save and convert to PDF
    img.save('top_molecules.png')
    return Image.open('top_molecules.png')


# ---------------------------
# Latent Space Visualization
# ---------------------------
def plot_latent_space():
    # Load UMAP projection
    embedding = np.load('latent_embedding.npy')

    fig = px.scatter_3d(x=embedding[:, 0], y=embedding[:, 1], z=embedding[:, 2],
                        color=val_df['Conductivity'].values[:1000],
                        size=val_df['F_Count'].values[:1000],
                        hover_name=val_df['SMILES'].values[:1000],
                        labels={'color': 'Conductivity',
                                'size': 'Fluorine Count'},
                        title='3D Latent Space Projection')
    fig.write_html("latent_space_3d.html")


# ---------------------------
# Synthetic Accessibility Analysis
# ---------------------------
def plot_synthetic_accessibility():
    from rdkit.Chem import rdMolDescriptors

    # Calculate SA scores
    candidates = pd.read_csv('novel_candidates_3F.csv')
    candidates['SA_Score'] = [rdMolDescriptors.CalcSAScore(Chem.MolFromSmiles(s))
                              for s in candidates['SMILES']]

    plt.figure(figsize=(10, 6))
    sns.histplot(data=candidates, x='SA_Score', bins=20, kde=True)
    plt.title('Synthetic Accessibility Distribution\n(Lower = Easier to Synthesize)')
    plt.xlabel('SA Score')
    plt.savefig('synthetic_accessibility.png')


# ---------------------------
# Comprehensive Report Generation
# ---------------------------
def generate_final_report():
    # Create PDF document
    doc = SimpleDocTemplate("Final_Report.pdf", pagesize=letter)
    styles = getSampleStyleSheet()
    content = []

    # Title
    title = Paragraph("Electrolyte Design Analysis Report", styles['Title'])
    content.append(title)
    content.append(Spacer(1, 12))

    # Performance Section
    content.append(Paragraph("1. Performance Comparison", styles['Heading2']))
    content.append(Image('performance_comparison.png', width=500, height=250))

    # Molecules Section
    content.append(Paragraph("2. Top Candidate Molecules", styles['Heading2']))
    content.append(Image('top_molecules.png', width=500, height=300))

    # Latent Space Section
    content.append(Paragraph("3. Latent Space Analysis", styles['Heading2']))
    content.append(Image('latent_space.png', width=500, height=400))

    # SA Analysis
    content.append(Paragraph("4. Synthetic Accessibility", styles['Heading2']))
    content.append(Image('synthetic_accessibility.png', width=500, height=300))

    # Generate PDF
    doc.build(content)


# ---------------------------
# Execution Workflow
# ---------------------------
if __name__ == "__main__":
    # Load validation data
    val_df = pd.read_parquet('validation_dataset.parquet')

    print("Generating performance visualizations...")
    plot_performance_comparison()

    print("Visualizing top molecules...")
    mol_image = visualize_top_molecules()

    print("Analyzing latent space...")
    plot_latent_space()

    print("Evaluating synthetic accessibility...")
    plot_synthetic_accessibility()

    print("Compiling final report...")
    generate_final_report()

    print("\nVisualization Complete! Output Files:")
    print("- performance_comparison.png")
    print("- top_molecules.png")
    print("- latent_space_3d.html (Interactive)")
    print("- synthetic_accessibility.png")
    print("- Final_Report.pdf")
