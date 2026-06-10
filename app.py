import streamlit as st
import pandas as pd
import numpy as np
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="t-SNE Visualization",
    page_icon="🌀",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
        .prediction-box {
            background: linear-gradient(135deg, #8e44ad 0%, #3498db 100%);
            padding: 30px; border-radius: 15px; color: white;
            text-align: center; box-shadow: 0 8px 16px rgba(0,0,0,0.2);
        }
        .cluster-info {
            background-color: rgba(255,255,255,0.95);
            padding: 20px; border-radius: 10px;
            margin: 10px 0; border-left: 5px solid #8e44ad;
        }
        .info-box {
            background: linear-gradient(135deg, #f8f9fa, #e9ecef);
            padding: 15px; border-radius: 10px;
            border-left: 4px solid #8e44ad; margin: 10px 0;
        }
        .algo-badge {
            background: linear-gradient(90deg, #8e44ad, #3498db);
            color: white; padding: 5px 15px;
            border-radius: 20px; font-size: 13px; font-weight: bold;
        }
    </style>
""", unsafe_allow_html=True)

CLUSTER_INFO = {
    0: {"name": "High Value Customers",  "color": "#FF6B6B",
        "description": "Young customers with high spending score and good income",
        "characteristics": ["Age: Young (25-40)", "Income: High (40-80k)", "Spending: High (70-100)"]},
    1: {"name": "Potential Target",       "color": "#4ECDC4",
        "description": "Middle-aged customers with moderate to high spending",
        "characteristics": ["Age: Middle-aged (35-50)", "Income: Moderate (30-70k)", "Spending: Moderate-High"]},
    2: {"name": "Average Customers",      "color": "#45B7D1",
        "description": "Young customers with low to moderate spending",
        "characteristics": ["Age: Young (20-50)", "Income: Low (20-50k)", "Spending: Low-Moderate"]},
    3: {"name": "Loyal Customers",        "color": "#FFA07A",
        "description": "Older customers with variable spending patterns",
        "characteristics": ["Age: Older (40-70)", "Income: Variable", "Spending: Variable"]},
    4: {"name": "Budget Conscious",       "color": "#98D8C8",
        "description": "Customers with high income but low spending",
        "characteristics": ["Age: Varied", "Income: High (50-150k)", "Spending: Low (10-50)"]},
}

RECOMMENDATIONS = {
    0: "🎯 Premium targeting strategy — Focus on retention and upselling premium products",
    1: "📈 Growth opportunity — Target with seasonal promotions and loyalty programs",
    2: "🎁 Budget offerings — Create value packs and discounts to increase engagement",
    3: "🤝 Relationship building — Personalized communication and special offers",
    4: "💎 Exclusive products — Premium/investment products despite lower spending",
}

@st.cache_data
def load_data():
    return pd.read_csv("Mall_Customers.csv")

@st.cache_resource
def run_tsne(perplexity, n_iter, n_components_tsne, n_clusters, random_state):
    df = load_data()
    features = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].values
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    
    tsne = TSNE(
    n_components=n_components_tsne,
    perplexity=perplexity,
    max_iter=n_iter,
    random_state=random_state,
    learning_rate='auto',
    init='pca'
              )
    tsne_result = tsne.fit_transform(scaled)

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(scaled)  # cluster in original space

    return scaler, labels, tsne_result, scaled

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("<span class='algo-badge'>t-SNE Visualization</span>", unsafe_allow_html=True)
st.title("🌀 Mall Customer Segmentation — t-SNE")
st.markdown("**Visualise high-dimensional customer data** in 2D/3D, preserving local neighbourhood structure.")
st.markdown("---")

st.info("ℹ️ **Note:** t-SNE is a **visualization technique**, not a clustering algorithm. "
        "Clusters are computed by K-Means on the original features; t-SNE projects them into 2D/3D for exploration.")

df = load_data()

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ t-SNE Settings")
    perplexity        = st.slider("Perplexity", 5, 50, 30)
    n_iter            = st.slider("Iterations", 250, 2000, 1000, 250)
    n_components_tsne = st.radio("t-SNE Dimensions", [2, 3], index=0)
    n_clusters        = st.slider("K-Means Clusters", 2, 10, 5)
    random_state      = st.slider("Random State", 0, 99, 42)
    st.markdown("---")
    st.markdown("**How t-SNE works:**")
    st.markdown("""
- Computes pairwise similarities  
- Models similar pairs as nearby in low-D  
- Minimises KL divergence  
- **Perplexity ≈ local neighborhood size**  
- Higher iterations → more stable layout  
    """)
    st.markdown("⚠️ t-SNE is **stochastic** — change random state to see variation.")

with st.spinner("Running t-SNE (may take a few seconds)..."):
    scaler, labels, tsne_result, scaled = run_tsne(
        perplexity, n_iter, n_components_tsne, n_clusters, random_state)

# ── Metrics banner ─────────────────────────────────────────────────────────────
m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Customers",     len(df))
m2.metric("t-SNE Dimensions",    n_components_tsne)
m3.metric("K-Means Clusters",    n_clusters)
m4.metric("Perplexity",          perplexity)
st.markdown("---")

# ── Input + Stats ─────────────────────────────────────────────────────────────
col1, col2 = st.columns([1, 1], gap="large")
with col1:
    st.markdown("### 📊 Customer Information")
    age            = st.slider("👤 Age",                     int(df['Age'].min()),               int(df['Age'].max()),               30)
    annual_income  = st.slider("💰 Annual Income (k$)",     int(df['Annual Income (k$)'].min()), int(df['Annual Income (k$)'].max()), 50)
    spending_score = st.slider("🎯 Spending Score (1-100)",  1, 100, 50)
    ca, cb, cc = st.columns(3)
    ca.metric("Age",      f"{age} yrs")
    cb.metric("Income",   f"${annual_income}k")
    cc.metric("Spending", f"{spending_score}/100")

with col2:
    st.markdown("### 📈 Dataset Statistics")
    cx, cy, cz = st.columns(3)
    cx.metric("Total Customers", len(df))
    cy.metric("Avg Age",    f"{df['Age'].mean():.1f} yrs")
    cz.metric("Avg Income", f"${df['Annual Income (k$)'].mean():.1f}k")
    st.markdown("---")
    cp, cq, cr = st.columns(3)
    cp.metric("Min Income",   f"${df['Annual Income (k$)'].min():.0f}k")
    cq.metric("Max Income",   f"${df['Annual Income (k$)'].max():.0f}k")
    cr.metric("Avg Spending", f"{df['Spending Score (1-100)'].mean():.1f}")

st.markdown("---")

# ── Predict ───────────────────────────────────────────────────────────────────
if st.button("🚀 Predict Cluster", use_container_width=True):
    inp        = np.array([[age, annual_income, spending_score]])
    scaled_inp = scaler.transform(inp)

    # Find nearest neighbour in original scaled space
    dists   = np.linalg.norm(scaled - scaled_inp, axis=1)
    nearest = int(np.argmin(dists))
    cluster = int(labels[nearest])

    safe_cluster = cluster if cluster in CLUSTER_INFO else cluster % len(CLUSTER_INFO)
    details = CLUSTER_INFO[safe_cluster]

    st.markdown(f"""
        <div class="prediction-box">
            <h2 style='margin:0;font-size:26px;'>t-SNE + K-Means Cluster Prediction</h2>
            <h1 style='margin:10px 0;font-size:52px;'>Cluster {cluster}</h1>
            <h3 style='font-size:22px;'>{details['name']}</h3>
            <p style='font-size:14px;'>Nearest neighbor index in dataset: #{nearest}</p>
        </div>""", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    ci1, ci2 = st.columns(2, gap="large")
    with ci1:
        st.markdown("### 📋 Cluster Description")
        st.markdown(f"<div class='cluster-info'><p><strong>{details['description']}</strong></p></div>", unsafe_allow_html=True)
        st.markdown("### 🎯 Key Characteristics")
        for c in details['characteristics']:
            st.markdown(f"• {c}")

        # t-SNE position
        tsne_pos = tsne_result[nearest]
        st.markdown("### 📍 t-SNE Position of Nearest Neighbor")
        pos_cols = st.columns(n_components_tsne)
        for dim_i, pos_col in enumerate(pos_cols):
            pos_col.metric(f"Dim {dim_i+1}", f"{tsne_pos[dim_i]:.2f}")

    with ci2:
        st.markdown("### 💡 Cluster Insights")
        mask = labels == cluster
        sub  = df[mask]
        st.markdown(f"""
            <div class='cluster-info'>
                <p><strong>Size:</strong> {mask.sum()} customers ({mask.sum()/len(df)*100:.1f}%)</p>
                <p><strong>Avg Age:</strong> {sub['Age'].mean():.1f} yrs</p>
                <p><strong>Avg Income:</strong> ${sub['Annual Income (k$)'].mean():.1f}k</p>
                <p><strong>Avg Spending:</strong> {sub['Spending Score (1-100)'].mean():.1f}/100</p>
            </div>""", unsafe_allow_html=True)

        st.markdown("### 📊 t-SNE Perplexity Guide")
        st.markdown("""
            <div class='info-box'>
                <p><strong>Perplexity 5-15:</strong> Focus on local structure — tight clusters</p>
                <p><strong>Perplexity 20-35:</strong> Balanced local & global — recommended</p>
                <p><strong>Perplexity 40-50:</strong> More global structure — wider clusters</p>
            </div>""", unsafe_allow_html=True)

    # ── Visualisations ─────────────────────────────────────────────────────────
    st.markdown("### 📊 t-SNE Visualizations")
    vc1, vc2 = st.columns(2, gap="large")

    colors_list = [CLUSTER_INFO.get(l, {}).get('color', px.colors.qualitative.Plotly[l % 10])
                   for l in labels]

    with vc1:
        if n_components_tsne == 2:
            fig = px.scatter(
                x=tsne_result[:, 0], y=tsne_result[:, 1],
                color=labels.astype(str),
                labels={'x': 't-SNE Dim 1', 'y': 't-SNE Dim 2'},
                title='t-SNE 2D Projection',
                color_discrete_sequence=px.colors.qualitative.Plotly
            )
            # Nearest neighbor point
            fig.add_scatter(
                x=[tsne_result[nearest, 0]], y=[tsne_result[nearest, 1]],
                mode='markers', marker=dict(size=18, color='red', symbol='star',
                                             line=dict(width=2, color='black')),
                name='Nearest Neighbor'
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)
        else:
            fig = px.scatter_3d(
                x=tsne_result[:, 0], y=tsne_result[:, 1], z=tsne_result[:, 2],
                color=labels.astype(str),
                labels={'x': 't-SNE 1', 'y': 't-SNE 2', 'z': 't-SNE 3'},
                title='t-SNE 3D Projection',
                color_discrete_sequence=px.colors.qualitative.Plotly
            )
            fig.add_scatter3d(
                x=[tsne_result[nearest, 0]], y=[tsne_result[nearest, 1]],
                z=[tsne_result[nearest, 2]],
                mode='markers', marker=dict(size=12, color='red', symbol='diamond'),
                name='Nearest Neighbor'
            )
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)

    with vc2:
        counts = pd.Series(labels).value_counts().sort_index()
        cluster_names = [CLUSTER_INFO.get(i, {}).get('name', f'Cluster {i}') for i in counts.index]
        c_colors      = [CLUSTER_INFO.get(i, {}).get('color', '#888') for i in counts.index]
        fig_pie = go.Figure(data=[go.Pie(
            labels=[f"Cluster {i}: {n}" for i, n in zip(counts.index, cluster_names)],
            values=counts.values, marker=dict(colors=c_colors), textposition='inside'
        )])
        fig_pie.update_layout(title='Customer Distribution by Cluster', height=500)
        st.plotly_chart(fig_pie, use_container_width=True)

    # Color by feature
    st.markdown("### 🎨 t-SNE Colored by Individual Features")
    fc1, fc2, fc3 = st.columns(3)
    feature_list = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)']
    feature_cols = [fc1, fc2, fc3]
    for feat, fcol in zip(feature_list, feature_cols):
        with fcol:
            fig_f = px.scatter(
                x=tsne_result[:, 0],
                y=tsne_result[:, 1] if n_components_tsne >= 2 else np.zeros(len(tsne_result)),
                color=df[feat],
                labels={'x': 't-SNE 1', 'y': 't-SNE 2', 'color': feat},
                title=f'Colored by {feat}',
                color_continuous_scale='Viridis'
            )
            fig_f.update_layout(height=350)
            st.plotly_chart(fig_f, use_container_width=True)

    st.info(f"**Recommendation:** {RECOMMENDATIONS.get(safe_cluster, '—')}")

st.markdown("---")
st.markdown("<div style='text-align:center;color:gray;'>🌀 t-SNE Visualization | Mall Customer Segmentation</div>", unsafe_allow_html=True)