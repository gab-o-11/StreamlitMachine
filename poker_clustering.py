import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
import umap
import pickle
import os
from pathlib import Path

# Configuración de la página
st.set_page_config(
    page_title="Poker Player Clustering",
    page_icon="🃏",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Función para cargar modelos
@st.cache_data
def load_models():
    """Carga los modelos entrenados desde archivos .pkl con manejo robusto de errores"""
    models = {}
    models_path = Path("models")
    
    if not models_path.exists():
        st.error("⚠️ Carpeta 'models' no encontrada.")
        return None
    
    # Lista de archivos en la carpeta models
    available_files = list(models_path.glob("*.pkl"))
    st.sidebar.info(f"📁 Archivos encontrados: {len(available_files)}")
    
    # Función auxiliar para cargar archivo con manejo de errores
    def safe_load(filename, description):
        file_path = models_path / filename
        if not file_path.exists():
            return None, f"Archivo {filename} no encontrado"
        
        try:
            with open(file_path, "rb") as f:
                return pickle.load(f), None
        except Exception as e:
            return None, f"Error cargando {filename}: {str(e)}"
    
    # Cargar archivos críticos
    try:
        # 1. Scaler (puede ser StandardScaler o RobustScaler)
        scaler, error = safe_load("scaler.pkl", "scaler")
        if error:
            st.error(f"❌ {error}")
            return None
        models["scaler"] = scaler
        st.info(f"📊 Scaler: {type(scaler).__name__}")
        
        # 2. Metadata
        metadata, error = safe_load("metadata.pkl", "metadata")
        if error:
            st.error(f"❌ {error}")
            return None
        models["metadata"] = metadata
        
        # 3. Datos originales
        X_original, error = safe_load("X_original.pkl", "datos originales")
        if error:
            st.error(f"❌ {error}")
            return None
        models["X_original"] = X_original
        
        # 4. Datos escalados (intentar cargar, si falla, regenerar)
        X_scaled, error = safe_load("X_scaled.pkl", "datos escalados")
        if error:
            st.warning(f"⚠️ Regenerando datos escalados: {error}")
            X_scaled = scaler.transform(X_original)
        models["X_scaled"] = X_scaled
        
        # 5. Resultados de reducción de dimensionalidad
        umap_result, error = safe_load("umap_result.pkl", "resultado UMAP")
        if error:
            st.error(f"❌ UMAP result: {error}")
            return None
        models["umap_result"] = umap_result
        
        tsne_result, error = safe_load("tsne_result.pkl", "resultado t-SNE")
        if error:
            st.error(f"❌ t-SNE result: {error}")
            return None
        models["tsne_result"] = tsne_result
        
        # 6. Modelos de clustering
        clustering_models = {
            "kmeans_umap.pkl": "kmeans_umap",
            "gmm_umap.pkl": "gmm_umap",
            "kmeans_tsne.pkl": "kmeans_tsne", 
            "gmm_tsne.pkl": "gmm_tsne"
        }
        
        for filename, key in clustering_models.items():
            model, error = safe_load(filename, key)
            if error:
                st.warning(f"⚠️ {error}")
                continue
            models[key] = model
        
        # 7. Labels de clustering
        labels, error = safe_load("clustering_labels.pkl", "labels")
        if error:
            st.error(f"❌ {error}")
            return None
        models["labels"] = labels
        
        # 8. Intentar cargar UMAP reducer (opcional)
        umap_reducer, error = safe_load("umap_reducer.pkl", "UMAP reducer")
        if error:
            st.warning(f"⚠️ UMAP reducer no disponible: {error}")
            st.info("💡 Para nuevos jugadores se usará interpolación")
            models["umap_reducer"] = None
        else:
            models["umap_reducer"] = umap_reducer
        
        # Verificar que tenemos lo mínimo necesario
        required_keys = ["scaler", "X_original", "umap_result", "tsne_result", "kmeans_umap", "gmm_umap", "kmeans_tsne", "gmm_tsne", "labels"]
        missing_keys = [key for key in required_keys if key not in models]
        
        if missing_keys:
            st.error(f"❌ Modelos críticos faltantes: {missing_keys}")
            return None
        
        st.success(f"✅ Modelos cargados exitosamente")
        st.sidebar.success("✅ Usando modelos entrenados")
        st.sidebar.info(f"👥 Jugadores en dataset: {len(X_original):,}")
        
        return models
        
    except Exception as e:
        st.error(f"❌ Error general: {str(e)}")
        return None

def generate_synthetic_data():
    """Genera datos sintéticos si no hay modelos disponibles"""
    np.random.seed(42)
    n_samples = 1000
    
    # Generar 4 grupos de jugadores con características diferentes
    data = []
    
    # Tight-Passive (Cluster 0)
    tp_vpip = np.random.normal(0.15, 0.03, n_samples//4)
    tp_pfr = np.random.normal(0.08, 0.02, n_samples//4)
    tp_3bet = np.random.normal(0.02, 0.01, n_samples//4)
    tp_af = np.random.normal(1.2, 0.3, n_samples//4)
    tp_cbet = np.random.normal(0.45, 0.1, n_samples//4)
    
    # Tight-Aggressive (Cluster 1)  
    ta_vpip = np.random.normal(0.18, 0.04, n_samples//4)
    ta_pfr = np.random.normal(0.15, 0.03, n_samples//4)
    ta_3bet = np.random.normal(0.06, 0.02, n_samples//4)
    ta_af = np.random.normal(2.8, 0.5, n_samples//4)
    ta_cbet = np.random.normal(0.70, 0.1, n_samples//4)
    
    # Loose-Passive (Cluster 2)
    lp_vpip = np.random.normal(0.35, 0.05, n_samples//4)
    lp_pfr = np.random.normal(0.12, 0.03, n_samples//4)
    lp_3bet = np.random.normal(0.03, 0.01, n_samples//4)
    lp_af = np.random.normal(1.0, 0.2, n_samples//4)
    lp_cbet = np.random.normal(0.50, 0.1, n_samples//4)
    
    # Loose-Aggressive (Cluster 3)
    la_vpip = np.random.normal(0.40, 0.06, n_samples//4)
    la_pfr = np.random.normal(0.28, 0.05, n_samples//4)
    la_3bet = np.random.normal(0.12, 0.03, n_samples//4)
    la_af = np.random.normal(3.5, 0.7, n_samples//4)
    la_cbet = np.random.normal(0.75, 0.1, n_samples//4)
    
    # Combinar todos los datos
    X_synthetic = np.vstack([
        np.column_stack([tp_vpip, tp_pfr, tp_3bet, tp_af, tp_cbet]),
        np.column_stack([ta_vpip, ta_pfr, ta_3bet, ta_af, ta_cbet]),
        np.column_stack([lp_vpip, lp_pfr, lp_3bet, lp_af, lp_cbet]),
        np.column_stack([la_vpip, la_pfr, la_3bet, la_af, la_cbet])
    ])
    
    # Clip values to reasonable ranges
    X_synthetic = np.clip(X_synthetic, 0, None)
    X_synthetic[:, :3] = np.clip(X_synthetic[:, :3], 0, 1)  # VPIP, PFR, 3-bet to [0,1]
    X_synthetic[:, 4] = np.clip(X_synthetic[:, 4], 0, 1)    # C-bet to [0,1]
    
    # Labels verdaderos para visualización
    y_true = np.array([0]*250 + [1]*250 + [2]*250 + [3]*250)
    
    return X_synthetic, y_true

# Cargar modelos al inicio
models = load_models()

# Título principal
st.title("🃏 Clasificador de Perfiles de Jugadores de Poker")
st.markdown("---")

# Descripción
st.markdown("""
Esta aplicación utiliza técnicas de **Machine Learning** para clasificar jugadores de poker 
en diferentes perfiles basándose en sus estadísticas de juego.

**Perfiles de jugador:**
- **Tight-Passive**: Juega pocas manos, raramente apuesta/sube
- **Tight-Aggressive**: Juega pocas manos, pero apuesta/sube frecuentemente
- **Loose-Passive**: Juega muchas manos, raramente apuesta/sube  
- **Loose-Aggressive**: Juega muchas manos, apuesta/sube frecuentemente
""")

# Sidebar para configuración
st.sidebar.header("⚙️ Configuración del Modelo")

# Selectores de método
dimension_method = st.sidebar.selectbox(
    "Método de Reducción de Dimensionalidad",
    ["UMAP", "t-SNE"],
    help="UMAP: Preserva estructura global y local. t-SNE: Enfocado en estructura local"
)

clustering_method = st.sidebar.selectbox(
    "Algoritmo de Clustering", 
    ["K-means", "GMM"],
    help="K-means: Clusters esféricos. GMM: Clusters con formas más flexibles"
)

st.sidebar.markdown("---")

# Formulario de entrada de datos del jugador
st.header("📊 Datos del Jugador")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Métricas Pre-flop")
    vpip = st.number_input(
        "VPIP (%)", 
        min_value=0.0, 
        max_value=100.0, 
        value=22.5,
        step=0.5,
        help="Porcentaje de manos en las que el jugador pone dinero voluntariamente en el pot pre-flop"
    )
    
    pfr = st.number_input(
        "PFR (%)", 
        min_value=0.0, 
        max_value=100.0, 
        value=18.0,
        step=0.5,
        help="Porcentaje de manos en las que el jugador hace raise pre-flop"
    )
    
    three_bet_pct = st.number_input(
        "3-Bet (%)", 
        min_value=0.0, 
        max_value=100.0, 
        value=5.5,
        step=0.1,
        help="Porcentaje de veces que hace 3-bet cuando tiene la oportunidad"
    )

with col2:
    st.subheader("Métricas Post-flop")
    aggression_factor = st.number_input(
        "Factor de Agresión", 
        min_value=0.0, 
        max_value=10.0, 
        value=2.3,
        step=0.1,
        help="(Apuestas + Raises) / Calls. Mide la agresividad post-flop"
    )
    
    cbet_pct = st.number_input(
        "C-Bet (%)", 
        min_value=0.0, 
        max_value=100.0, 
        value=65.0,
        step=1.0,
        help="Porcentaje de continuation bets en el flop después de hacer raise pre-flop"
    )

# Botón para clasificar
st.markdown("---")
if st.button("🎯 Clasificar Jugador", type="primary"):
    # Preparar datos del jugador
    player_data = np.array([[vpip/100, pfr/100, three_bet_pct/100, aggression_factor, cbet_pct/100]])
    
    if models is not None:
        # USAR MODELOS REALES
        with st.spinner("Clasificando con modelos entrenados..."):
            # Normalizar datos del jugador
            player_scaled = models["scaler"].transform(player_data)
            
            # Seleccionar modelos según configuración
            if dimension_method == "UMAP":
                X_reduced = models["umap_result"]
                
                # Intentar transformar con UMAP reducer si está disponible
                if models["umap_reducer"] is not None:
                    try:
                        player_reduced = models["umap_reducer"].transform(player_scaled)
                    except:
                        st.warning("⚠️ Error con UMAP transform, usando interpolación")
                        # Encontrar punto más cercano en el espacio original
                        X_scaled = models["X_scaled"]
                        distances = np.sqrt(np.sum((X_scaled - player_scaled)**2, axis=1))
                        closest_idx = np.argmin(distances)
                        player_reduced = X_reduced[closest_idx:closest_idx+1]
                else:
                    # Interpolar basado en el punto más cercano en el espacio escalado
                    X_scaled = models["X_scaled"]
                    distances = np.sqrt(np.sum((X_scaled - player_scaled)**2, axis=1))
                    closest_idx = np.argmin(distances)
                    player_reduced = X_reduced[closest_idx:closest_idx+1]
                
                if clustering_method == "K-means":
                    clusterer = models["kmeans_umap"]
                    cluster_labels = models["labels"]["kmeans_umap_labels"]
                else:  # GMM
                    clusterer = models["gmm_umap"] 
                    cluster_labels = models["labels"]["gmm_umap_labels"]
                    
            else:  # t-SNE
                X_reduced = models["tsne_result"]
                
                # Para t-SNE, siempre usamos interpolación
                X_scaled = models["X_scaled"]
                distances = np.sqrt(np.sum((X_scaled - player_scaled)**2, axis=1))
                closest_idx = np.argmin(distances)
                player_reduced = X_reduced[closest_idx:closest_idx+1]
                
                if clustering_method == "K-means":
                    clusterer = models["kmeans_tsne"]
                    cluster_labels = models["labels"]["kmeans_tsne_labels"]
                else:  # GMM
                    clusterer = models["gmm_tsne"]
                    cluster_labels = models["labels"]["gmm_tsne_labels"]
            
            # Predecir cluster
            try:
                player_cluster = clusterer.predict(player_reduced)[0]
            except:
                # Si falla la predicción, usar el cluster del punto más cercano
                player_cluster = cluster_labels[closest_idx]
            
            # Obtener datos originales para estadísticas
            X_original = models["X_original"]
            
    else:
        # FALLBACK A DATOS SINTÉTICOS
        X_synthetic, y_true = generate_synthetic_data()
        
        with st.spinner("Procesando datos y entrenando modelo..."):
            # Normalizar datos
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_synthetic)
            player_scaled = scaler.transform(player_data)
            
            # Reducción de dimensionalidad
            if dimension_method == "UMAP":
                reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
            else:  # t-SNE
                reducer = TSNE(n_components=2, random_state=42, perplexity=30)
            
            X_reduced = reducer.fit_transform(X_scaled)
            
            # Clustering
            if clustering_method == "K-means":
                clusterer = KMeans(n_clusters=4, random_state=42, n_init=10)
            else:  # GMM
                clusterer = GaussianMixture(n_components=4, random_state=42)
            
            cluster_labels = clusterer.fit_predict(X_reduced)
            
            # Predecir cluster del nuevo jugador
            if dimension_method == "UMAP":
                player_reduced = reducer.transform(player_scaled)
            else:
                # Para t-SNE, necesitamos incluir el punto en el entrenamiento
                X_with_player = np.vstack([X_scaled, player_scaled])
                X_reduced_with_player = reducer.fit_transform(X_with_player)
                player_reduced = X_reduced_with_player[-1:, :]
                X_reduced = X_reduced_with_player[:-1, :]
            
            player_cluster = clusterer.predict(player_reduced)[0]
            X_original = X_synthetic
    
    # Interpretación de clusters
    cluster_profiles = {
        0: {"name": "Tight-Passive", "description": "Juega pocas manos, estilo conservador", "color": "#1f77b4"},
        1: {"name": "Tight-Aggressive", "description": "Juega pocas manos, muy agresivo", "color": "#ff7f0e"}, 
        2: {"name": "Loose-Passive", "description": "Juega muchas manos, estilo pasivo", "color": "#2ca02c"},
        3: {"name": "Loose-Aggressive", "description": "Juega muchas manos, muy agresivo", "color": "#d62728"}
    }
    
    # Resultados
    st.success("🎉 ¡Clasificación completada!")
    
    # Mostrar resultado principal
    profile = cluster_profiles[player_cluster]
    st.markdown(f"""
    ## 🎯 Resultado de la Clasificación
    
    **Perfil del Jugador:** {profile['name']}
    
    **Descripción:** {profile['description']}
    
    **Método usado:** {dimension_method} + {clustering_method}
    """)
    
    # Crear visualización
    fig = go.Figure()
    
    # Plotear todos los puntos del dataset
    for cluster_id in range(4):
        cluster_mask = cluster_labels == cluster_id
        cluster_profile = cluster_profiles[cluster_id]
        
        fig.add_trace(go.Scatter(
            x=X_reduced[cluster_mask, 0],
            y=X_reduced[cluster_mask, 1],
            mode='markers',
            name=cluster_profile['name'],
            marker=dict(
                color=cluster_profile['color'],
                size=6,
                opacity=0.6
            ),
            showlegend=True
        ))
    
    # Plotear el jugador nuevo
    fig.add_trace(go.Scatter(
        x=[player_reduced[0, 0]],
        y=[player_reduced[0, 1]], 
        mode='markers',
        name='Tu Jugador',
        marker=dict(
            color='gold',
            size=15,
            symbol='star',
            line=dict(color='black', width=2)
        ),
        showlegend=True
    ))
    
    fig.update_layout(
        title=f"Visualización del Clustering ({dimension_method} + {clustering_method})",
        xaxis_title=f"Componente 1 ({dimension_method})",
        yaxis_title=f"Componente 2 ({dimension_method})",
        height=600,
        showlegend=True
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Mostrar estadísticas del jugador vs cluster
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Tus Métricas")
        metrics_df = pd.DataFrame({
            'Métrica': ['VPIP', 'PFR', '3-Bet', 'Factor Agresión', 'C-Bet'],
            'Valor': [f"{vpip}%", f"{pfr}%", f"{three_bet_pct}%", f"{aggression_factor:.1f}", f"{cbet_pct}%"]
        })
        st.dataframe(metrics_df, hide_index=True)
    
    with col2:
        st.subheader("🎯 Características del Cluster")
        # Calcular estadísticas del cluster
        cluster_mask = cluster_labels == player_cluster
        cluster_data = X_original[cluster_mask]
        
        # Verificar si tenemos datos suficientes
        if len(cluster_data) > 0:
            cluster_stats = pd.DataFrame({
                'Métrica': ['VPIP', 'PFR', '3-Bet', 'Factor Agresión', 'C-Bet'],
                'Promedio': [
                    f"{cluster_data[:, 0].mean()*100:.1f}%" if cluster_data[:, 0].max() <= 1 else f"{cluster_data[:, 0].mean():.1f}%",
                    f"{cluster_data[:, 1].mean()*100:.1f}%" if cluster_data[:, 1].max() <= 1 else f"{cluster_data[:, 1].mean():.1f}%", 
                    f"{cluster_data[:, 2].mean()*100:.1f}%" if cluster_data[:, 2].max() <= 1 else f"{cluster_data[:, 2].mean():.1f}%",
                    f"{cluster_data[:, 3].mean():.1f}",
                    f"{cluster_data[:, 4].mean()*100:.1f}%" if cluster_data[:, 4].max() <= 1 else f"{cluster_data[:, 4].mean():.1f}%"
                ]
            })
        else:
            cluster_stats = pd.DataFrame({
                'Métrica': ['VPIP', 'PFR', '3-Bet', 'Factor Agresión', 'C-Bet'],
                'Promedio': ['N/A', 'N/A', 'N/A', 'N/A', 'N/A']
            })
        
        st.dataframe(cluster_stats, hide_index=True)

# Mostrar información sobre el estado de los modelos
st.sidebar.markdown("---")
st.sidebar.markdown("### 🔧 Estado del Modelo")
if models is not None:
    st.sidebar.success("✅ Usando modelos entrenados")
    st.sidebar.info(f"📊 Datos: {models['metadata']['n_samples']} jugadores")
else:
    st.sidebar.warning("⚠️ Usando datos sintéticos")
    st.sidebar.info("💡 Exporta tus modelos para usar datos reales")

# Información adicional en el sidebar
st.sidebar.markdown("---")
st.sidebar.markdown("### ℹ️ Información")
st.sidebar.markdown("""
**Métricas explicadas:**

- **VPIP**: Voluntarily Put money In Pot
- **PFR**: Pre-Flop Raise percentage  
- **3-Bet**: Re-raise percentage pre-flop
- **AF**: Aggression Factor post-flop
- **C-Bet**: Continuation bet percentage

**Algoritmos:**
- **UMAP**: Mejor preservación de estructura global
- **t-SNE**: Mejor para visualización de grupos locales
- **K-means**: Clusters esféricos, más rápido
- **GMM**: Clusters con formas más complejas
""")