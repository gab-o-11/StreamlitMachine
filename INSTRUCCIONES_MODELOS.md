# 🎯 Guía Paso a Paso: Conectar tu Modelo Real

## 📋 Pasos para exportar tus modelos desde el Notebook:

### 1. **Abre tu notebook ImplementacionProyecto.ipynb**

### 2. **Crea una nueva celda AL FINAL del notebook** después de todo tu análisis y pegue este código:

```python
# ===== CÓDIGO PARA EXPORTAR MODELOS =====
import pickle
import os

# Crear directorio para modelos
os.makedirs('models', exist_ok=True)

print("🔄 Exportando modelos entrenados...")

# NOTA: Ajusta estos nombres de variables según como las tienes en tu notebook
# Aquí asumo nombres comunes, pero verifica que coincidan con los tuyos

# 1. Exportar StandardScaler (CRÍTICO)
with open('models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)  # Cambia 'scaler' por el nombre de tu variable

# 2. Exportar datos originales
with open('models/X_original.pkl', 'wb') as f:
    pickle.dump(X, f)  # Cambia 'X' por tus datos originales

with open('models/X_scaled.pkl', 'wb') as f:
    pickle.dump(X_scaled, f)  # Datos normalizados

# 3. Exportar UMAP
with open('models/umap_reducer.pkl', 'wb') as f:
    pickle.dump(umap_reducer, f)  # Tu modelo UMAP entrenado

with open('models/umap_result.pkl', 'wb') as f:
    pickle.dump(umap_result, f)  # Resultado de UMAP

# 4. Exportar t-SNE (solo resultados)
with open('models/tsne_result.pkl', 'wb') as f:
    pickle.dump(tsne_result, f)  # Resultado de t-SNE

# 5. Exportar modelos de clustering
with open('models/kmeans_umap.pkl', 'wb') as f:
    pickle.dump(kmeans_umap, f)  # K-means entrenado en UMAP

with open('models/gmm_umap.pkl', 'wb') as f:
    pickle.dump(gmm_umap, f)  # GMM entrenado en UMAP

with open('models/kmeans_tsne.pkl', 'wb') as f:
    pickle.dump(kmeans_tsne, f)  # K-means entrenado en t-SNE

with open('models/gmm_tsne.pkl', 'wb') as f:
    pickle.dump(gmm_tsne, f)  # GMM entrenado en t-SNE

# 6. Exportar labels de clustering
clustering_results = {
    'kmeans_umap_labels': kmeans_umap.labels_,
    'gmm_umap_labels': gmm_umap.labels_,
    'kmeans_tsne_labels': kmeans_tsne.labels_,
    'gmm_tsne_labels': gmm_tsne.labels_
}

with open('models/clustering_labels.pkl', 'wb') as f:
    pickle.dump(clustering_results, f)

# 7. Exportar metadatos
metadata = {
    'feature_names': ['vpip', 'pfr', 'three_bet_pct', 'aggression_factor', 'cbet_pct'],
    'n_samples': len(X),
    'n_features': X.shape[1],
    'n_clusters': 4,
    'cluster_names': {
        0: 'Tight-Passive',
        1: 'Tight-Aggressive',
        2: 'Loose-Passive', 
        3: 'Loose-Aggressive'
    }
}

with open('models/metadata.pkl', 'wb') as f:
    pickle.dump(metadata, f)

print("✅ ¡Modelos exportados exitosamente!")
```

### 3. **Verifica los nombres de tus variables**
Antes de ejecutar, asegúrate de que estos nombres coincidan con las variables de tu notebook:
- `scaler` → Tu StandardScaler entrenado
- `X` → Datos originales (matriz con las 5 características)
- `X_scaled` → Datos normalizados 
- `umap_reducer` → Tu modelo UMAP entrenado
- `umap_result` → Resultados de UMAP (datos en 2D)
- `tsne_result` → Resultados de t-SNE (datos en 2D)
- `kmeans_umap` → K-means entrenado en datos UMAP
- `gmm_umap` → GMM entrenado en datos UMAP
- `kmeans_tsne` → K-means entrenado en datos t-SNE
- `gmm_tsne` → GMM entrenado en datos t-SNE

### 4. **Ejecuta la celda**
Esto creará una carpeta `models/` con todos los archivos `.pkl`

### 5. **Copia la carpeta models/**
Mueve o copia la carpeta `models/` que se creó al mismo directorio donde está tu `poker_clustering.py`

### 6. **Ejecuta tu Streamlit**
```bash
/home/gabo/Desktop/utec/MachineLearning/streamlit/.venv/bin/python -m streamlit run poker_clustering.py
```

---

## 🔍 **¿Cómo saber si funcionó?**

- ✅ Si ves "Modelos cargados exitosamente" → ¡Perfecto!
- ⚠️ Si ves "Usando datos sintéticos" → Revisa que la carpeta `models/` esté en el lugar correcto

---

## 🐛 **Troubleshooting común:**

### **Error: "No module named 'umap'"**
```bash
pip install umap-learn
```

### **Error: "FileNotFoundError"**
- Verifica que la carpeta `models/` esté en el mismo directorio que `poker_clustering.py`
- Asegúrate de que todos los archivos .pkl se crearon correctamente

### **Error: "Variable X not defined"**
- Revisa los nombres de las variables en el código de exportación
- Asegúrate de que todas las variables existen en tu notebook

### **Los nombres de variables comunes en notebooks de ML:**
```python
# Busca en tu notebook variables similares a:
df_final        # tus datos finales
X_train         # datos de entrenamiento
features_scaled # datos normalizados
reducer         # modelo UMAP/t-SNE
clusters        # resultados de clustering
```

---

## 📁 **Estructura de archivos esperada:**
```
streamlit/
├── poker_clustering.py
├── models/
│   ├── scaler.pkl
│   ├── X_original.pkl
│   ├── X_scaled.pkl
│   ├── umap_reducer.pkl
│   ├── umap_result.pkl
│   ├── tsne_result.pkl
│   ├── kmeans_umap.pkl
│   ├── gmm_umap.pkl
│   ├── kmeans_tsne.pkl
│   ├── gmm_tsne.pkl
│   ├── clustering_labels.pkl
│   └── metadata.pkl
```

---

¡Si tienes dudas o errores, me avisas y te ayudo! 🚀