import os
import pickle

# Requiere que ya hayas ejecutado las celdas de carga/escalado
if "df_reduced" not in globals() or "df_scaled" not in globals():
    raise RuntimeError("Ejecuta primero las celdas de carga y escalado.")

os.makedirs("models", exist_ok=True)

# Datos originales y escalados
X_original = df_reduced[vars_num].copy()
X_scaled = df_scaled[vars_num].copy()

with open("models/X_original.pkl", "wb") as f:
    pickle.dump(X_original, f)

with open("models/X_scaled.pkl", "wb") as f:
    pickle.dump(X_scaled, f)

# Guardamos el escalador por si lo necesitas luego
with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# Reducidores y embeddings
with open("models/umap_model.pkl", "wb") as f:
    pickle.dump(umap_model, f)

with open("models/umap_result.pkl", "wb") as f:
    pickle.dump(umap_result, f)

with open("models/tsne_model.pkl", "wb") as f:
    pickle.dump(tsne, f)

with open("models/tsne_result.pkl", "wb") as f:
    pickle.dump(tsne_result, f)

# Modelos de clustering
with open("models/kmeans_umap.pkl", "wb") as f:
    pickle.dump(kmeans, f)

with open("models/gmm_umap.pkl", "wb") as f:
    pickle.dump(gmm, f)

with open("models/hdbscan_umap.pkl", "wb") as f:
    pickle.dump(hdb, f)

with open("models/kmeans_tsne.pkl", "wb") as f:
    pickle.dump(kmeans_tsne, f)

with open("models/gmm_tsne.pkl", "wb") as f:
    pickle.dump(gmm_tsne, f)

with open("models/hdbscan_tsne.pkl", "wb") as f:
    pickle.dump(hdb_tsne, f)

print("Modelos y datos exportados en la carpeta 'models'.")
