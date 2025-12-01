import pickle
import os
from pathlib import Path

# Inspeccionar los modelos cargados
models_path = Path("models")

print("🔍 Inspeccionando archivos de modelos...")
print("="*50)

for pkl_file in models_path.glob("*.pkl"):
    print(f"\n📁 Archivo: {pkl_file.name}")
    try:
        with open(pkl_file, "rb") as f:
            data = pickle.load(f)
        
        if hasattr(data, '__class__'):
            print(f"   Tipo: {type(data).__name__}")
        
        if hasattr(data, 'shape'):
            print(f"   Forma: {data.shape}")
        elif hasattr(data, '__len__'):
            print(f"   Longitud: {len(data)}")
        
        if isinstance(data, dict):
            print(f"   Keys: {list(data.keys())}")
            
        print(f"   ✅ Carga exitosa")
        
    except Exception as e:
        print(f"   ❌ Error: {e}")

print("\n" + "="*50)
print("✅ Inspección completada")