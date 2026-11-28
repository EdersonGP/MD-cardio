"""Experimento final multisemilla (LogisticRegression, RandomForest, 1D-CNN).

COSTO: ~3 min por semilla de CNN en CPU (≈15 min en total). No se ejecuta nada sin la
bandera explícita --confirmar-entrenamiento. Nunca reemplaza resultados existentes en
resultados/nuevo_experimento/final/: reanuda las ejecuciones faltantes.

Uso (desde la raíz del proyecto, con el entorno de requirements.txt):
    python scripts/entrenar_experimento_final.py --confirmar-entrenamiento
"""
from pathlib import Path
import argparse
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".jupyter_runtime/matplotlib"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--confirmar-entrenamiento", action="store_true",
                        help="Obligatoria: confirma que se desea entrenar.")
    args = parser.parse_args()
    if not args.confirmar_entrenamiento:
        parser.error("Falta --confirmar-entrenamiento: no se ejecuta ningún entrenamiento.")
    from src import protocolo
    import tensorflow as tf
    tf.config.experimental.enable_op_determinism()
    print("Particiones:", protocolo.asegurar_particiones())
    tabla = protocolo.ejecutar_experimento_final()
    print(protocolo.resumen_estadistico(tabla, "test").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
