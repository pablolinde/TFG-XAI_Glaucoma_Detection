## TFG: análisis de las potencialidades de los transformers en el diagnóstico de glaucoma: diseño de un sistema de cribado eficiente y explicable.

Trabajo Fin de Grado en Ciencia e Ingeniería de Datos (UPCT).
**Autor:** Pablo Alberto Linde Hernández · **Director:** José Luis Sancho
**Memoria completa:** [tfg.pdf](tfg.pdf)

![Los diez biomarcadores del glaucoma](src/SINTOMAS.png)

## Qué hace

A partir de retinografías del reto [JustRAIGS](https://justraigs.grand-challenge.org/), el sistema:

1. **Clasifica** cada ojo como glaucoma derivable (RG) o no derivable (NRG), comparando una CNN (EfficientNet-B0) con un transformer (SwinV2-Tiny).
2. **Cuantifica la incertidumbre** de cada predicción con procesos gaussianos variacionales dispersos (SVGP) o con un ensamble de 5 modelos.
3. **Explica la decisión** con mapas Grad-CAM, Attention Rollout y mapas de varianza.
4. **Explora la detección de síntomas concretos** (10 biomarcadores estructurales).

## Resultados

Conjunto de test, con el umbral fijado al 95 % de especificidad:

| Modelo | AUC-ROC | AUC-PR |
|---|---|---|
| CNN (EfficientNet-B0) | 0.971 | 0.708 |
| **ViT (SwinV2-Tiny)** | **0.981** | **0.794** |

El transformer deja 42 casos de glaucoma sin detectar, frente a los 74 de la CNN. La detección aislada de síntomas, en cambio, no resultó fiable por la escasez de datos. El detalle está en la memoria.

## Estructura

```
├── tfg.pdf               Memoria
├── eda.ipynb             Análisis exploratorio y visualización del preprocesado
├── data/JustRAIGS/       Etiquetas y particiones en CSV (sin las imágenes)
├── imgs/                 Figuras
└── src/
    ├── configs.yaml          Configuración central: rutas, modelos, hiperparámetros
    ├── fix_labels.py         Limpieza de etiquetas
    ├── split.py              Particiones train / val / test (70 / 15 / 15)
    ├── preprocess.py         Recorte del disco óptico (PVBM) y CLAHE
    ├── data.py, models.py, metrics.py, utils.py
    ├── uncertainty.py        SVGP y ensamble
    ├── cnn_*.py              Entrenamiento, test, gráficas y XAI de la CNN
    ├── vit_*.py              Lo mismo para el ViT
    └── vit_multilabel_*.py   Modelos por síntoma
```

## Instalación

Desarrollado con una NVIDIA RTX 3060 (12 GB). `requirements.txt` fija PyTorch 2.5.1 para CUDA 12.1:

```bash
pip install -r src/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

El repositorio **no incluye las retinografías ni los modelos entrenados**. Descarga las imágenes de JustRAIGS y colócalas en `data/JustRAIGS/`.

## Uso

Todo se controla desde `src/configs.yaml`. Desde `src/`:

```bash
# 1. Datos (los CSV resultantes ya están en el repositorio)
python fix_labels.py
python split.py

# 2. Preprocesado de las imágenes
python preprocess.py

# 3. Entrenamiento, evaluación, gráficas y explicabilidad
python vit_train.py      # o cnn_train.py
python vit_test.py       # o cnn_test.py
python vit_plots.py      # o cnn_plots.py
python vit_xai.py        # o cnn_xai.py

# Un síntoma concreto
python vit_multilabel_train.py --symptom LD
```

Claves de `configs.yaml` que conviene revisar antes de entrenar:

- `cache.run`: carpeta generada por `preprocess.py` que usará el entrenamiento.
- `train.vit.uncertainty.mode`: `none`, `ensemble` o `svgp`.
- `train.vit.uncertainty.svgp.backbone_init`: por defecto parte de un checkpoint propio que no está en el repositorio; usa `pretrained` para partir de ImageNet.
- `runs`: ejecuciones que se evalúan en test, gráficas y XAI.

## Aviso

Proyecto académico: no es un producto sanitario ni sirve para diagnosticar. Los datos de JustRAIGS se rigen por las condiciones de sus autores.
