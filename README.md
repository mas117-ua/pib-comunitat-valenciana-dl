# Predicción del PIB de la Comunitat Valenciana con tweets y deep learning

> 🇬🇧 English version below.

Estimación de la variación trimestral del PIB de la Comunitat Valenciana a partir de tweets y del PIB del trimestre anterior, con un modelo **multimodal** (texto + valor numérico) en Keras. Práctica de *Desafíos de la Programación* (Grado en Ingeniería Informática, Universidad de Alicante, 2025). Está basada en los trabajos de Ortega-Bastida, Gallego, Rico-Juan y Albarrán (2020, 2021).

**Resultado: el MAE baja de 5,95 a 1,90 puntos y el RMSE de 6,25 a ≈3,4. La mejora es significativa (Wilcoxon, p = 0,00002).**

![Predicción multimodal](figures/03_multimodal_prediction.png)

## Qué hice

### Nivel básico
- **Preprocesado de tweets:** minúsculas, eliminación de URLs, menciones y números, stopwords de NLTK y *stemming*.
- **MLP con bag-of-words** (las 1.200 palabras más frecuentes): RMSE 6,35, MAE 6,04. Uso 5 épocas a propósito, porque todos los tweets de un trimestre comparten la misma etiqueta y con más épocas el modelo memoriza.
- **RNN simple** (embedding de 32 + SimpleRNN): RMSE 6,25, MAE 5,95.
- **Wilcoxon MLP vs RNN:** p = 0,29. No hay diferencia significativa y los dos modelos base se quedan cerca de la media.

### Nivel medio
- **Emojis como señal de sentimiento:** en vez de borrarlos, los agrupo en `EMOJI_POS`, `EMOJI_NEG` y `EMOJI_DUDA`.
- **Modelo multimodal con dos ramas:**
  - texto → Embedding(64) → **BiLSTM(64)** → Dropout(0,3)
  - PIB del trimestre anterior → Dense(16)
  - las dos se unen en `Concatenate` → Dense(32) → Dropout → salida lineal

  ![Arquitectura](figures/02_multimodal_model.png)

- **Resultado:** MAE 1,90 (frente a 5,95). Wilcoxon contra el mejor modelo básico: p = 0,00002.

  ![Básico vs medio](figures/04_basic_vs_medium.png)

- **Análisis de errores:** el peor trimestre es 2012-Q1. Es el primero de la serie, así que no hay "PIB anterior" y el modelo solo tiene los tweets. Este caso confirma el valor de la rama numérica.
- **Explicabilidad con LIME:** palabras como *triplic*, *crecimient* o *industrial* empujan la predicción hacia arriba, y *preferent*, *deud* o *abandon* hacia abajo. También aparece un sesgo histórico: *rajoy* pesa en negativo porque coincide con los años de crisis.

## Cómo ejecutarlo

Abre `pib_comunitat_valenciana.ipynb` en Google Colab con GPU. El notebook descarga los datos de la asignatura.

```bash
pip install tensorflow scikit-learn nltk lime scipy matplotlib pandas
```

`IA_log.md` recoge las consultas a IA (Gemini) que hice durante la práctica, tal como pedía el enunciado.

---

## 🇬🇧 English

Predicting the quarterly GDP change of the Valencian Community from tweets and the previous quarter's GDP, using a **multimodal** Keras model (text + numeric input). Coursework for *Programming Challenges* (University of Alicante, 2025).

**Result: MAE dropped from 5.95 to 1.90 and RMSE from 6.25 to ≈3.4. The improvement is significant (Wilcoxon, p = 0.00002).**

- Tweet preprocessing (regex cleanup, NLTK stopwords, stemming). Baselines: bag-of-words MLP and SimpleRNN. Their difference is not significant (p = 0.29).
- Emojis kept as sentiment tokens (`EMOJI_POS/NEG/DUDA`).
- Two-branch model: an Embedding + BiLSTM text branch concatenated with a dense branch for the previous quarter's GDP.
- Error analysis: the worst quarter is the first one, which has no previous GDP. LIME explanations show which words push the prediction up or down, including a historical bias.
