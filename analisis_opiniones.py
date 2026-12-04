import os
import string
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer

# cargo el csv con ruta relativa para que funcione en github y codespaces
datos = pd.read_csv("dataset_opiniones.csv")

# ==========================================
# 1. EXPLORACION INICIAL
# ==========================================
print("--- PASO 1: EXPLORACION INICIAL ---")
print("Total de comentarios:", len(datos))

print("\nDatos vacios por columna:")
print(datos.isnull().sum())

print("\nComentarios por area:")
print(datos["area"].value_counts())

print("\nComentarios por polaridad de referencia:")
print(datos["polaridad_referencia"].value_counts())

print("\nTabla area vs polaridad:")
print(pd.crosstab(datos["area"], datos["polaridad_referencia"]))

# cuento las palabras de cada comentario para sacar el promedio
suma_palabras = 0
for texto in datos["comentario"]:
    palabras = str(texto).split()
    suma_palabras = suma_palabras + len(palabras)

promedio_palabras = suma_palabras / len(datos)
print(f"\nPromedio de palabras por comentario: {promedio_palabras:.2f}")


# ==========================================
# 2. LIMPIEZA Y LEMATIZACION
# ==========================================
stopwords_es = [
    "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las", "por",
    "un", "para", "con", "no", "una", "su", "al", "lo", "como", "mas", "más",
    "pero", "sus", "le", "ya", "o", "este", "si", "sí", "porque", "esta",
    "entre", "cuando", "muy", "sin", "sobre", "tambien", "también", "me",
    "hasta", "hay", "donde", "quien", "desde", "todo", "nos", "durante",
    "todos", "uno", "les", "ni", "contra", "otros", "ese", "eso", "ante",
    "ellos", "esto", "antes", "algunos", "unos", "yo", "otro", "otras", "otra",
    "tanto", "esa", "estos", "mucho", "nada", "muchos", "poco", "ella",
    "estar", "estas", "algunas", "algo", "nosotros", "mi", "mis", "tu", "tus",
    "es", "son", "fue", "eran", "ser", "tiene", "tienen", "cada", "vez", "va",
    "van", "hace", "hacen"
]

# intento cargar spacy si esta disponible; si no, uso una funcion basica de respaldo
usar_spacy = False
try:
    import spacy
    nlp = spacy.load("es_core_news_sm")
    usar_spacy = True
except Exception:
    usar_spacy = False


def lematizar_basico(palabra):
    # reglas sencillas por si no esta instalado el modelo es_core_news_sm
    if len(palabra) <= 3:
        return palabra
    if palabra.endswith("aciones") or palabra.endswith("iciones"):
        return palabra[:-7] + "acion"
    if palabra.endswith("ando") or palabra.endswith("iendo"):
        return palabra[:-4] + "ar"
    if palabra.endswith("es") and len(palabra) > 4:
        return palabra[:-2]
    if palabra.endswith("s") and len(palabra) > 4:
        return palabra[:-1]
    return palabra


def limpiar_texto(texto):
    texto = str(texto).lower()

    # quito enlaces web si aparecen
    sin_enlaces = []
    for p in texto.split():
        if not (p.startswith("http://") or p.startswith("https://") or p.startswith("www.")):
            sin_enlaces.append(p)
    texto = " ".join(sin_enlaces)

    # quito puntuacion y numeros
    texto_limpio_chars = ""
    for caracter in texto:
        if (
            caracter not in string.punctuation
            and caracter not in "¿¡…“”‘’—–"
            and not caracter.isdigit()
        ):
            texto_limpio_chars = texto_limpio_chars + caracter
        else:
            texto_limpio_chars = texto_limpio_chars + " "

    palabras = texto_limpio_chars.split()
    resultado = []

    for palabra in palabras:
        if palabra not in stopwords_es and len(palabra) > 1:
            if usar_spacy:
                doc = nlp(palabra)
                lema = doc[0].lemma_.lower()
            else:
                lema = lematizar_basico(palabra)

            if lema not in stopwords_es and len(lema) > 1:
                resultado.append(lema)

    return " ".join(resultado)


datos["comentario_limpio"] = datos["comentario"].apply(limpiar_texto)

print("\n--- PASO 2: COMPARACION DE 5 COMENTARIOS ---")
tabla_5 = datos.head(5)[["id", "comentario", "comentario_limpio"]]
print(tabla_5.to_string(index=False))


# ==========================================
# 3. EXTRACCION TF-IDF (UNIGRAMAS Y BIGRAMAS)
# ==========================================
os.makedirs("graficas", exist_ok=True)

# 15 terminos mas relevantes en comentarios negativos
df_negativos = datos[datos["polaridad_referencia"] == "Negativa"]
vec_neg = TfidfVectorizer(ngram_range=(1, 2))
X_neg = vec_neg.fit_transform(df_negativos["comentario_limpio"])

promedios_neg = X_neg.mean(axis=0).A1
terminos_neg = vec_neg.get_feature_names_out()

df_top_neg = pd.DataFrame({"termino": terminos_neg, "peso": promedios_neg})
df_top_neg = df_top_neg.sort_values(by="peso", ascending=False).head(15)

plt.figure(figsize=(9, 5))
plt.barh(df_top_neg["termino"][::-1], df_top_neg["peso"][::-1], color="tomato")
plt.title("Top 15 terminos y frases TF-IDF en comentarios negativos")
plt.xlabel("Peso TF-IDF promedio")
plt.ylabel("Termino o bigrama")
plt.tight_layout()
plt.savefig("graficas/top15_negativos.png")
plt.close()

# comparacion de terminos por area
areas = datos["area"].unique()
pesos_area = {}
lista_terminos = []

for area in areas:
    sub_area = datos[datos["area"] == area]
    vec_a = TfidfVectorizer(ngram_range=(1, 2))
    X_a = vec_a.fit_transform(sub_area["comentario_limpio"])
    serie_a = pd.Series(X_a.mean(axis=0).A1, index=vec_a.get_feature_names_out()).sort_values(ascending=False)
    pesos_area[area] = serie_a
    for term in serie_a.head(3).index:
        if term not in lista_terminos:
            lista_terminos.append(term)

df_areas = pd.DataFrame(0.0, index=lista_terminos, columns=areas)
for area in areas:
    for term in lista_terminos:
        if term in pesos_area[area].index:
            df_areas.loc[term, area] = pesos_area[area][term]

df_areas.plot(kind="bar", figsize=(11, 5))
plt.title("Terminos TF-IDF mas frecuentes por area")
plt.xlabel("Termino o bigrama")
plt.ylabel("Peso TF-IDF promedio")
plt.xticks(rotation=35, ha="right")
plt.legend(title="Area")
plt.tight_layout()
plt.savefig("graficas/comparacion_areas.png")
plt.close()

print("\n--- PASO 3: GRAFICAS GENERADAS EN 'graficas/' ---")


# ==========================================
# 4. ANALISIS DE SENTIMIENTO POR REGLAS/LEXICO
# ==========================================
palabras_positivas = [
    "claridad", "practicos", "prácticos", "practica", "práctica", "rapido", "rápido",
    "amable", "puntuales", "excelente", "buena", "bueno", "buenos", "buenas",
    "actualizados", "util", "útil", "facil", "fácil", "eficiente", "acceso",
    "cumple", "limpieza", "silenciosas", "comodas", "cómodas", "intuitiva",
    "seguro", "iluminacion", "iluminación", "paciencia", "disposicion", "disposición"
]

palabras_negativas = [
    "cae", "frustrante", "no", "nunca", "falta", "faltan", "mal", "mala", "malo",
    "lento", "lenta", "problema", "problemas", "nadie", "demasiado", "dudas",
    "esperando", "necesitan", "urgente", "pesima", "pésima", "inestable",
    "poca", "retraso", "error", "deterioradas", "incomodas", "incómodas",
    "desactualizado", "ruido", "interrumpe", "altos", "confusas", "contradictorias",
    "imposible"
]


def analizar_sentimiento(texto):
    palabras = str(texto).lower().split()
    puntaje = 0

    for i in range(len(palabras)):
        palabra_actual = palabras[i].strip(".,;:!?\"'()¿¡")
        palabra_anterior = palabras[i - 1].strip(".,;:!?\"'()¿¡") if i > 0 else ""

        if palabra_actual in palabras_positivas:
            if palabra_anterior in ["no", "poco", "sin"]:
                puntaje = puntaje - 1
            else:
                puntaje = puntaje + 1
        elif palabra_actual in palabras_negativas:
            if palabra_anterior == "sin":
                puntaje = puntaje + 1
            else:
                puntaje = puntaje - 1

    if puntaje > 0:
        return "Positiva"
    elif puntaje < 0:
        return "Negativa"
    else:
        return "Neutra"


datos["polaridad_calculada"] = datos["comentario"].apply(analizar_sentimiento)

coincidencias = 0
for _, fila in datos.iterrows():
    if fila["polaridad_calculada"] == fila["polaridad_referencia"]:
        coincidencias = coincidencias + 1

porcentaje_coincidencia = (coincidencias / len(datos)) * 100

print("\n--- PASO 4: ANALISIS DE SENTIMIENTO ---")
print(f"Coincidencias con polaridad_referencia: {coincidencias} de {len(datos)} ({porcentaje_coincidencia:.2f}%)")
print("\nComparacion (Referencia vs Calculada):")
print(pd.crosstab(datos["polaridad_referencia"], datos["polaridad_calculada"]))

print("\n3 casos donde el programa se equivoco:")
casos_error = [34, 20, 5]
for id_com in casos_error:
    fila = datos[datos["id"] == id_com].iloc[0]
    print(f"- ID {fila['id']} ({fila['area']}) | Referencia: {fila['polaridad_referencia']} | Calculada: {fila['polaridad_calculada']}")
    print(f"  Comentario: {fila['comentario']}")