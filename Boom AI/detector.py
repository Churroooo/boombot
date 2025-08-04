import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Dataset básico
data = {
    'text': [
        '¡Gana dinero fácil desde casa!',
        'Tu factura está disponible',
        'Haz clic aquí para reclamar tu premio',
        'Nos vemos mañana en la oficina',
        'OFERTA LIMITADA: 2x1 solo hoy',
        '¿Quieres almorzar conmigo hoy?',
        'Este es un mensaje de tu banco',
        'Compra ahora y recibe un regalo gratis',
    ],
    'label': ['spam', 'safe', 'spam', 'safe', 'spam', 'safe', 'safe', 'spam']
}

# Entrenamiento
df = pd.DataFrame(data)
df['label'] = df['label'].map({'safe': 0, 'spam': 1})
X = df['text']
y = df['label']

vectorizer = CountVectorizer()
X_vec = vectorizer.fit_transform(X)

model = MultinomialNB()
model.fit(X_vec, y)

# Función para usar en el bot
def clasificar_mensaje(texto):
    texto_vec = vectorizer.transform([texto])
    resultado = model.predict(texto_vec)[0]
    return "SPAM" if resultado == 1 else "NO SPAM"