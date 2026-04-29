import streamlit as st
import sympy as sp
from sympy.calculus.util import continuous_domain
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import pytesseract
import re

# Configurazione Pagina
st.set_page_config(page_title="Analizzatore Funzioni Pro", layout="wide")

# --- FUNZIONI DI SUPPORTO ---
def correggi_sintassi(testo):
    t = testo.lower().replace('^', '**').replace('ln', 'log').replace('e^', 'exp')
    t = re.sub(r'(\d)([a-z])', r'\1*\2', t)
    return t

def analizza_funzione(raw_input):
    x = sp.symbols('x')
    f_expr = sp.sympify(correggi_sintassi(raw_input))
    
    # Dominio
    dom = continuous_domain(f_expr, x, sp.S.Reals)
    
    # Intersezioni
    int_y = f_expr.subs(x, 0) if dom.contains(0) else "N/A"
    zeri = [z.evalf() for z in sp.solve(f_expr, x) if z.is_real]
    
    # Derivata e Max/Min
    f_prime = sp.diff(f_expr, x)
    punti_critici = sp.solve(f_prime, x)
    max_min = []
    for p in punti_critici:
        if p.is_real:
            valore = f_expr.subs(x, p)
            tipo = "Massimo" if sp.diff(f_prime, x).subs(x, p) < 0 else "Minimo"
            max_min.append((float(p), float(valore), tipo))
            
    # Asintoti
    den = sp.denom(f_expr)
    as_v = [float(z.evalf()) for z in sp.solve(den, x) if z.is_real]
    l_inf = sp.limit(f_expr, x, sp.oo)
    as_o = float(l_inf) if l_inf.is_finite else None
    
    return f_expr, dom, int_y, zeri, max_min, as_v, as_o

# --- INTERFACCIA STREAMLIT ---
st.title("📈 Analizzatore Avanzato di Funzioni")
st.markdown("Studia la tua funzione, visualizza il grafico e scarica i risultati per Word.")

with st.sidebar:
    st.header("Input Funzione")
    
    # Opzione OCR
    uploaded_file = st.file_uploader("Carica foto funzione (JPG/PNG)", type=["jpg", "jpeg", "png"])
    input_default = ""
    if uploaded_file:
        img = Image.open(uploaded_file)
        input_default = pytesseract.image_to_string(img).strip().split('\n')[0]
        st.success("Testo estratto!")

    funzione_testo = st.text_input("Inserisci f(x):", value=input_default, placeholder="es: (x**2 - 1) / (x - 2)")
    
    colore_grafico = st.color_picker("Colore linea funzione", "#3498db")
    range_x = st.slider("Range visualizzazione X", 5, 50, 15)

# --- LOGICA DI CALCOLO E VISUALIZZAZIONE ---
if funzione_testo:
    try:
        f_expr, dom, int_y, zeri, max_min, as_v, as_o = analizza_funzione(funzione_testo)
        
        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("📊 Analisi Matematica")
            report = f"""**Equazione:** $f(x) = {sp.latex(f_expr)}$
            
**1. Dominio:** `{dom}`
            
**2. Intersezioni:**
*   Asse Y: `(0, {int_y})`
*   Asse X: `{[(round(float(z), 2), 0) for z in zeri] if zeri else 'Nessuna'}`
            
**3. Asintoti:**
*   Verticali: `{['x='+str(round(v,2)) for v in as_v] if as_v else 'Nessuno'}`
*   Orizzontale: `{'y='+str(round(as_o,2)) if as_o is not None else 'Nessuno'}`
            
**4. Punti Critici:**
{chr(10).join([f"* {m[2]}: `({round(m[0],2)}, {round(m[1],2)})`" for m in max_min]) if max_min else "* Nessun punto trovato"}
"""
            st.markdown(report)
            st.info("💡 Puoi copiare questo testo direttamente in Word.")

        with col2:
            st.subheader("📈 Grafico")
            fig, ax = plt.subplots()
            x_vals = np.linspace(-range_x, range_x, 1000)
            f_num = sp.lambdify(sp.symbols('x'), f_expr, "numpy")
            
            # Plot Funzione
            y_vals = np.array([float(f_num(val)) if val in dom else np.nan for val in x_vals])
            y_vals[np.abs(y_vals) > 50] = np.nan # Evita linee verticali matte
            ax.plot(x_vals, y_vals, color=colore_grafico, lw=2, label="f(x)")
            
            # Asintoti
            for v in as_v: ax.axvline(v, color='red', linestyle='--', alpha=0.6)
            if as_o is not None: ax.axhline(as_o, color='orange', linestyle='--', alpha=0.6)
            
            # Punti
            for z in zeri: ax.plot(float(z), 0, 'ro')
            for m in max_min: ax.plot(m[0], m[1], 'go')

            ax.axhline(0, color='black', lw=0.8); ax.axvline(0, color='black', lw=0.8)
            ax.set_ylim(-15, 15)
            ax.grid(True, alpha=0.3)
            
            st.pyplot(fig)
            
            # Bottone Download Immagine
            plt.savefig("grafico.jpg", dpi=300)
            with open("grafico.jpg", "rb") as file:
                st.download_button("📥 Scarica Grafico JPG", file, "studio_funzione.jpg", "image/jpeg")

    except Exception as e:
        st.error(f"Errore nel calcolo: {e}")
else:
    st.info("Inserisci una funzione nella barra laterale per iniziare.")