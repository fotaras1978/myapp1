from __future__ import annotations
import streamlit as st
import math
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import numpy as np
    import pandas as pd
    import yfinance as yf
except ImportError:
    st.error("Λείπουν βιβλιοθήκες. Τρέξε στο cmd: pip install pandas numpy yfinance streamlit")
    raise SystemExit(1)

st.set_page_config(page_title="ΧΑΑ 📊 Επαγγελματικός Αναλυτής", layout="wide")

st.title("📊 Ποσοτική Ανάλυση & Σήματα — Χρηματιστήριο Αθηνών")
st.write("---")

# Κουμπί ανανέωσης στην κορυφή
if st.button("🔄 Ανανέωση Δεδομένων & Επανυπολογισμός Score"):
    st.cache_data.clear()
    st.rerun()

# ΔΙΟΡΘΩΜΕΝΗ ΛΙΣΤΑ ΜΕΤΟΧΩΝ ΜΕ ΤΑ ΣΩΣΤΑ TICKERS ΤΟΥ YAHOO FINANCE
STOCKS_MAP = {
    "National Bank (Εθνική)": "ETE.AT",
    "Alpha Bank": "ALPHA.AT",
    "Eurobank": "EUROB.AT",
    "Piraeus Bank (Πειραιώς)": "PIR.AT",
    "OPAP": "OPAP.AT",
    "OTE": "OTE.AT",
    "PPC (ΔΕΗ)": "PPC.AT",
    "Metlen (Μυτιληναίος)": "MYTIL.AT",
    "Jumbo": "BELA.AT",
    "Motor Oil": "MOH.AT",
    "Helleniq Energy (ΕΛΠΕ)": "ELPE.AT",
    "Titan Cement": "TITC.AT",
    "GEK Terna": "GEKTERNA.AT",
    "Lamda Development": "LAMDA.AT",
    "Aegean Airlines": "AEGN.AT",
    "Cenergy Holdings": "CENER.AT"
}

def num(x: Any, default=float("nan")) -> float:
    try:
        x = float(x)
        return x if not math.isnan(x) and not math.isinf(x) else default
    except Exception:
        return default

def clamp(x: float, lo=0.0, hi=100.0) -> float:
    return max(lo, min(hi, x))

def get_history(symbol: str) -> pd.DataFrame:
    df = yf.download(symbol, period="3y", interval="1d", auto_adjust=True, progress=False)
    if df.empty:
        return df

    if isinstance(df.columns, pd.MultiIndex):
        if "Close" in df.columns.get_level_values(0):
            df.columns = df.columns.get_level_values(0)
        else:
            df.columns = df.columns.get_level_values(-1)

    df.columns = [str(c).title() for c in df.columns]
    needed = ["Open", "High", "Low", "Close", "Volume"]
    if any(c not in df.columns for c in needed):
        return pd.DataFrame()

    return df[needed].dropna()

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]

    df["ret"] = c.pct_change()
    df["sma20"] = c.rolling(20).mean()
    df["sma50"] = c.rolling(50).mean()
    df["sma200"] = c.rolling(200).mean()

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()

    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    prev_close = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_close).abs(), (l - prev_close).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    df["atr_pct"] = df["atr"] / c

    df["vol20"] = v.rolling(20).mean()
    df["high20"] = h.rolling(20).max()
    df["low20"] = l.rolling(20).min()
    df["high252"] = h.rolling(252, min_periods=60).max()
    df["drawdown"] = c / df["high252"] - 1

    return df.dropna()

def trailing_return(close: pd.Series, days: int) -> float:
    if len(close) <= days:
        return float("nan")
    return num(close.iloc[-1]) / num(close.iloc[-days - 1]) - 1

def fundamental_score(info: dict) -> tuple[float, list[str], list[str]]:
    score = 50
    good, bad = [], []

    pe = num(info.get("trailingPE"))
    pb = num(info.get("priceToBook"))
    roe = num(info.get("returnOnEquity"))
    debt = num(info.get("debtToEquity"))
    margin = num(info.get("profitMargins"))
    div = num(info.get("dividendYield"))

    if pe > 0:
        if pe <= 18:
            score += 8; good.append("Λογικό P/E (Καλή αποτίμηση κερδών)")
        elif pe > 35:
            score -= 8; bad.append("Υψηλό P/E (Ακριβή μετοχή)")

    if pb > 0:
        if pb <= 1.5:
            score += 6; good.append("Λογική τιμή προς λογιστική αξία (P/B)")
        elif pb > 4:
            score -= 6; bad.append("Ακριβή τιμή προς λογιστική αξία (P/B)")

    if not math.isnan(roe):
        if roe >= 0.12:
            score += 8; good.append("Υψηλή απόδοση ιδίων κεφαλαίων (ROE)")
        elif roe < 0.04:
            score -= 6; bad.append("Χαμηλή απόδοση ιδίων κεφαλαίων (ROE)")

    if not math.isnan(debt):
        if debt <= 80:
            score += 5; good.append("Χαμηλό/Ελεγχόμενο χρέος")
        elif debt > 180:
            score -= 8; bad.append("Υψηλός δανεισμός / Χρέος")

    if not math.isnan(margin):
        if margin >= 0.12:
            score += 5; good.append("Ισχυρό περιθώριο κέρδους")
        elif margin < 0.03:
            score -= 5; bad.append("Χαμηλό περιθώριο κέρδους")

    if not math.isnan(div) and 0.02 <= div <= 0.08:
        score += 4; good.append("Ελκυστική μερισματική απόδοση")

    return clamp(score), good, bad

@st.cache_data(ttl=60)
def analyze(symbol: str) -> dict | None:
    df = get_history(symbol)
    if df.empty or len(df) < 180:
        return None

    df = add_indicators(df)
    if df.empty:
        return None

    try:
        info = yf.Ticker(symbol).info or {}
    except:
        info = {}

    last = df.iloc[-1]
    prev = df.iloc[-2]
    price = num(last["Close"])

    tech = 50
    good, bad = [], []

    if price > last["sma200"]:
        tech += 14; good.append("Τιμή πάνω από ΚΜΟ 200 ημερών (Μακροπρόθεσμη άνοδος)")
    else:
        tech -= 12; bad.append("Τιμή κάτω από ΚΜΟ 200 ημερών (Μακροπρόθεσμη πτώση)")

    if last["sma50"] > last["sma200"]:
        tech += 10; good.append("ΚΜΟ 50 πάνω από ΚΜΟ 200 (Χρυσός Σταυρός)")
    else:
        tech -= 8; bad.append("ΚΜΟ 50 κάτω από ΚΜΟ 200")

    if price > last["sma20"] and price > last["sma50"]:
        tech += 10; good.append("Θετική βραχυπρόθεσμη τάση")

    if last["macd"] > last["macd_signal"] and last["macd"] > prev["macd"]:
        tech += 8; good.append("Βελτίωση δυναμικής MACD")
    else:
        tech -= 4; bad.append("MACD χωρίς καθαρή επιβεβαίωση")

    rsi = num(last["rsi"])
    if 45 <= rsi <= 65:
        tech += 8; good.append("Υγιές RSI (Ισορροπημένη αγορά)")
    elif rsi > 75:
        tech -= 8; bad.append("Υπεραγορασμένο RSI (Κίνδυνος διόρθωσης)")
    elif rsi < 35:
        tech += 5; good.append("Χαμηλό RSI / Υπερπουλημένο (Ευκαιρία αγοράς)")

    r3 = trailing_return(df["Close"], 63)
    r6 = trailing_return(df["Close"], 126)
    
    fund, f_good, f_bad = fundamental_score(info)
    good += f_good
    bad += f_bad

    volatility = num(df["ret"].tail(252).std() * math.sqrt(252))
    atr_pct = num(last["atr_pct"])
    drawdown = num(last["drawdown"])
    liquidity = num((df.tail(20)["Close"] * df.tail(20)["Volume"]).mean())

    risk = 30
    if volatility > 0.45: risk += 18; bad.append("Υψηλή μεταβλητότητα τιμής")
    if drawdown < -0.25: risk += 12; bad.append("Μεγάλη πτώση από τα υψηλά έτους")

    tech = clamp(tech)
    risk = clamp(risk)
    total = clamp(0.60 * tech + 0.25 * fund + 0.15 * (100 - risk))

    if total >= 73 and risk <= 55:
        signal = "🔥 Εξαιρετική εικόνα (Σήμα ΑΓΟΡΑΣ)"
    elif total >= 58:
        signal = "⏳ Θετική εικόνα (Αναμονή για καλό σημείο εισόδου)"
    elif total >= 45:
        signal = "⚖️ Ουδέτερη εικόνα (Στάση αναμονής)"
    else:
        signal = "⚠️ Αδύναμη εικόνα (Προτεραιότητα στην προστασία κεφαλαίου)"

    return {
        "Μετοχή": symbol,
        "Τιμή (€)": price,
        "Συνολικό Σκορ (0-100)": round(total, 1),
        "Τεχνική Εικόνα (0-100)": round(tech, 1),
        "Κερδοφορία (0-100)": round(fund, 1),
        "Επίπεδο Ρίσκου (0-100)": round(risk, 1),
        "Επενδυτικό Σήμα": signal,
        "RSI (14 ημέρες)": round(rsi, 1),
        "Πτώση από Υψηλά Έτους %": round(drawdown * 100, 1),
        "Στήριξη (€)": round(num(last["low20"]), 2),
        "Αντίσταση (€)": round(num(last["high20"]), 2),
        "Στοπ Λος / Ακύρωση (€)": round(price - 2 * num(last["atr"]), 2),
        "Στόχος Κέρδους (€)": round(price + 2 * num(last["atr"]), 2),
        "Θετικά Στοιχεία": "; ".join(good[:4]),
        "Σημεία Προσοχής": "; ".join(bad[:4]),
    }

# Εκτέλεση ανάλυσης για όλες τις μετοχές
results = []
with st.spinner("Γίνεται λήψη live δεδομένων και υπολογισμός των δεικτών..."):
    for name, symbol in STOCKS_MAP.items():
        res = analyze(symbol)
        if res:
            res["Μετοχή"] = name
            results.append(res)

df_all = pd.DataFrame(results).sort_values(by="Συνολικό Σκορ (0-100)", ascending=False)

# Εμφάνιση του Πίνακα
st.header("📊 Πίνακας Live Αξιολόγησης Μετοχών (Ταξινομημένος κατά Σκορ)")
st.dataframe(df_all[['Μετοχή', 'Τιμή (€)', 'Συνολικό Σκορ (0-100)', 'Επενδυτικό Σήμα', 'RSI (14 ημέρες)', 'Πτώση από Υψηλά Έτους %', 'Στοπ Λος / Ακύρωση (€)', 'Στόχος Κέρδους (€)']], use_container_width=True)

# Επεξηγηματικό κουτί για τις 3 τελίτσες και τους δείκτες
st.info("""
### 📘 Οδηγός Ερμηνείας & Ρυθμίσεων (Ελληνικά)
* **Συνολικό Σκορ:** Υπολογίζεται αυτόματα (60% Τεχνική Τάση, 25% Κερδοφορία Εταιρείας, 15% Χαμηλό Ρίσκο). Όσο μεγαλύτερο, τόσο καλύτερη η ευκαιρία.
* **Στοπ Λος / Ακύρωση:** Η τιμή ασφαλείας. Αν η μετοχή πέσει κάτω από εκεί, το ανοδικό σενάριο ακυρώνεται και πρέπει να βγεις για προστασία του κεφαλαίου σου.
* **Στόχος Κέρδους:** Η τιμή-στόχος όπου αναμένεται να φτάσει η μετοχή βραχυπρόθεσμα για να εισπράξεις τα κέρδη σου.

⚙️ **Τι σημαίνουν οι 3 τελίτσες στις στήλες:**
1. **Sort ascending:** Ταξινόμηση από το μικρότερο στο μεγαλύτερο (π.χ. για να δεις ποια έχει τη χαμηλότερη τιμή).
2. **Sort descending:** Ταξινόμηση από το μεγαλύτερο στο μικρότερο (π.χ. για να δεις ποια έχει το υψηλότερο Σκορ).
3. **Clear sort:** Επαναφορά του πίνακα στην αρχική του μορφή.
4. **Search:** Γρήγορη αναζήτηση μιας συγκεκριμένης εταιρείας γράφοντας απλά το όνομά της.
""")

# --- ΖΩΝΤΑΝΟΣ ΨΗΦΙΑΚΟΣ ΑΝΑΛΥΤΗΣ ---
st.write("---")
st.header("🤖 Live Ψηφιακός Αναλυτής")
st.write("Επίλεξε μια μετοχή για να σου εξηγήσει ο αναλυτής ακριβώς τι συμβαίνει:")

στοχος_μετοχη = st.selectbox("Επίλεξε μετοχή για ανάλυση:", df_all['Μετοχή'].tolist())
ερώτηση = st.radio(
    "Τι θέλεις να εξετάσει ο αναλυτής;",
    [
        "Γιατί να αγοράσω αυτή τη μετοχή ενώ έχει πτώση από τα υψηλά της;",
        "Δείξε μου αναλυτικά όλα τα Θετικά και Αρνητικά στοιχεία της.",
        "Πού πρέπει να αγοράσω και πού να βάλω Stop Loss;"
    ]
)

# Εύρεση των δεδομένων της συγκεκριμένης μετοχής
r = df_all[df_all['Μετοχή'] == στοχος_μετοχη].iloc[0]

if st.button("📊 Έναρξη Ζωντανής Ανάλυσης"):
    st.subheader(f"🔍 Πόρισμα Αναλυτή για: {στοχος_μετοχη}")
    
    if ερώτηση == "Γιατί να αγοράσω αυτή τη μετοχή ενώ έχει πτώση από τα υψηλά της;":
        st.write(f"Η μετοχή διαπραγματεύεται στα **{r['Τιμή (€)']} €** και βρίσκεται στο **{r['Πτώση από Υψηλά Έτους %']}%** μακριά από την κορυφή της.")
        if r['Πτώση από Υψηλά Έτους %'] <= -15:
            st.write(f"👉 **Η μεγάλη πτώση δημιουργεί προϋποθέσεις χρυσής ευκαιρίας.** Επειδή η εταιρεία έχει κερδοφορία με βαθμό **{r['Κερδοφορία (0-100)']}/100**, αγοράζεις μια υγιή επιχείρηση με έκπτωση.")
            if r['RSI (14 ημέρες)'] <= 40:
                st.write(f"✔️ Ο δείκτης πίεσης RSI είναι χαμηλά (**{r['RSI (14 ημέρες)']}**), που σημαίνει ότι οι πωλητές έχουν εξαντληθεί και η μετοχή είναι έτοιμη για ανοδική αντίδραση.")
            st.write(f"📈 **Τελικό Συμπέρασμα:** {r['Επενδυτικό Σήμα']}.")
        else:
            st.write("👉 Η μετοχή δεν έχει υποστεί μεγάλη πτώση ακόμα, κρατάει καλά τις δυνάμεις της κοντά στα υψηλά της.")

    elif ερώτηση == "Δείξε μου αναλυτικά όλα τα Θετικά και Αρνητικά στοιχεία της.":
        st.write(f"📊 **Στατιστική Ακτινογραφία (Σκορ: {r['Συνολικό Σκορ (0-100)']}/100):**")
        st.success(f"🟢 **Θετικά σημεία:** {r['Θετικά Στοιχεία'] if r['Θετικά Στοιχεία'] else 'Δεν εντοπίστηκαν ισχυρά τεχνικά σημεία.'}")
        st.warning(f"🔴 **Σημεία προσοχής / Ρίσκα:** {r['Σημεία Προσοχής'] if r['Σημεία Προσοχής'] else 'Η μετοχή δεν παρουσιάζει ιδιαίτερα ρίσκα.'}")

    elif ερώτηση == "Πού πρέπει να αγοράσω και πού να βάλω Stop Loss;":
        st.write(f"📌 **Στρατηγικό Πλάνο Συναλλαγής για την {στοχος_μετοχη}:**")
        st.write(f"* **Τρέχουσα Τιμή:** {r['Τιμή (€)']} €")
        st.write(f"* **Σημείο Εισόδου (Αγορά):** Κοντά στα τρέχοντα επίπεδα ή στη Στήριξη των **{r['Στήριξη (€)']} €**.")
        st.write(f"* **Επίπεδο Ασφαλείας (Stop Loss):** Στα **{r['Στοπ Λος / Ακύρωση (€)']} €**. Αν η τιμή διασπάσει αυτό το επίπεδο προς τα κάτω, βγαίνεις αμέσως για να μην χάσεις κεφάλαιο.")
        st.write(f"* **Στόχος Είσπραξης Κερδών:** Στα **{r['Στόχος Κέρδους (€)']} €**.")
