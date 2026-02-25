# MNIST – ML vs CNN med Streamlit

Projekt inom kursen Machine Learning.  
Syftet var att jämföra en klassisk ML-modell med en CNN och implementera den bästa modellen i en fungerande applikation.

## Dataset
MNIST (70 000 bilder, 28×28 pixlar, siffror 0–9).

## Modeller
- **LinearSVC** – baseline (784 features).
- **CNN** – bevarar bildstruktur och gav bättre prestanda.

## Utvärdering
Jämförelse med accuracy och confusion matrix.  
CNN visade bättre generalisering.

# >Appen öppnas på: http://localhost:8501

## Slutsats
- Preprocessing är avgörande.
- CNN är bättre lämpad för bildklassificering än klassisk ML.
- Implementering kräver robust hantering av ny indata.
