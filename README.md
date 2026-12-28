# -TRADING-BOT-Crypto-DSS-Decision-Support-System-

Sistema quantitativo modulare sviluppato in Python per l'analisi multi-timeframe, la validazione **walk-forward zero-lookahead** e l'esecuzione autonoma in **paper trading** sui contratti perpetual **Bybit Linear (USDT)**.

L'architettura combina microstruttura dei derivati (Order Book L2, Open Interest, Funding Rate), analisi di regime e cicli DSP, clustering di zone tecniche e un motore di **Expected Value (EV)** calibrato su commissioni reali Bybit VIP 0 e slippage. Include un daemon resiliente con persistenza SQLite e una **web dashboard locale a zero dipendenze esterne**.

---

## Architettura del Sistema

Il motore decisionale elabora ogni asset attraverso una pipeline deterministica a 3 sezioni (`schemas/state.py`):

### Sezione 1 — Contesto, Derivati & Regime (`section_1_context/`)
* **Regime Detection (`regime.py`):** classificazione in `TRENDING_UP`, `TRENDING_DOWN`, `RANGING` e `HIGH_VOL_CHAOS` tramite Efficiency Ratio (1H) e Volatility Ratio (`VR`), con hard-veto in fasi di volatilità compressa (`VR < 0.85`) o caos (`VR > 1.55`) e protezione **BTC Veto** su shock improvvisi a 15m.
* **Derivatives Flow (`derivatives.py`):** Order Book Imbalance (`OBI 1%`) filtrato su più snapshot anti-spoofing, assorbimento CVD 15m, **OI-Price Quadrant** (`NEW_LONGS`, `NEW_SHORTS`, `SHORT_COVERING`, `LONG_LIQUIDATION`, `NEUTRAL`) e Funding Rate Z-Score a 30 giorni.
* **Analisi Ciclica DSP (`cycles_dsp.py`):** estrazione causale del ciclo dominante su 4H e 1H (Roofing Filter + banda stretta in quadratura) con filtro `SNR` contro macro-onde ostili.
* **Mappa Liquidazioni & News (`liquidation_map.py`, `news_feed.py`):** stima dei cluster di liquidazione (ELM) per distinguere livelli difesi da *sweep target* e filtro di rischio notizie live (`News Veto`).

### Sezione 2 — Analisi Tecnica Multi-Timeframe (`section_2_technical/`)
* **Struttura MTF & Macro Filter (`mtf_structure.py`):** allineamento pesato `4H / 1H / 15m` su EMA 50 più filtro **Macro Regime 4H EMA 200** (~33 giorni) calcolato sia sulla coin sia su `BTCUSDT`.
* **VWAP & Volume Profile (`volume_vwap.py`):** VWAP giornaliero con deviazione standard (`Z_VWAP`) e Volume Profile (POC, VAH, VAL).
* **Zone Clustering (`zone_cluster.py`):** aggregazione 1D di swing multi-timeframe, VWAP, VPVR, muri dell'order book (`OB_WALL`) e cluster ELM, classificando ciascuna zona per forza e rischio di caccia agli stop (`is_sweep_target`).

### Sezione 3 — Motore Decisionale v4 & EV Engine (`section_3_decision/`)
* **Strategie Attive (100% simmetriche Long/Short):**
  * `MEAN_REVERSION`: attiva in regime laterale (`ER <= 0.35`), con veto contro macro-trend pieno (Coin + BTC) e soglia dinamica su `|Z_VWAP|`.
  * `TREND_PULLBACK`: richiede macro-trend 4H EMA 200 allineato sulla coin, BTC non contrario, MTF concorde (`>= 0.70`), flusso Open Interest confermativo (`NEW_LONGS`/`NEW_SHORTS` o `NEUTRAL`) e assenza di affollamento sul Funding (`|Z_FR| <= 1.0`).
  * `VOLATILITY_BREAKOUT`: disattivata dopo validazione negativa in backtest (EV negativo per fakeout su 15m).
* **Calcolo EV & Costi Reali (`ev_engine.py`):** Stop-Loss strutturale con floor minimo a `1.6 × ATR_15m`, Take-Profit bloccato davanti a ostacoli difesi, calcolo R:R netto ed Expected Value (`EV %` e `EV in R`) includendo **fee Bybit VIP 0** (`0.02%` Maker, `0.055%` Taker) e **`0.015%` di slippage** su SL e Time-Stop.

---

## Ricerca, Validazione & Risultati Backtest (v4)

Il sistema è stato sviluppato in modo iterativo tramite **walk-forward backtest zero-lookahead** su 8 asset (`BTC`, `ETH`, `SOL`, `XRP`, `OP`, `ARB`, `ADA`, `LINK`) con risoluzione intrabar conservativa (SL prioritario in caso di ambiguità, no TP sulla candela di fill, Order Book storico neutro).

### Stress Test 180 Giorni (2026-06-29 → 2026-12-22, Portfolio Cap Max 2 per direzione)

| Configurazione | Trade | Win Rate | Totale (R) | Media / Trade | Profit Factor | Max DD | R / DD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v3 Base** (Macro 4H EMA200, Cap 2) | 347 | 39.2% | +42.19R | +0.122R | 1.21 | -25.35R | 1.66 |
| **v4 Finale** (+ Gate OI Quadrant & Funding `\|Z\| <= 1.0`, Cap 2) | **236** | **42.8%** | **+43.98R** | **+0.186R** | **1.35** | **-13.60R** | **3.23** |

### Decisioni Guidate dai Dati
* **Ordini Limit ciechi (`pending`) declassati ad alert:** nel test dedicato (`--mode pending`, 60 giorni), gli ordini pendenti a 4 ore hanno chiuso a `-7.84R` (`PF 0.88`) contro `+44.16R` (`PF 1.34`) degli ingressi confermati (`--mode active`) a causa della *selezione avversa* sulle rotture. I livelli pendenti restano attivi solo come monitoraggio/alert.
* **Meta-Labeling LightGBM valutato e disabilitato:** validato in OOS cronologico (`ml/train_meta_model.py`) su 180 giorni, il classificatore ha mostrato overfitting tra cambi di regime (`ROC-AUC 0.470`, Brier peggiore della baseline), riducendo il rendimento OOS da `+63.72R` a `+19.18R`. Il sistema opera pertanto in modalità **100% deterministica v4**.
* **Portfolio Cap di correlazione:** limitare l'esposizione a **max 2 posizioni per direzione** (max 1 per simbolo) riduce drasticamente il rischio beta condiviso su BTC quasi dimezzando il Max Drawdown.

---

## Live Paper Trading Daemon & Web Dashboard

### Conto Demo Autonomo (`paper_trader.py`)
* **Position Sizing a rischio fisso (`1R`):** calcola automaticamente il nozionale in USDT in base alla distanza reale dello Stop-Loss (comprese fee e slippage) con cap sulla leva massima.
* **Monitoraggio 1-minuto:** verifica ogni 60 secondi sulle candele 1m di Bybit i fill degli ordini `LIMIT_POST_ONLY` (TTL 30m), Stop-Loss, Take-Profit e Time-Stop intraday (12h), persistendo tutto su **SQLite** (`data/paper_trades.db`).
* **Resilienza API e OS:** client HTTP thread-safe (`data_engine/bybit_client.py`) con throttling globale e retry esponenziale su rate limit Bybit (`10006` / HTTP `429`), watchdog anti-blocco di rete (`180s`), disattivazione automatica di QuickEdit Mode e prevenzione dello standby su Windows, più log persistente (`data/paper_trader.log`).

### Dashboard Grafica Locale (`dashboard.py`)
Interfaccia web leggera servita localmente tramite `http.server` (**zero dipendenze esterne**), sicura in sola lettura sul database SQLite anche con il bot già attivo da terminale:
* **Controllo processo:** avvio/arresto diretto del daemon oppure aggancio automatico in sola lettura a istanze già avviate da console.
* **KPI live (refresh 5s):** Equity Live, PnL Realizzato/Flottante in USDT e in `R`, Win Rate, Profit Factor, Max Drawdown e slot occupati (`L/2`, `S/2`).
* **Monitoraggio operativo:** barra di contesto mercato dell'ultima scansione 15m, posizioni aperte con barra grafica **SL → Entry → TP**, curva equity cumulativa in **SVG**, storico chiusi e console log live colorata.
* **Accesso LAN opzionale:** avviabile con `--host 0.0.0.0` per consultazione da smartphone sulla stessa rete Wi-Fi.

---

## Struttura del Progetto

```text
crypto_dss/
├── main.py                      # Analisi singola coin (CLI / JSON)
├── scanner.py                   # Scanner multi-coin sulla watchlist Bybit
├── paper_trader.py              # Daemon conto demo live con SQLite e protezioni OS
├── dashboard.py                 # Web dashboard locale (KPI, Equity SVG, controlli bot, log)
├── run_backtest.py              # Runner walk-forward backtest (active / pending)
├── schemas/
│   └── state.py                 # Modelli Pydantic (Sezioni 1, 2, 3 e TradePlan)
├── data_engine/
│   └── bybit_client.py          # Client Bybit v5 pubblico con throttling globale e retry 10006
├── section_1_context/
│   ├── regime.py                # Efficiency Ratio, Volatility Ratio, BTC Veto
│   ├── derivatives.py           # OBI multi-snapshot, CVD absorption, OI Quadrant, Funding Z
│   ├── cycles_dsp.py            # Filtro ciclico DSP causale 4H / 1H
│   ├── liquidation_map.py       # Stima cluster liquidazioni (ELM)
│   └── news_feed.py             # Analisi rischio notizie e News Veto
├── section_2_technical/
│   ├── mtf_structure.py         # Swing points, bias MTF e Macro 4H EMA 200
│   ├── volume_vwap.py           # VWAP giornaliero e Volume Profile (POC/VAH/VAL)
│   └── zone_cluster.py          # Clustering zone S/R e classificazione Sweep Target
├── section_3_decision/
│   ├── ev_engine.py             # Calcolo R:R netto, fee Bybit VIP0, slippage ed EV
│   ├── strategies.py            # Logica deterministica v4 e zone di monitoraggio
│   └── explainer.py             # Rendering report CLI dettagliato
├── backtest/
│   ├── data_downloader.py       # Downloader storico Bybit con cache CSV e retry
│   ├── engine.py                # Motore di simulazione walk-forward zero-lookahead
│   ├── audit_oos.py             # Audit In-Sample vs Out-Of-Sample e cap correlazione
│   ├── diagnose_180d.py         # Diagnostica mensile e breakdown microstruttura
│   └── check_v4_filter.py       # Verifica simmetria Gate v4 (OI + Funding)
└── ml/
    └── train_meta_model.py      # Pipeline sperimentale LightGBM Meta-Labeling (OOS)
```

---

## Requisiti e Installazione

* **Python 3.11+** (testato fino a Python 3.14 su Windows)
* Dipendenze principali:

```bash
pip install httpx numpy pandas pydantic
```

*(Opzionale, solo per esperimenti ML in `ml/train_meta_model.py`: `pip install lightgbm scikit-learn joblib`)*

---

## Utilizzo Rapido

### 1. Analisi singola coin o scansione watchlist
```bash
python main.py SOLUSDT
python scanner.py --detail
```

### 2. Avvio Conto Demo Live (Paper Trader v4)
```bash
# Nuova sessione demo da 10.000 USDT con rischio 1% (1R) e cap max 2 posizioni per direzione
python paper_trader.py --reset --capital 10000 --risk 1.0 --max-per-dir 2

# Consultazione estratto conto da un altro terminale senza fermare il bot
python paper_trader.py --report
```

### 3. Avvio Dashboard Web Locale
```bash
# Locale (si apre automaticamente su [http://127.0.0.1:8501](http://127.0.0.1:8501))
python dashboard.py

# Accessibile anche da smartphone sullo stesso Wi-Fi
python dashboard.py --host 0.0.0.0 --port 8501
```

### 4. Walk-Forward Backtest & Audit
```bash
python run_backtest.py BTCUSDT ETHUSDT SOLUSDT XRPUSDT OPUSDT ARBUSDT ADAUSDT LINKUSDT --days 180 --step 4 --mode active
python backtest/diagnose_180d.py
```

---

## Disclaimer

Questo progetto è realizzato esclusivamente a scopo **educativo, di ricerca quantitativa e di simulazione (paper trading)**. Non costituisce consulenza finanziaria e non esegue ordini con capitale reale. Il trading di derivati crypto comporta un elevato rischio di perdita del capitale.
