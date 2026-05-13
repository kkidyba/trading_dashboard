import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import warnings

# Ignorowanie ostrzeżeń z matplotlib dla czystości konsoli
warnings.filterwarnings("ignore")


class MarketAnalyzer:
    """Klasa odpowiedzialna wyłącznie za logikę biznesową: pobieranie i analizę danych."""

    @staticmethod
    def fetch_data(ticker, period="1y", interval="1d"):
        """Pobiera dane z API Yahoo Finance i zwraca pandas DataFrame."""
        try:
            data = yf.download(ticker, period=period, interval=interval, progress=False)
            if data.empty:
                return None
            return data
        except Exception as e:
            print(f"Błąd podczas pobierania danych: {e}")
            return None

    @staticmethod
    def calculate_sma(df, window):
        """Oblicza prostą średnią kroczącą z wykorzystaniem pandas."""
        return df['Close'].rolling(window=window).mean()

    @staticmethod
    def calculate_rsi(df, periods=14):
        """
        Oblicza wskaźnik RSI z wykorzystaniem numpy dla lepszej wydajności.
        """
        # Używamy spłaszczonych tablic numpy do obliczeń wektorowych
        close_delta = df['Close'].diff()

        # Tworzymy dwie serie: wzrosty i spadki
        up = close_delta.clip(lower=0)
        down = -1 * close_delta.clip(upper=0)

        # Wykładnicza średnia krocząca (EWMA)
        ma_up = up.ewm(com=periods - 1, adjust=True, min_periods=periods).mean()
        ma_down = down.ewm(com=periods - 1, adjust=True, min_periods=periods).mean()

        rsi = ma_up / ma_down
        rsi = 100 - (100 / (1 + rsi))
        return rsi

class TradingDashboardApp:
    """Główna klasa aplikacji zarządzająca interfejsem GUI w tkinter."""

    def __init__(self, root):
        self.root = root
        self.root.title("Trading Dashboard: Analiza Algorytmiczna")
        self.root.geometry("1200x800")
        self.root.configure(bg="#f0f0f0")

        # Inicjalizacja głównych zmiennych przechowujących dane
        self.current_df = None
        self.current_interval = None  # <--- DODAJ TĘ LINIJKĘ
        self.analyzer = MarketAnalyzer()

        self._build_gui()

    def _build_gui(self):
        """Buduje główny układ okna (Panel sterowania + Panel wykresów)."""
        # --- PANEL STEROWANIA (Lewa strona) ---
        self.control_frame = tk.Frame(self.root, width=300, bg="white", relief=tk.RIDGE, bd=2)
        self.control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)
        self.control_frame.pack_propagate(False)

        tk.Label(self.control_frame, text="Parametry Analizy", font=("Arial", 14, "bold"), bg="white").pack(pady=15)

        # 1. Pole wyboru instrumentu
        tk.Label(self.control_frame, text="Ticker (np. AAPL, BTC-USD):", bg="white").pack(anchor=tk.W, padx=10)
        self.ticker_entry = tk.Entry(self.control_frame, font=("Arial", 12))
        self.ticker_entry.insert(0, "BTC-USD")
        self.ticker_entry.pack(fill=tk.X, padx=10, pady=(0, 15))

        # 2. Wybór zakresu czasowego
        tk.Label(self.control_frame, text="Zakres czasowy (Period):", bg="white").pack(anchor=tk.W, padx=10)
        # DODANO "max" do dostępnych opcji
        self.period_combo = ttk.Combobox(self.control_frame,
                                         values=["1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "max"],
                                         state="readonly")
        self.period_combo.current(5)  # Domyślnie 1y (indeks 5)
        self.period_combo.pack(fill=tk.X, padx=10, pady=(0, 15))

        # 3. Wybór interwału świecy
        tk.Label(self.control_frame, text="Interwał świecy (Interval):", bg="white").pack(anchor=tk.W, padx=10)
        self.interval_combo = ttk.Combobox(self.control_frame, values=["1m", "1h", "4h", "1d", "1wk", "1mo"],
                                           state="readonly")
        self.interval_combo.current(3)
        self.interval_combo.pack(fill=tk.X, padx=10, pady=(0, 15))

        # 4. Opcje analityczne
        tk.Label(self.control_frame, text="Wskaźniki Techniczne:", bg="white").pack(anchor=tk.W, padx=10, pady=(10, 0))

        # --- DODANE: Konfiguracja SMA 1 (Szybka) ---
        sma1_frame = tk.Frame(self.control_frame, bg="white")
        sma1_frame.pack(fill=tk.X, padx=10, pady=2)
        self.var_sma1 = tk.BooleanVar(value=True)
        tk.Checkbutton(sma1_frame, text="SMA 1", variable=self.var_sma1, bg="white", width=8, anchor="w").pack(
            side=tk.LEFT)
        tk.Label(sma1_frame, text="Okres:", bg="white").pack(side=tk.LEFT, padx=(5, 2))
        self.sma1_length_spin = tk.Spinbox(sma1_frame, from_=2, to_=500, width=5)
        self.sma1_length_spin.delete(0, "end")
        self.sma1_length_spin.insert(0, "50")
        self.sma1_length_spin.pack(side=tk.LEFT)

        # --- DODANE: Konfiguracja SMA 2 (Wolna) ---
        sma2_frame = tk.Frame(self.control_frame, bg="white")
        sma2_frame.pack(fill=tk.X, padx=10, pady=2)
        self.var_sma2 = tk.BooleanVar(value=True)
        tk.Checkbutton(sma2_frame, text="SMA 2", variable=self.var_sma2, bg="white", width=8, anchor="w").pack(
            side=tk.LEFT)
        tk.Label(sma2_frame, text="Okres:", bg="white").pack(side=tk.LEFT, padx=(5, 2))
        self.sma2_length_spin = tk.Spinbox(sma2_frame, from_=2, to_=500, width=5)
        self.sma2_length_spin.delete(0, "end")
        self.sma2_length_spin.insert(0, "200")
        self.sma2_length_spin.pack(side=tk.LEFT)

        # --- Konfiguracja RSI ---
        rsi_frame = tk.Frame(self.control_frame, bg="white")
        rsi_frame.pack(fill=tk.X, padx=10, pady=2)
        self.var_rsi = tk.BooleanVar(value=True)
        tk.Checkbutton(rsi_frame, text="RSI", variable=self.var_rsi, bg="white", width=8, anchor="w").pack(side=tk.LEFT)
        tk.Label(rsi_frame, text="Okres:", bg="white").pack(side=tk.LEFT, padx=(5, 2))
        self.rsi_length_spin = tk.Spinbox(rsi_frame, from_=2, to_=100, width=5)
        self.rsi_length_spin.delete(0, "end")
        self.rsi_length_spin.insert(0, "14")
        self.rsi_length_spin.pack(side=tk.LEFT)

        # --- Konfiguracja Sygnałów z opcją Cooldownu ---
        signals_frame = tk.Frame(self.control_frame, bg="white")
        signals_frame.pack(fill=tk.X, padx=10, pady=(10, 5))
        self.var_signals = tk.BooleanVar(value=False)
        tk.Checkbutton(signals_frame, text="Sygnały (RSI)", variable=self.var_signals, bg="white",
                       font=("Arial", 10, "bold")).pack(side=tk.LEFT)
        tk.Label(signals_frame, text="Odstęp:", bg="white").pack(side=tk.LEFT, padx=(5, 2))
        self.cooldown_spin = tk.Spinbox(signals_frame, from_=1, to_=50, width=3)
        self.cooldown_spin.delete(0, "end")
        self.cooldown_spin.insert(0, "3")
        self.cooldown_spin.pack(side=tk.LEFT)

        # 5. Przycisk Uruchomienia
        self.run_btn = tk.Button(self.control_frame, text="Pobierz Dane i Analizuj", bg="#0052cc", fg="white",
                                 font=("Arial", 12, "bold"), command=self.run_analysis)
        self.run_btn.pack(fill=tk.X, padx=10, pady=30)

        # --- PANEL WYKRESÓW (Prawa strona) ---
        self.plot_frame = tk.Frame(self.root, bg="#f0f0f0")
        self.plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, gridspec_kw={'height_ratios': [3, 1]}, figsize=(9, 7))
        self.fig.tight_layout(pad=3.0)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def run_analysis(self):
        """Główna funkcja wywoływana po kliknięciu przycisku. Wykonuje ETL i aktualizuje GUI."""
        ticker = self.ticker_entry.get().strip().upper()
        period = self.period_combo.get()
        interval = self.interval_combo.get()

        if not ticker:
            messagebox.showwarning("Błąd wejścia", "Proszę podać symbol tickera.")
            return

        # --- POBRANIE I WALIDACJA PARAMETRÓW WSKAŹNIKÓW ---
        try:
            self.current_sma1_length = int(self.sma1_length_spin.get())
            self.current_sma2_length = int(self.sma2_length_spin.get())
            self.current_rsi_length = int(self.rsi_length_spin.get())

            if self.current_sma1_length <= 0 or self.current_sma2_length <= 0 or self.current_rsi_length <= 0:
                raise ValueError("Wartości muszą być dodatnie.")
        except ValueError:
            messagebox.showerror("Błąd parametrów",
                                 "Okresy wskaźników (SMA, RSI) muszą być dodatnimi liczbami całkowitymi!")
            return

        # --- BLOK WALIDACJI ZAKRESU CZASOWEGO ---
        duration_map = {
            "1m": 1, "1h": 60, "4h": 240, "1d": 1440, "5d": 5 * 1440,
            "1wk": 7 * 1440, "1mo": 30 * 1440, "3mo": 90 * 1440,
            "6mo": 180 * 1440, "1y": 365 * 1440, "2y": 730 * 1440, "5y": 1825 * 1440,
            "max": float('inf')  # DODANE: 'max' traktowane jako nieskończoność dla celów walidacji logicznej
        }

        # Walidacja logiczna (np. 1d zakres czasowy nie może mieć interwału 1wk)
        if duration_map.get(period, 0) <= duration_map.get(interval, 0):
            messagebox.showwarning("Nielogiczne parametry",
                                   "Błąd logiki: Wybrany zakres czasowy jest mniejszy lub równy niż interwał pojedynczej świecy.")
            return

        # Walidacja ograniczeń sprzętowych i API
        if interval == "1m" and period not in ["1d", "5d"]:
            messagebox.showwarning("Ograniczenie API",
                                   "Dla interwału 1-minutowego maksymalny zakres czasowy to 5 dni (5d).")
            return

        if interval in ["1h", "4h"] and period in ["5y", "max"]:
            messagebox.showwarning("Ograniczenie API",
                                   "Dla interwałów godzinowych (1h, 4h) maksymalny zakres czasowy wynosi 2 lata.")
            return

        # --- KONIEC WALIDACJI ---

        # 1. Pobranie danych (EXTRACT)
        df = self.analyzer.fetch_data(ticker, period=period, interval=interval)

        if df is None or df.empty:
            messagebox.showerror("Błąd danych",
                                 f"Nie udało się pobrać danych dla {ticker} przy parametrach {period} / {interval}.")
            return

        if isinstance(df.columns, pd.MultiIndex):
            df = df.xs(ticker, axis=1, level=1, drop_level=True)

        # 2. Przetwarzanie i obliczenia (TRANSFORM)
        if self.var_sma1.get():
            df['SMA_1'] = self.analyzer.calculate_sma(df, self.current_sma1_length)

        if self.var_sma2.get():
            df['SMA_2'] = self.analyzer.calculate_sma(df, self.current_sma2_length)

        if self.var_rsi.get():
            df['RSI'] = self.analyzer.calculate_rsi(df, self.current_rsi_length)

        self.current_df = df
        self.current_interval = interval

        # 3. Wizualizacja (LOAD)
        self.update_plots(ticker)

    def update_plots(self, ticker):
        """Czyści i na nowo rysuje wykresy na podstawie current_df (Wykres Świecowy + Sygnały)."""
        self.ax1.clear()
        self.ax2.clear()

        df = self.current_df

        # --- WYKRES GÓRNY: Świece japońskie ---
        up = df[df['Close'] >= df['Open']]
        down = df[df['Close'] < df['Open']]

        if self.current_interval == "1mo":
            width = 15.0
        elif self.current_interval == "1wk":
            width = 3.5
        elif self.current_interval == "1d":
            width = 0.6
        elif self.current_interval == "4h":
            width = 0.12
        elif self.current_interval == "1h":
            width = 0.03
        elif self.current_interval == "1m":
            width = 0.0005
        else:
            width = 0.6

        self.ax1.vlines(up.index, up['Low'], up['High'], color='green', linewidth=1.2)
        self.ax1.vlines(down.index, down['Low'], down['High'], color='red', linewidth=1.2)
        self.ax1.bar(up.index, up['Close'] - up['Open'], width, bottom=up['Open'], color='green', edgecolor='green')
        self.ax1.bar(down.index, down['Open'] - down['Close'], width, bottom=down['Close'], color='red',
                     edgecolor='red')

        # --- DODANE: Rysowanie SMA 1 ---
        if self.var_sma1.get() and 'SMA_1' in df.columns:
            sma1_label = f'SMA {self.current_sma1_length}'
            self.ax1.plot(df.index, df['SMA_1'], label=sma1_label, color='blue', linewidth=1.5, alpha=0.8)

        # --- DODANE: Rysowanie SMA 2 ---
        if self.var_sma2.get() and 'SMA_2' in df.columns:
            sma2_label = f'SMA {self.current_sma2_length}'
            self.ax1.plot(df.index, df['SMA_2'], label=sma2_label, color='darkorange', linewidth=1.5, alpha=0.8)

        # --- Detektor Sygnałów Algorytmicznych (RSI) ---
        if hasattr(self, 'var_signals') and self.var_signals.get() and 'RSI' in df.columns:
            try:
                min_distance = int(self.cooldown_spin.get())
            except ValueError:
                min_distance = 3

            raw_buy = (df['RSI'] < 30) & (df['RSI'].shift(1) >= 30)
            raw_sell = (df['RSI'] > 70) & (df['RSI'].shift(1) <= 70)

            valid_buys = []
            valid_sells = []
            last_signal_idx = -min_distance - 1

            for i in range(len(df)):
                is_buy = raw_buy.iloc[i]
                is_sell = raw_sell.iloc[i]

                if is_buy or is_sell:
                    if i - last_signal_idx >= min_distance:
                        if is_buy:
                            valid_buys.append(df.index[i])
                        else:
                            valid_sells.append(df.index[i])
                        last_signal_idx = i

            buy_points = df.loc[valid_buys]
            sell_points = df.loc[valid_sells]
            offset = df['Close'].mean() * 0.01

            if not buy_points.empty:
                self.ax1.scatter(buy_points.index, buy_points['Low'] - offset, marker='^', color='lime', s=120,
                                 label='KUP', zorder=5, edgecolors='black')

            if not sell_points.empty:
                self.ax1.scatter(sell_points.index, sell_points['High'] + offset, marker='v', color='red', s=120,
                                 label='SPRZEDAJ', zorder=5, edgecolors='black')

        self.ax1.set_title(f"Analiza Rynku (Świece Japońskie): {ticker}", fontsize=14, fontweight='bold')
        self.ax1.set_ylabel("Cena", fontsize=11)
        self.ax1.legend(loc="upper left")
        self.ax1.grid(True, alpha=0.3, linestyle='--')

        # --- WYKRES DOLNY: RSI ---
        if self.var_rsi.get() and 'RSI' in df.columns:
            rsi_label = f'RSI {self.current_rsi_length}'
            self.ax2.plot(df.index, df['RSI'], color='purple', label=rsi_label, linewidth=1.5)
            self.ax2.axhline(70, color='red', linestyle='--', alpha=0.5)
            self.ax2.axhline(30, color='green', linestyle='--', alpha=0.5)

            self.ax2.fill_between(df.index, df['RSI'], 70, where=(df['RSI'] >= 70), color='red', alpha=0.1)
            self.ax2.fill_between(df.index, df['RSI'], 30, where=(df['RSI'] <= 30), color='green', alpha=0.1)

            self.ax2.set_ylabel("RSI", fontsize=11)
            self.ax2.set_ylim(0, 100)
            self.ax2.legend(loc="upper left")
        else:
            self.ax2.text(0.5, 0.5, "RSI Wyłączone", horizontalalignment='center', verticalalignment='center',
                          transform=self.ax2.transAxes, color="gray", fontsize=12)

        self.ax2.grid(True, alpha=0.3, linestyle='--')

        self.fig.autofmt_xdate()
        self.canvas.draw()


if __name__ == "__main__":
    root = tk.Tk()
    app = TradingDashboardApp(root)
    root.mainloop()