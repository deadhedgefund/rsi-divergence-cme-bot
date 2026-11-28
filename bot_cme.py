import yfinance as yf
import pandas as pd
import numpy as np
from scipy.signal import argrelextrema
import requests
import os
import sys
import json
from datetime import datetime, timezone

# === НАСТРОЙКИ ===
TELEGRAM_TOKEN = os.environ.get('TELEGRAM_TOKEN')
CHAT_ID = os.environ.get('CHAT_ID')

RSI_PERIOD = 14
PEAK_ORDER = 5          # подтверждение пика через 5 свечей = 25 минут
LOOKBACK_BARS = 300     # ~25 часов истории M5
BE_LEVEL = 1.5          # БУ при 1.5R
TARGET_R = 3.0          # цель 3R
MIN_BARS_AGO = 5        # только подтверждённые экстремумы
MAX_BARS_AGO = 6        # окно свежести = 30 минут (под скан каждые 15 мин)
MAX_PRICE_MOVE = 0.5    # пропуск, если цена прошла >0.5R
MAX_ADVERSE_MOVE = 0.8  # пропуск, если ушла >0.8R против нас
MIN_RISK_PCT = 0.0005   # риск минимум 0.05% (фьючерсы менее волатильны)
MAX_HOLD_BARS = 200     # ~17 часов
STATE_FILE = 'state_cme.json'
BAR_MS = 5 * 60 * 1000

# Инструменты CME (continuous contracts Yahoo Finance)
CME_TICKERS = {
    'NQ=F':  {'name': 'E-mini Nasdaq 100', 'tick_size': 0.25, 'tick_value': 5.0, 'contract': 'MNQ'},
    'ES=F':  {'name': 'E-mini S&P 500',    'tick_size': 0.25, 'tick_value': 12.5, 'contract': 'MES'},
    '6E=F':  {'name': 'Euro FX',           'tick_size': 0.00005, 'tick_value': 6.25, 'contract': '6E'},
    '6B=F':  {'name': 'British Pound',     'tick_size': 0.0001, 'tick_value': 6.25, 'contract': '6B'},
}

# ---------- СОСТОЯНИЕ ----------
def load_state():
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE) as f:
                return json.load(f)
        except Exception as e:
            print(f"⚠️ {STATE_FILE} повреждён: {e}")
    return {'trades': [], 'stats': {'n': 0, 'win': 0, 'be': 0, 'loss': 0, 'timeout': 0, 'miss': 0, 'total_r': 0.0}}

def save_state(state):
    with open(STATE_FILE, 'w') as f:
        json.dump(state, f, ensure_ascii=False, indent=1)

# ---------- TELEGRAM ----------
def send_telegram(message):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {'chat_id': CHAT_ID, 'text': message, 'parse_mode': 'HTML'}
    try:
        r = requests.post(url, json=payload, timeout=10)
        if r.status_code == 200:
            print("✅ Отправлено")
        else:
            print(f"❌ Telegram вернул {r.status_code}: {r.text}")
    except Exception as e:
        print(f"❌ Ошибка Telegram: {e}")

def stats_line(state):
    s = state['stats']
    total_signals = s['n'] + s.get('miss', 0)
    if total_signals == 0:
        return "📊 Статистика: сигналов пока нет"
    ev = s['total_r'] / s['n'] if s['n'] > 0 else 0.0
    return (f"📊 Сигналов: {total_signals} (сделок: {s['n']}, промахов: {s.get('miss', 0)})\n"
            f"   ✅ {s['win']} | ➖ {s['be']} | ❌ {s['loss']} | ⏰ {s['timeout']}\n"
            f"💰 Суммарно: {s['total_r']:+.1f}R | EV: {ev:+.2f}R")

# ---------- ИНДИКАТОРЫ ----------
def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

# ---------- ЗАГРУЗКА ДАННЫХ YAHOO ----------
def fetch_yahoo_data(symbol, bars=LOOKBACK_BARS):
    """Загружает M5 данные с Yahoo Finance. Возвращает DataFrame или None."""
    try:
        # Yahoo отдаёт M5 только за 60 дней — нам достаточно последних ~25 часов
        df = yf.download(symbol, period='5d', interval='5m', progress=False)
        if df.empty:
            print(f"   ⚠️ нет данных для {symbol}")
            return None
        # yfinance возвращает MultiIndex колонки
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename(columns={'Open': 'O', 'High': 'H', 'Low': 'L', 'Close': 'C', 'Volume': 'V'})
        df = df[['O', 'H', 'L', 'C', 'V']].dropna().reset_index(drop=True)
        # Ограничиваем до LOOKBACK_BARS последних свечей
        if len(df) > bars:
            df = df.tail(bars).reset_index(drop=True)
        return df
    except Exception as e:
        print(f"   ❌ Ошибка загрузки {symbol}: {e}")
        return None

# ---------- УЧЁТ СДЕЛОК ----------
def update_open_trades(state):
    still_open = []
    for tr in state['trades']:
        try:
            df = fetch_yahoo_data(tr['symbol'], bars=500)
            if df is None:
                still_open.append(tr)
                continue

            # Фильтруем свечи после открытия сделки
            # last_ts хранит timestamp последней обработанной свечи
            df = df[df.index > tr['last_idx']].reset_index(drop=True)

            outcome = None
            for idx, row in df.iterrows():
                h, l = row['H'], row['L']

                if not tr.get('active', False):
                    # Сделка PENDING: ждём касания entry
                    if tr['direction'] == 'ШОРТ':
                        if l <= tr['entry']:
                            tr['active'] = True
                            if h >= tr['stop']:
                                outcome = ('LOSS', -1.0, 'стоп в свече активации')
                                break
                        elif h >= tr['stop']:
                            outcome = ('MISS', 0.0, 'цена не дошла до входа (стоп пробит)')
                            break
                    else:  # ЛОНГ
                        if h >= tr['entry']:
                            tr['active'] = True
                            if l <= tr['stop']:
                                outcome = ('LOSS', -1.0, 'стоп в свече активации')
                                break
                        elif l <= tr['stop']:
                            outcome = ('MISS', 0.0, 'цена не дошла до входа (стоп пробит)')
                            break
                else:
                    # Сделка ACTIVE: БУ / стоп / цель
                    if tr['direction'] == 'ШОРТ':
                        if not tr['be']:
                            if l <= tr['be_price']: tr['be'] = True
                            if h >= tr['stop']:
                                outcome = ('LOSS', -1.0, 'стоп-лосс')
                                break
                        else:
                            if h >= tr['entry']:
                                outcome = ('BE', 0.0, 'безубыток')
                                break
                            if l <= tr['tp3']:
                                outcome = ('WIN', 3.0, 'цель 3R')
                                break
                    else:  # ЛОНГ
                        if not tr['be']:
                            if h >= tr['be_price']: tr['be'] = True
                            if l <= tr['stop']:
                                outcome = ('LOSS', -1.0, 'стоп-лосс')
                                break
                        else:
                            if l <= tr['entry']:
                                outcome = ('BE', 0.0, 'безубыток')
                                break
                            if h >= tr['tp3']:
                                outcome = ('WIN', 3.0, 'цель 3R')
                                break

            tr['last_idx'] = len(df) - 1 if len(df) > 0 else tr['last_idx']

            bars_open = (tr['last_idx'] - tr['open_idx']) if tr['last_idx'] >= tr['open_idx'] else 0
            if outcome is None and bars_open >= MAX_HOLD_BARS:
                if tr.get('active', False):
                    last_close = df['C'].iloc[-1] if len(df) > 0 else tr['current_price']
                    r = (tr['entry'] - last_close) / tr['risk'] if tr['direction'] == 'ШОРТ' \
                        else (last_close - tr['entry']) / tr['risk']
                    outcome = ('TIMEOUT', round(r, 2), f'таймаут ({r:+.2f}R)')
                else:
                    outcome = ('MISS', 0.0, f'таймаут без активации ({bars_open} свечей)')

            if outcome is None:
                still_open.append(tr)
                continue

            status, r, reason = outcome
            s = state['stats']

            if status == 'MISS':
                s['miss'] = s.get('miss', 0) + 1
                msg = f"""
⏸️ <b>[CME] ПРОМАХ: сделка не активировалась</b>

💰 {tr['name']} | {tr['direction']}
📍 Вход: {tr['entry']:.5f} — цена не дошла
🏁 Причина: {reason}
💵 Убытка нет

{stats_line(state)}
"""
            else:
                s['n'] += 1
                s['total_r'] += r
                key = 'win' if status == 'WIN' else 'be' if status == 'BE' else 'loss' if status == 'LOSS' else 'timeout'
                s[key] += 1
                emoji = {'WIN': '🏆', 'BE': '➖', 'LOSS': '❌', 'TIMEOUT': '⏰'}[status]
                msg = f"""
{emoji} <b>[CME] СДЕЛКА ЗАКРЫТА: {status} {r:+.1f}R</b>

💰 {tr['name']} | {tr['direction']}
📍 Вход: {tr['entry']:.5f}
🏁 Причина: {reason}
🔄 БУ срабатывал: {'да' if tr['be'] else 'нет'}
⏱️ В сделке: {bars_open} свечей ({bars_open * 5 / 60:.1f} ч)

{stats_line(state)}
"""
            send_telegram(msg)
            print(f"🏁 {tr['name']} {tr['direction']} → {status} {r:+.1f}R")

        except Exception as e:
            print(f"⚠️ Ошибка проверки {tr['name']}: {e}")
            still_open.append(tr)

    state['trades'] = still_open

# ---------- ПОИСК ДИВЕРГЕНЦИЙ ----------
def find_divergences(df, direction='bearish'):
    df = df.copy()
    df['RSI'] = calculate_rsi(df['C'], RSI_PERIOD)
    df = df.dropna().reset_index(drop=True)
    if len(df) < 50:
        return []

    divergences = []
    current_price = df['C'].iloc[-1]

    if direction == 'bearish':
        price_peaks = argrelextrema(df['H'].values, np.greater_equal, order=PEAK_ORDER)[0]
        rsi_peaks = argrelextrema(df['RSI'].values, np.greater_equal, order=PEAK_ORDER)[0]
        for i in range(1, len(price_peaks)):
            curr_idx, prev_idx = price_peaks[i], price_peaks[i - 1]
            if df['H'].iloc[curr_idx] <= df['H'].iloc[prev_idx]: continue
            curr_rsi = next((df['RSI'].iloc[r] for r in rsi_peaks if abs(r - curr_idx) <= PEAK_ORDER), None)
            prev_rsi = next((df['RSI'].iloc[r] for r in rsi_peaks if abs(r - prev_idx) <= PEAK_ORDER), None)
            if curr_rsi is None or prev_rsi is None or curr_rsi >= prev_rsi: continue
            bars_ago = len(df) - 1 - curr_idx
            if MIN_BARS_AGO <= bars_ago <= MAX_BARS_AGO:
                entry, stop = df['L'].iloc[curr_idx], df['H'].iloc[curr_idx]
                risk = stop - entry
                if risk <= 0 or (risk / entry) < MIN_RISK_PCT: continue
                pm = (entry - current_price) / risk
                if pm > MAX_PRICE_MOVE or pm < -MAX_ADVERSE_MOVE: continue
                divergences.append({
                    'type': 'МЕДВЕЖЬЯ 📉', 'direction': 'ШОРТ',
                    'entry': entry, 'stop': stop, 'risk': risk,
                    'rsi_curr': curr_rsi, 'rsi_prev': prev_rsi,
                    'bars_ago': bars_ago, 'current_price': current_price,
                    'idx': curr_idx
                })
    else:
        price_troughs = argrelextrema(df['L'].values, np.less_equal, order=PEAK_ORDER)[0]
        rsi_troughs = argrelextrema(df['RSI'].values, np.less_equal, order=PEAK_ORDER)[0]
        for i in range(1, len(price_troughs)):
            curr_idx, prev_idx = price_troughs[i], price_troughs[i - 1]
            if df['L'].iloc[curr_idx] >= df['L'].iloc[prev_idx]: continue
            curr_rsi = next((df['RSI'].iloc[r] for r in rsi_troughs if abs(r - curr_idx) <= PEAK_ORDER), None)
            prev_rsi = next((df['RSI'].iloc[r] for r in rsi_troughs if abs(r - prev_idx) <= PEAK_ORDER), None)
            if curr_rsi is None or prev_rsi is None or curr_rsi <= prev_rsi: continue
            bars_ago = len(df) - 1 - curr_idx
            if MIN_BARS_AGO <= bars_ago <= MAX_BARS_AGO:
                entry, stop = df['H'].iloc[curr_idx], df['L'].iloc[curr_idx]
                risk = entry - stop
                if risk <= 0 or (risk / entry) < MIN_RISK_PCT: continue
                pm = (current_price - entry) / risk
                if pm > MAX_PRICE_MOVE or pm < -MAX_ADVERSE_MOVE: continue
                divergences.append({
                    'type': 'БЫЧЬЯ 📈', 'direction': 'ЛОНГ',
                    'entry': entry, 'stop': stop, 'risk': risk,
                    'rsi_curr': curr_rsi, 'rsi_prev': prev_rsi,
                    'bars_ago': bars_ago, 'current_price': current_price,
                    'idx': curr_idx
                })
    return divergences

# ---------- ПРОВЕРКА ЧАСОВ РАБОТЫ CME ----------
def is_cme_open():
    """CME работает: вс 14:00 — пт 22:00 UTC, с перерывом 22:00-23:00 UTC ежедневно."""
    now_utc = datetime.now(timezone.utc)
    weekday = now_utc.weekday()  # 0=пн, 6=вс
    hour = now_utc.hour

    # Воскресенье: только с 14:00 UTC
    if weekday == 6 and hour < 14:
        return False
    # Пятница: только до 22:00 UTC
    if weekday == 4 and hour >= 22:
        return False
    # Суббота: закрыто (weekday=5)
    if weekday == 5:
        return False
    # Ежедневный перерыв 22:00-23:00 UTC
    if hour >= 22:
        return False
    return True

# ---------- ГЛАВНЫЙ ЦИКЛ ----------
def scan_market():
    print(f"🔍 [CME] Сканирование: {datetime.utcnow().isoformat()}")

    if not is_cme_open():
        print("⏸️ CME закрыто, пропускаем")
        return

    state = load_state()

    # 1) Проверяем открытые сделки
    if state['trades']:
        print(f"📂 Открытых сделок: {len(state['trades'])}")
        update_open_trades(state)

    # 2) Ищем новые сигналы
    print(f"📊 Инструменты: {list(CME_TICKERS.keys())}")
    open_keys = {(t['symbol'], t['direction']) for t in state['trades']}
    new_signals = []
    seen = set()

    for symbol, info in CME_TICKERS.items():
        print(f"\n⏳ {info['name']} ({symbol})...")
        df = fetch_yahoo_data(symbol, bars=LOOKBACK_BARS)
        if df is None:
            continue

        for div in find_divergences(df, 'bearish') + find_divergences(df, 'bullish'):
            key = (symbol, div['direction'], round(div['entry'], 8), round(div['stop'], 8))
            if key in seen: continue
            seen.add(key)
            div['symbol'] = symbol
            div['name'] = info['name']
            div['contract'] = info['contract']
            div['last_idx'] = len(df) - 1
            new_signals.append(div)

    for sig in new_signals:
        if (sig['symbol'], sig['direction']) in open_keys:
            print(f"⏭️ Пропуск: по {sig['name']} уже есть сделка")
            continue

        if sig['direction'] == 'ШОРТ':
            bu = sig['entry'] - BE_LEVEL * sig['risk']
            tp = sig['entry'] - TARGET_R * sig['risk']
        else:
            bu = sig['entry'] + BE_LEVEL * sig['risk']
            tp = sig['entry'] + TARGET_R * sig['risk']

        msg = f"""
{sig['type']} ДИВЕРГЕНЦИЯ RSI [CME M5]

💰 <b>{sig['name']}</b> ({sig['contract']})
📊 Направление: {sig['direction']}

📍 <b>Вход (лимитник):</b> {sig['entry']:.5f}
💹 <b>Текущая цена:</b> {sig['current_price']:.5f}
🛑 <b>Стоп:</b> {sig['stop']:.5f}
🔄 <b>БУ при:</b> {bu:.5f} (1.5R)
🎯 <b>Цель:</b> {tp:.5f} (3R)

📉 RSI: {sig['rsi_prev']:.1f} → {sig['rsi_curr']:.1f}
⏱️ Свежесть: {sig['bars_ago']} свечей назад
⏰ {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}

<i>Данные: Yahoo Finance | M5 | Сделка активируется при достижении входа. Бот отследит до закрытия.</i>
"""
        send_telegram(msg)
        state['trades'].append({
            'symbol': sig['symbol'], 'name': sig['name'], 'contract': sig['contract'],
            'direction': sig['direction'],
            'entry': sig['entry'], 'stop': sig['stop'],
            'be_price': bu, 'tp3': tp,
            'risk': sig['risk'], 'be': False, 'active': False,
            'open_idx': sig['idx'], 'last_idx': sig['last_idx'],
            'current_price': sig['current_price']
        })
        open_keys.add((sig['symbol'], sig['direction']))

    if not new_signals:
        print("📭 Новых сигналов не найдено")

    save_state(state)
    print(f"💾 {STATE_FILE}: открытых {len(state['trades'])}, закрыто сделок {state['stats']['n']}, промахов {state['stats'].get('miss', 0)}")

if __name__ == '__main__':
    if not TELEGRAM_TOKEN or not CHAT_ID:
        print("❌ TELEGRAM_TOKEN или CHAT_ID не заданы в Secrets!")
        sys.exit(1)
    scan_market()
