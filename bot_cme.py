import pandas as pd
import numpy as np
from scipy.signal import argrelextrema
import requests
import websocket
import os
import sys
import json
import time
import random
import string
from datetime import datetime, timezone

# === НАСТРОЙКИ ===
TELEGRAM_TOKEN = os.environ.get('TELEGRAM_TOKEN')
CHAT_ID = os.environ.get('CHAT_ID')

RSI_PERIOD = 14
PEAK_ORDER = 5          # подтверждение пика через 5 свечей = 25 минут
LOOKBACK_BARS = 300     # ~25 часов истории M5
USE_BE = False          # безубыток отключён (по результатам теста 2026 года)
BE_LEVEL = 1.5          # не используется при USE_BE = False
TARGET_R = 4.0          # цель 4R
MIN_BARS_AGO = 5        # только подтверждённые экстремумы
MAX_BARS_AGO = 6        # окно свежести = 30 минут (под скан каждые 15 мин)
MIN_PRICE_MOVE = 0.0    # строго > 0: цена должна сначала пробить уровень входа
MAX_PRICE_MOVE = 0.5    # пропуск, если цена ушла > 0.5R от уровня ретеста
MIN_RISK_PCT = 0.0005   # риск по умолчанию (0.05%)
MAX_HOLD_BARS = 200     # ~17 часов торгового времени
BASIS_LOOKBACK = 120    # ~10 часов M5 для точного совпадения по времени (гасит 10м задержку CME)
BASIS_MEDIAN_BARS = 12  # медиана по последним 12 совпавшим свечам (1 час)
STATE_FILE = 'state_cme.json'
BAR_MS = 5 * 60 * 1000
TV_WS_URL = 'wss://data.tradingview.com/socket.io/websocket'

# Спот/CFD (реалтайм для расчёта сигналов) -> Фьючерс CME (для отображения цен через базис)
CME_TICKERS = {
    'OANDA:NAS100USD': {
        'name': 'Nasdaq 100', 'contract': 'MNQ / NAS100', 'decimals': 2, 'min_risk': 0.0005,
        'fut_symbol': 'CME_MINI:NQ1!', 'fut_name': 'NQ1!/MNQ', 'tick': 0.25,
    },
    'OANDA:SPX500USD': {
        'name': 'S&P 500', 'contract': 'MES / SPX500', 'decimals': 2, 'min_risk': 0.0005,
        'fut_symbol': 'CME_MINI:ES1!', 'fut_name': 'ES1!/MES', 'tick': 0.25,
    },
    'FX:EURUSD': {
        'name': 'EUR/USD', 'contract': '6E / EURUSD', 'decimals': 5, 'min_risk': 0.0003,
        'fut_symbol': 'CME:6E1!', 'fut_name': '6E1!', 'tick': 0.00005,
    },
    'FX:GBPUSD': {
        'name': 'GBP/USD', 'contract': '6B / GBPUSD', 'decimals': 5, 'min_risk': 0.0003,
        'fut_symbol': 'CME:6B1!', 'fut_name': '6B1!', 'tick': 0.0001, 'fut_decimals': 4,
    },
    'OANDA:US2000USD': {
        'name': 'Russell 2000', 'contract': 'M2K / US2000', 'decimals': 2, 'min_risk': 0.0005,
        'fut_symbol': 'CME_MINI:RTY1!', 'fut_name': 'RTY1!/M2K', 'tick': 0.10,
    },
    'OANDA:XAUUSD': {
        'name': 'Gold (XAU)', 'contract': 'MGC / XAUUSD', 'decimals': 2, 'min_risk': 0.0005,
        'fut_symbol': 'COMEX:GC1!', 'fut_name': 'GC1!/MGC', 'tick': 0.10,
    },
    'OANDA:XAGUSD': {
        'name': 'Silver (XAG)', 'contract': 'SIL / XAGUSD', 'decimals': 3, 'min_risk': 0.0005,
        'fut_symbol': 'COMEX:SI1!', 'fut_name': 'SI1!/SIL', 'tick': 0.005,
    },
    'OANDA:WTICOUSD': {
        'name': 'Oil WTI', 'contract': 'MCL / USOIL', 'decimals': 2, 'min_risk': 0.0005,
        'fut_symbol': 'NYMEX:CL1!', 'fut_name': 'CL1!/MCL', 'tick': 0.01,
    },
    'FX:USDCHF': {
        'name': 'USD/CHF', 'contract': '6S / USDCHF', 'decimals': 5, 'min_risk': 0.0003,
        'fut_symbol': 'CME:6S1!', 'fut_name': '6S1! (CHF/USD)', 'tick': 0.00005, 'invert': True,
    },
    'FX:AUDUSD': {
        'name': 'AUD/USD', 'contract': '6A / AUDUSD', 'decimals': 5, 'min_risk': 0.0003,
        'fut_symbol': 'CME:6A1!', 'fut_name': '6A1!', 'tick': 0.00005,
    },
}


def fmt_price(price, symbol, decimals_override=None):
    if decimals_override is not None:
        return f"{price:.{decimals_override}f}"
    dec = CME_TICKERS.get(symbol, {}).get('decimals', 5)
    return f"{price:.{dec}f}"


def fmt_fut_price(price, info):
    dec = info.get('fut_decimals', info.get('decimals', 5))
    return f"{price:.{dec}f}"


def round_tick(price, tick):
    if not tick or tick <= 0:
        return price
    return round(round(price / tick) * tick, 8)


def to_fut_price(spot_price, basis, info):
    """Переводит цену спота в цену фьючерса с округлением до шага тика CME."""
    base = (1.0 / spot_price) if info.get('invert') else spot_price
    return round_tick(base + basis, info.get('tick'))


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


# ---------- TELEGRAM И СТАТИСТИКА ----------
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


def update_ticker_stats(state, name, status, r):
    bt = state.setdefault('by_ticker', {})
    row = bt.setdefault(name, {'n': 0, 'pos': 0, 'win': 0, 'be': 0, 'loss': 0, 'total_r': 0.0})
    row['n'] += 1
    row['total_r'] = round(row['total_r'] + r, 2)
    if r > 0:
        row['pos'] += 1
    elif r == 0:
        row['be'] += 1
    else:
        row['loss'] += 1
    if status == 'WIN':
        row['win'] += 1


def stats_line(state):
    s = state['stats']
    if s['n'] + s.get('miss', 0) == 0:
        return "📊 Статистика: сигналов пока нет"

    bt = state.get('by_ticker', {})
    header = f"{'Актив':<8} {'Сд':>2} {'+':>2} {'BE':>2} {'-':>2} {'WR%':>4} {'Итог':>6}"
    sep = "-" * len(header)
    lines = [header, sep]

    sum_pos = sum_win = 0
    for k in sorted(bt.keys()):
        row = bt[k]
        if row['n'] == 0:
            continue
        label = k[:8]
        wr = round(row['win'] / row['n'] * 100)
        lines.append(
            f"{label:<8} {row['n']:>2} {row['pos']:>2} {row['be']:>2} {row['loss']:>2} {wr:>3}% {row['total_r']:>+5.1f}R"
        )
        sum_pos += row['pos']
        sum_win += row['win']

    lines.append(sep)
    tot_wr = round(s['win'] / s['n'] * 100) if s['n'] > 0 else 0
    tot_pos = sum_pos + max(0, s['win'] - sum_win)
    tot_loss = max(0, s['n'] - tot_pos - s['be'])
    lines.append(
        f"{'ИТОГО':<8} {s['n']:>2} {tot_pos:>2} {s['be']:>2} {tot_loss:>2} {tot_wr:>3}% {s['total_r']:>+5.1f}R"
    )

    ev = s['total_r'] / s['n'] if s['n'] > 0 else 0.0
    table_str = "\n".join(lines)
    return (f"<pre>{table_str}</pre>\n"
            f"💰 Суммарно: {s['total_r']:+.1f}R | EV: {ev:+.2f}R")


# ---------- ИНДИКАТОРЫ ----------
def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


# ---------- ЗАГРУЗКА ДАННЫХ TRADINGVIEW (WEBSOCKET) ----------
def _gen_session(prefix):
    rand = ''.join(random.choices(string.ascii_lowercase + string.digits, k=12))
    return f"{prefix}_{rand}"


def _tv_pack(func, params):
    payload = json.dumps({"m": func, "p": params}, separators=(",", ":"))
    return f"~m~{len(payload)}~m~{payload}"


def _tv_unpack(raw):
    packets = []
    idx = 0
    n = len(raw)
    while idx < n:
        if raw.startswith("~m~", idx):
            idx += 3
            sep = raw.find("~m~", idx)
            if sep == -1:
                break
            length = int(raw[idx:sep])
            idx = sep + 3
            packets.append(raw[idx:idx + length])
            idx += length
        else:
            break
    return packets


def fetch_tv_data(symbol, bars=LOOKBACK_BARS, retries=3):
    """Загружает закрытые M5-свечи с TradingView WebSocket без регистрации."""
    request_bars = bars + 2

    for attempt in range(1, retries + 1):
        ws = None
        try:
            ws = websocket.create_connection(
                TV_WS_URL,
                timeout=10,
                header=[
                    "Origin: https://www.tradingview.com",
                    "User-Agent: Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
                ],
            )

            chart_session = _gen_session("cs")
            sym_spec = json.dumps({"symbol": symbol, "adjustment": "splits"}, separators=(",", ":"))

            ws.send(_tv_pack("set_auth_token", ["unauthorized_user_token"]))
            ws.send(_tv_pack("chart_create_session", [chart_session, ""]))
            ws.send(_tv_pack("resolve_symbol", [chart_session, "sds_sym_1", "=" + sym_spec]))
            ws.send(_tv_pack("create_series", [chart_session, "sds_1", "s1", "sds_sym_1", "5", request_bars]))

            raw_bars = {}
            deadline = time.time() + 15
            completed = False

            while time.time() < deadline:
                msg = ws.recv()
                if not msg:
                    continue

                for pkt in _tv_unpack(msg):
                    if pkt.startswith("~h~"):
                        ws.send(f"~m~{len(pkt)}~m~{pkt}")
                        continue
                    if not pkt.startswith("{"):
                        continue

                    data = json.loads(pkt)
                    method = data.get("m")
                    params = data.get("p", [])

                    if method in ("timescale_update", "du") and len(params) >= 2 and isinstance(params[1], dict):
                        sds = params[1].get("sds_1", {})
                        for item in sds.get("s", []):
                            v = item.get("v", [])
                            if len(v) >= 5:
                                ts_ms = int(float(v[0]) * 1000)
                                raw_bars[ts_ms] = {
                                    "ts": ts_ms,
                                    "O": float(v[1]),
                                    "H": float(v[2]),
                                    "L": float(v[3]),
                                    "C": float(v[4]),
                                    "V": float(v[5]) if len(v) > 5 and v[5] is not None else 0.0,
                                }
                    elif method == "series_completed":
                        completed = True
                        break
                    elif method in ("symbol_error", "critical_error"):
                        raise RuntimeError(f"TradingView error ({method}): {params}")

                if completed:
                    break

            if not raw_bars:
                raise RuntimeError("пустой ответ от TradingView")

            df = pd.DataFrame(sorted(raw_bars.values(), key=lambda x: x["ts"]))

            now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
            current_bar_open_ms = (now_ms // BAR_MS) * BAR_MS
            df = df[df["ts"] < current_bar_open_ms].reset_index(drop=True)

            if len(df) > bars:
                df = df.tail(bars).reset_index(drop=True)

            if df.empty:
                raise RuntimeError("нет закрытых свечей после фильтрации")

            return df

        except Exception as e:
            print(f"   ⚠️ {symbol} попытка {attempt}/{retries}: {e}")
            if attempt < retries:
                time.sleep(2 * attempt)
        finally:
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass

    print(f"   ❌ Не удалось загрузить {symbol}")
    return None


def get_futures_basis(spot_df, info):
    """
    Считает базис (фьючерс − спот) по ОДИНАКОВЫМ временным меткам закрытых M5-свечей.
    Благодаря совпадению ts 10-минутная задержка бесплатного фида CME полностью компенсируется.
    """
    fut_sym = info.get('fut_symbol')
    if not fut_sym:
        return None, 0

    fut_df = fetch_tv_data(fut_sym, bars=BASIS_LOOKBACK, retries=2)
    if fut_df is None or fut_df.empty:
        return None, 0

    merged = spot_df[['ts', 'C']].merge(fut_df[['ts', 'C']], on='ts', suffixes=('_spot', '_fut'))
    if merged.empty:
        print(f"   ⚠️ {fut_sym}: нет общих свечей по ts для расчёта базиса")
        return None, 0

    recent = merged.tail(BASIS_MEDIAN_BARS)
    spot_vals = (1.0 / recent['C_spot']) if info.get('invert') else recent['C_spot']
    basis = float((recent['C_fut'] - spot_vals).median())
    n_used = len(recent)
    print(f"   📐 Базис {fut_sym}: {basis:+.{info.get('fut_decimals', info['decimals'])}f} (по {n_used} совп. свечам)")
    return basis, n_used


# ---------- УЧЁТ СДЕЛОК (СЧИТАЕТСЯ В СПОТ-ШКАЛЕ ДЛЯ СОВМЕСТИМОСТИ) ----------
def update_open_trades(state):
    still_open = []
    bars_cache = {}

    for tr in state['trades']:
        try:
            symbol = tr['symbol']
            if symbol not in bars_cache:
                bars_cache[symbol] = fetch_tv_data(symbol, bars=500)
            df = bars_cache[symbol]

            if df is None:
                still_open.append(tr)
                continue

            if 'last_ts' not in tr:
                tr['last_ts'] = int(df['ts'].iloc[-1])
                tr['bars_held'] = tr.get('bars_held', 0)
                still_open.append(tr)
                continue

            new_bars = df[df['ts'] > tr['last_ts']].reset_index(drop=True)
            tp_price = tr.get('tp', tr.get('tp3'))
            tp_r_val = tr.get('target_r', 3.0)
            use_be = tr.get('use_be', 'be_price' in tr)
            outcome = None

            for _, row in new_bars.iterrows():
                h, l, c = row['H'], row['L'], row['C']
                tr['last_ts'] = int(row['ts'])
                tr['bars_held'] = tr.get('bars_held', 0) + 1

                if not tr.get('active', False):
                    if l <= tr['entry'] <= h:
                        tr['active'] = True
                        if (tr['direction'] == 'ШОРТ' and h >= tr['stop']) or (tr['direction'] == 'ЛОНГ' and l <= tr['stop']):
                            outcome = ('LOSS', -1.0, 'стоп в свече активации')
                            break
                    elif (tr['direction'] == 'ШОРТ' and h >= tr['stop']) or (tr['direction'] == 'ЛОНГ' and l <= tr['stop']):
                        outcome = ('MISS', 0.0, 'цена не дошла до входа (стоп пробит)')
                        break
                else:
                    if tr['direction'] == 'ШОРТ':
                        if not use_be or not tr.get('be', False):
                            if h >= tr['stop']:
                                outcome = ('LOSS', -1.0, 'стоп-лосс')
                                break
                            if use_be and l <= tr['be_price']:
                                tr['be'] = True
                            if l <= tp_price:
                                outcome = ('WIN', tp_r_val, f'цель {tp_r_val:g}R')
                                break
                        else:
                            if h >= tr['entry']:
                                outcome = ('BE', 0.0, 'безубыток')
                                break
                            if l <= tp_price:
                                outcome = ('WIN', tp_r_val, f'цель {tp_r_val:g}R')
                                break
                    else:  # ЛОНГ
                        if not use_be or not tr.get('be', False):
                            if l <= tr['stop']:
                                outcome = ('LOSS', -1.0, 'стоп-лосс')
                                break
                            if use_be and h >= tr['be_price']:
                                tr['be'] = True
                            if h >= tp_price:
                                outcome = ('WIN', tp_r_val, f'цель {tp_r_val:g}R')
                                break
                        else:
                            if l <= tr['entry']:
                                outcome = ('BE', 0.0, 'безубыток')
                                break
                            if h >= tp_price:
                                outcome = ('WIN', tp_r_val, f'цель {tp_r_val:g}R')
                                break

                if outcome is None and tr['bars_held'] >= MAX_HOLD_BARS:
                    if tr.get('active', False):
                        r = (tr['entry'] - c) / tr['risk'] if tr['direction'] == 'ШОРТ' \
                            else (c - tr['entry']) / tr['risk']
                        outcome = ('TIMEOUT', round(r, 2), f'таймаут ({r:+.2f}R)')
                    else:
                        outcome = ('MISS', 0.0, f"таймаут без активации ({tr['bars_held']} свечей)")
                    break

            if outcome is None:
                still_open.append(tr)
                continue

            status, r, reason = outcome
            s = state['stats']
            bars_open = tr.get('bars_held', 0)
            entry_str = fmt_price(tr['entry'], symbol)
            if tr.get('fut_entry') is not None:
                info = CME_TICKERS.get(symbol, {})
                entry_str = f"{fmt_fut_price(tr['fut_entry'], info)} {info.get('fut_name', '')} (спот {entry_str})"

            if status == 'MISS':
                s['miss'] = s.get('miss', 0) + 1
                msg = f"""⏸️ <b>[CME] ПРОМАХ: сделка не активировалась</b>

💰 {tr['name']} | {tr['direction']}
📍 Вход: {entry_str} — цена не дошла
🏁 Причина: {reason}

{stats_line(state)}"""
            else:
                s['n'] += 1
                s['total_r'] += r
                key = 'win' if status == 'WIN' else 'be' if status == 'BE' else 'loss' if status == 'LOSS' else 'timeout'
                s[key] += 1
                update_ticker_stats(state, tr['name'], status, r)
                emoji = {'WIN': '🏆', 'BE': '➖', 'LOSS': '❌', 'TIMEOUT': '⏰'}[status]
                msg = f"""{emoji} <b>[CME] СДЕЛКА ЗАКРЫТА: {status} {r:+.1f}R</b>

💰 {tr['name']} | {tr['direction']}
📍 Вход: {entry_str}
⏱️ В сделке: {bars_open} свечей ({bars_open * 5 / 60:.1f} ч)

{stats_line(state)}"""
            send_telegram(msg)
            print(f"🏁 {tr['name']} {tr['direction']} → {status} {r:+.1f}R")

        except Exception as e:
            print(f"⚠️ Ошибка проверки {tr['name']}: {e}")
            still_open.append(tr)

    state['trades'] = still_open


# ---------- ПОИСК ДИВЕРГЕНЦИЙ (ПРОБОЙ + РЕТЕСТ) ----------
def find_divergences(df, direction='bearish', min_risk_pct=MIN_RISK_PCT):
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
            if df['H'].iloc[curr_idx] <= df['H'].iloc[prev_idx]:
                continue
            curr_rsi = next((df['RSI'].iloc[r] for r in rsi_peaks if abs(r - curr_idx) <= PEAK_ORDER), None)
            prev_rsi = next((df['RSI'].iloc[r] for r in rsi_peaks if abs(r - prev_idx) <= PEAK_ORDER), None)
            if curr_rsi is None or prev_rsi is None or curr_rsi >= prev_rsi:
                continue
            bars_ago = len(df) - 1 - curr_idx
            if MIN_BARS_AGO <= bars_ago <= MAX_BARS_AGO:
                entry, stop = df['L'].iloc[curr_idx], df['H'].iloc[curr_idx]
                risk = stop - entry
                if risk <= 0 or (risk / entry) < min_risk_pct:
                    continue
                pm = (entry - current_price) / risk
                if pm <= MIN_PRICE_MOVE or pm > MAX_PRICE_MOVE:
                    continue
                divergences.append({
                    'type': 'МЕДВЕЖЬЯ 📉', 'direction': 'ШОРТ',
                    'entry': entry, 'stop': stop, 'risk': risk,
                    'rsi_curr': curr_rsi, 'rsi_prev': prev_rsi,
                    'bars_ago': bars_ago, 'current_price': current_price,
                    'pivot_ts': int(df['ts'].iloc[curr_idx]),
                })
    else:
        price_troughs = argrelextrema(df['L'].values, np.less_equal, order=PEAK_ORDER)[0]
        rsi_troughs = argrelextrema(df['RSI'].values, np.less_equal, order=PEAK_ORDER)[0]
        for i in range(1, len(price_troughs)):
            curr_idx, prev_idx = price_troughs[i], price_troughs[i - 1]
            if df['L'].iloc[curr_idx] >= df['L'].iloc[prev_idx]:
                continue
            curr_rsi = next((df['RSI'].iloc[r] for r in rsi_troughs if abs(r - curr_idx) <= PEAK_ORDER), None)
            prev_rsi = next((df['RSI'].iloc[r] for r in rsi_troughs if abs(r - prev_idx) <= PEAK_ORDER), None)
            if curr_rsi is None or prev_rsi is None or curr_rsi <= prev_rsi:
                continue
            bars_ago = len(df) - 1 - curr_idx
            if MIN_BARS_AGO <= bars_ago <= MAX_BARS_AGO:
                entry, stop = df['H'].iloc[curr_idx], df['L'].iloc[curr_idx]
                risk = entry - stop
                if risk <= 0 or (risk / entry) < min_risk_pct:
                    continue
                pm = (current_price - entry) / risk
                if pm <= MIN_PRICE_MOVE or pm > MAX_PRICE_MOVE:
                    continue
                divergences.append({
                    'type': 'БЫЧЬЯ 📈', 'direction': 'ЛОНГ',
                    'entry': entry, 'stop': stop, 'risk': risk,
                    'rsi_curr': curr_rsi, 'rsi_prev': prev_rsi,
                    'bars_ago': bars_ago, 'current_price': current_price,
                    'pivot_ts': int(df['ts'].iloc[curr_idx]),
                })
    return divergences


# ---------- ПРОВЕРКА ЧАСОВ РАБОТЫ CME ----------
def is_cme_open():
    """Будни пн-пт, кроме ежедневного перерыва."""
    now_utc = datetime.now(timezone.utc)
    if now_utc.weekday() >= 5:
        return False
    if now_utc.hour >= 22:
        return False
    return True


# ---------- ГЛАВНЫЙ ЦИКЛ ----------
def scan_market():
    now_utc = datetime.now(timezone.utc)
    print(f"🔍 [CME] Сканирование: {now_utc.isoformat()}")

    if not is_cme_open():
        print("⏸️ Рынок закрыт, пропускаем")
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
    spot_dfs = {}

    for symbol, info in CME_TICKERS.items():
        print(f"\n⏳ {info['name']} ({symbol})...")
        df = fetch_tv_data(symbol, bars=LOOKBACK_BARS)
        if df is None:
            continue

        spot_dfs[symbol] = df
        last_closed_ts = int(df['ts'].iloc[-1])
        min_r = info.get('min_risk', MIN_RISK_PCT)

        for div in find_divergences(df, 'bearish', min_r) + find_divergences(df, 'bullish', min_r):
            key = (symbol, div['direction'], round(div['entry'], 8), round(div['stop'], 8))
            if key in seen:
                continue
            seen.add(key)
            div['symbol'] = symbol
            div['name'] = info['name']
            div['contract'] = info['contract']
            div['last_ts'] = last_closed_ts
            new_signals.append(div)

    basis_cache = {}

    for sig in new_signals:
        if (sig['symbol'], sig['direction']) in open_keys:
            print(f"⏭️ Пропуск: по {sig['name']} уже есть сделка")
            continue

        if sig['direction'] == 'ШОРТ':
            tp = sig['entry'] - TARGET_R * sig['risk']
        else:
            tp = sig['entry'] + TARGET_R * sig['risk']

        s_sym = sig['symbol']
        info = CME_TICKERS[s_sym]

        # Запрашиваем базис фьючерса только при наличии реального сигнала (кэш по тикеру)
        if s_sym not in basis_cache:
            basis_cache[s_sym] = get_futures_basis(spot_dfs[s_sym], info)
        basis, n_bars = basis_cache[s_sym]

        if basis is not None:
            f_entry = to_fut_price(sig['entry'], basis, info)
            f_curr = to_fut_price(sig['current_price'], basis, info)
            f_stop = to_fut_price(sig['stop'], basis, info)
            f_tp = to_fut_price(tp, basis, info)
            fut_lbl = info.get('fut_name', info.get('fut_symbol', ''))
            fut_dir_note = ""
            if info.get('invert'):
                inv_dir = 'ШОРТ' if sig['direction'] == 'ЛОНГ' else 'ЛОНГ'
                fut_dir_note = f"\n⚠️ <b>Внимание: 6S = CHF/USD (инверсия) → на 6S это {inv_dir}!</b>"

            price_block = (
                f"📍 <b>Вход ({fut_lbl}):</b> {fmt_fut_price(f_entry, info)}\n"
                f"💹 <b>Текущая цена:</b> {fmt_fut_price(f_curr, info)}\n"
                f"🛑 <b>Стоп:</b> {fmt_fut_price(f_stop, info)}\n"
                f"🎯 <b>Цель:</b> {fmt_fut_price(f_tp, info)} ({TARGET_R:g}R){fut_dir_note}\n"
                f"📐 Базис: {basis:+.{info.get('fut_decimals', info['decimals'])}f} ({n_bars} св.) | "
                f"Спот вход: {fmt_price(sig['entry'], s_sym)}"
            )
            source_note = f"Сигналы: {s_sym} (реалтайм) → цены пересчитаны в {info['fut_symbol']} (шаг {info['tick']})"
            fut_entry_save = f_entry
        else:
            price_block = (
                f"📍 <b>Вход (ретест лимитником):</b> {fmt_price(sig['entry'], s_sym)}\n"
                f"💹 <b>Текущая цена:</b> {fmt_price(sig['current_price'], s_sym)}\n"
                f"🛑 <b>Стоп:</b> {fmt_price(sig['stop'], s_sym)}\n"
                f"🎯 <b>Цель:</b> {fmt_price(tp, s_sym)} ({TARGET_R:g}R)\n"
                f"⚠️ <i>Базис фьючерса недоступен — показаны цены спота!</i>"
            )
            source_note = f"Данные: TradingView ({s_sym})"
            fut_entry_save = None

        msg = f"""{sig['type']} ДИВЕРГЕНЦИЯ RSI [CME M5]

💰 <b>{sig['name']}</b> ({sig['contract']})
📊 Направление: {sig['direction']}

{price_block}

📉 RSI: {sig['rsi_prev']:.1f} → {sig['rsi_curr']:.1f}
⏱️ Свежесть: {sig['bars_ago']} свечей назад
⏰ {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}

<i>{source_note} | M5 | Пробой + ретест (без БУ). Бот отследит до закрытия.</i>"""
        send_telegram(msg)
        state['trades'].append({
            'symbol': sig['symbol'], 'name': sig['name'], 'contract': sig['contract'],
            'direction': sig['direction'],
            'entry': sig['entry'], 'stop': sig['stop'],
            'tp': tp, 'target_r': TARGET_R, 'use_be': USE_BE,
            'risk': sig['risk'], 'be': False, 'active': False,
            'pivot_ts': sig['pivot_ts'], 'last_ts': sig['last_ts'],
            'bars_held': 0,
            'current_price': sig['current_price'],
            'fut_entry': fut_entry_save,
            'basis': basis,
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
