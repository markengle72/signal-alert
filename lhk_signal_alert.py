#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
量化咖(lhk.ai) 自编策略「信号移动平均线」多空翻转 → 飞书群机器人推送

用途
----
量化咖平台内的「警报」是 VIP 付费功能，自编脚本里也没有任何通知类 API。
本脚本在平台之外独立复刻页面上那套策略的计算逻辑，出现多/空翻转时，
通过飞书群机器人（可再加 Server酱/企业微信/Telegram 等）主动推送到手机。

用法
----
1) 装依赖：  pip install -r requirements.txt    （即 pandas numpy requests）
2) 配飞书（二选一，只用飞书就只填这一个）：
     FEISHU_WEBHOOK   飞书群「自定义机器人」的 Webhook 完整地址
     FEISHU_SECRET    可选。若机器人开启了「签名校验」必须填
3) 先自检能不能收到：
     python lhk_signal_alert.py --test
4) 正式跑一次：
     python lhk_signal_alert.py
5) 常驻：crontab 或 GitHub Actions（见 README.md）

可选环境变量
------------
SYMBOL / INTERVAL   覆盖标的与周期，默认 BTCUSDT / 15m
STATE_FILE          状态文件路径，默认脚本同目录 .signal_state.json
SERVERCHAN_KEY / PUSHPLUS_TOKEN / WECOM_WEBHOOK /
DINGTALK_WEBHOOK(+DINGTALK_SECRET) / TG_TOKEN+TG_CHAT_ID
                    其它通道，配了就会一起发（飞书失败不影响它们）

设计要点
--------
- 只在「已收线 K 线」上判定，最后一根未收线的 bar 丢弃，避免假信号。
- 状态文件记录已推送的 bar 时间，同一根 K 线只推一次，重跑不会重复轰炸。
- 三个公开行情源自动回退（币安 → OKX → Bybit），任一可用即可。
"""

import argparse
import base64
import hashlib
import hmac
import json
import os
import sys
import time
import urllib.parse
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

# ======================= 策略参数（与页面保持一致） =======================
SYMBOL = os.getenv("SYMBOL", "BTCUSDT")
INTERVAL = os.getenv("INTERVAL", "15m")
LENGTH = int(os.getenv("LENGTH", "50"))       # 计算周期
THRESH = float(os.getenv("THRESH", "0.65"))   # r2 阈值
CONFIRM = int(os.getenv("CONFIRM", "1"))      # 翻转确认根数
COOLDOWN = int(os.getenv("COOLDOWN", "30"))   # 两次翻转最小间隔（根）
USE_SLOPE = os.getenv("USE_SLOPE", "0") == "1"
# 允许「迟到补推」的最大根数。GitHub 免费定时实际间隔常被拉长到 30~70 分钟，
# 若要求翻转 K 线必须是当时最新一根，错过就永久漏推；这里允许在其后 N 根内补推。
MAX_LATE_BARS = int(os.getenv("MAX_LATE_BARS", "8"))

# ======================= 自定义行情接口（最高优先级） =======================
# 只要设了 MARKET_API_URL，就先走你的接口；失败才回退到币安/OKX/Bybit。
#   MARKET_API_URL          支持占位符 {symbol} {interval} {limit}
#   MARKET_API_KEY          需要鉴权时填密钥（不需要就留空）
#   MARKET_API_KEY_HEADER   密钥放在哪个 header，默认 Authorization
#   MARKET_API_KEY_PREFIX   密钥前缀，如 "Bearer "（注意结尾空格）
#   MARKET_API_INTERVAL     实际发给接口的周期值（默认同 INTERVAL；接口要 15 就设 15）
#   MARKET_API_FORMAT       auto / binance / okx / bybit / generic（默认 auto）
#   MARKET_API_NO_PARAMS    设 1 则不在 URL 后自动追加 symbol/interval/limit
#   MARKET_API_TIMEOUT      超时秒数，默认 15
MARKET_API_URL = os.getenv("MARKET_API_URL", "").strip()
MARKET_API_KEY = os.getenv("MARKET_API_KEY", "").strip()
MARKET_API_KEY_HEADER = os.getenv("MARKET_API_KEY_HEADER", "Authorization").strip() or "Authorization"
MARKET_API_KEY_PREFIX = os.getenv("MARKET_API_KEY_PREFIX", "")
MARKET_API_INTERVAL = os.getenv("MARKET_API_INTERVAL", INTERVAL).strip()
MARKET_API_FORMAT = os.getenv("MARKET_API_FORMAT", "auto").strip().lower()
MARKET_API_NO_PARAMS = os.getenv("MARKET_API_NO_PARAMS", "0") == "1"
MARKET_API_TIMEOUT = float(os.getenv("MARKET_API_TIMEOUT", "15"))

# 币安公开 K 线接口的根地址。公司网络挡了 api.binance.com 时，
# 可以指向你自己的代理/镜像，例如 https://proxy.example.com/binance
# 注意：公开行情接口不需要 API Key，任何情况下都不要把 Secret 填进来。
BINANCE_BASE = os.getenv("BINANCE_BASE", "https://api.binance.com").rstrip("/")
HTTP_PROXY = os.getenv("HTTP_PROXY") or os.getenv("HTTPS_PROXY") or ""

_HERE = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.getenv("STATE_FILE", os.path.join(_HERE, ".signal_state.json"))
PREVIEW_BARS = 200


def log(msg: str) -> None:
    print(msg, flush=True)


# ======================= 核心算法：复刻平台脚本 =======================
def signal_ma(close: pd.Series, length: int, thr: float):
    """复刻 LuxAlgo Signal Moving Average。返回 (ma 线, 方向序列, r2)。+1=多，-1=空。"""
    n = len(close)
    target = close.rolling(length).mean()
    x = pd.Series(np.arange(n, dtype=float), index=close.index)
    r2 = close.rolling(length).corr(x) ** 2

    ma = np.full(n, np.nan)
    osig = np.ones(n)
    abs_diff = target.diff().abs().values
    tgt_v = target.values
    close_v = close.values
    r2_v = r2.values

    for i in range(n):
        t = tgt_v[i]
        if not np.isfinite(t):
            continue
        prev_ma = ma[i - 1] if i > 0 and np.isfinite(ma[i - 1]) else t
        prev_os = osig[i - 1] if i > 0 else 1.0
        r = r2_v[i]
        if np.isfinite(r) and r > thr:
            pt = tgt_v[i - 1] if i > 0 and np.isfinite(tgt_v[i - 1]) else t
            d = close_v[i - 1] - pt if i > 0 else close_v[i] - t
            osig[i] = 1.0 if d >= 0 else -1.0          # 趋势态：更新方向
            ma[i] = r * t + (1.0 - r) * prev_ma        # 向 SMA 收敛
        else:
            osig[i] = prev_os                          # 震荡态：方向冻结
            ad = abs_diff[i]
            ad = 0.0 if not np.isfinite(ad) else ad
            ma[i] = prev_ma - ad * prev_os             # 沿旧方向平移
    return pd.Series(ma, index=close.index), pd.Series(osig, index=close.index), r2


def find_flips(close: pd.Series):
    """按页面 run() 的逻辑逐根找出「有效翻转」，返回 ([(位置, 方向)], ma, direction)。"""
    ma, direction, _ = signal_ma(close, LENGTH, THRESH)
    warm = LENGTH + 2
    last_flip = -10 ** 9
    conf_dir = 0
    pend_dir = 0
    pend_cnt = 0
    flips = []

    for i in range(max(0, warm), len(close)):
        cur = direction.iloc[i]
        if not np.isfinite(cur) or not np.isfinite(ma.iloc[i]):
            continue

        cand = 0
        if cur != conf_dir:
            if CONFIRM <= 1:
                cand = cur
            else:
                if pend_dir == cur:
                    pend_cnt += 1
                else:
                    pend_dir, pend_cnt = cur, 1
                if pend_cnt >= CONFIRM:
                    cand = cur
        else:
            pend_dir, pend_cnt = 0, 0

        if cand == 0 or cand == conf_dir:
            continue
        if COOLDOWN > 0 and (i - last_flip) < COOLDOWN:
            continue
        if USE_SLOPE:
            sl = ma.diff().iloc[i]
            if np.isfinite(sl) and ((cand > 0 and sl <= 0) or (cand < 0 and sl >= 0)):
                continue

        conf_dir = cand
        last_flip = i
        pend_dir, pend_cnt = 0, 0
        flips.append((i, int(cand)))
    return flips, ma, direction


# ======================= 自定义行情接口：通用解析器 =======================
_OHLCV = ["open", "high", "low", "close", "volume"]

# 时间字段的常见命名
_TS_KEYS = ("open_time", "openTime", "opentime", "open_time_ms", "ts", "timestamp",
            "time", "t", "start", "startTime", "start_time", "datetime", "date",
            "open_time_utc", "bar_time", "id")
_KEYS = {
    "open":   ("open", "o", "Open", "OPEN", "openPrice", "open_price"),
    "high":   ("high", "h", "High", "HIGH", "highPrice", "high_price"),
    "low":    ("low", "l", "Low", "LOW", "lowPrice", "low_price"),
    "close":  ("close", "c", "Close", "CLOSE", "last", "price", "closePrice", "close_price"),
    "volume": ("volume", "v", "vol", "Volume", "baseVolume", "volume_base", "amount"),
}


def _pick(d: dict, names):
    for k in names:
        if k in d and d[k] is not None:
            return d[k]
    return None


def _ts_to_dt(v):
    """把 秒/毫秒/微秒/纳秒 时间戳或 ISO 字符串统一成 tz=UTC 的 Timestamp。"""
    if isinstance(v, str):
        s = v.strip()
        if s and (s.replace(".", "", 1).isdigit()):
            v = float(s)
        else:
            return pd.to_datetime(s, utc=True, errors="coerce")
    try:
        f = float(v)
    except (TypeError, ValueError):
        return pd.NaT
    if not np.isfinite(f):
        return pd.NaT
    if f > 1e17:
        return pd.to_datetime(int(f), unit="ns", utc=True)
    if f > 1e14:
        return pd.to_datetime(int(f), unit="us", utc=True)
    if f > 1e11:
        return pd.to_datetime(int(f), unit="ms", utc=True)
    return pd.to_datetime(int(f), unit="s", utc=True)


def _find_rows(obj, depth=0):
    """从各种包装结构里找出 K 线数组（list[list] 或 list[dict]）。"""
    if isinstance(obj, list):
        if obj and isinstance(obj[0], (list, tuple, dict)):
            return list(obj)
        return None
    if isinstance(obj, dict):
        for k in ("data", "klines", "candles", "bars", "list", "result", "rows",
                  "items", "records", "ohlcv", "values", "quotes"):
            if k in obj:
                got = _find_rows(obj[k], depth + 1)
                if got:
                    return got
        if depth < 3:
            for v in obj.values():
                got = _find_rows(v, depth + 1)
                if got:
                    return got
    return None


def _looks_like_time(v) -> bool:
    if isinstance(v, str):
        s = v.strip()
        if s and s.replace(".", "", 1).isdigit():
            return float(s) > 1e8
        return any(ch in s for ch in ("-", "T", ":"))
    try:
        f = float(v)
    except (TypeError, ValueError):
        return False
    return f > 1e8


def _rows_to_df(rows) -> pd.DataFrame:
    """把任意形态的 K 线数组统一成 OHLCV + UTC 索引。"""
    if not rows:
        raise ValueError("K 线数组为空")

    recs = []
    if isinstance(rows[0], dict):
        for r in rows:
            if not isinstance(r, dict):
                continue
            ts_raw = _pick(r, _TS_KEYS)
            rec = {"ts": _ts_to_dt(ts_raw)}
            for name in _OHLCV:
                v = _pick(r, _KEYS[name])
                rec[name] = float(v) if v is not None else np.nan
            recs.append(rec)
    else:
        # list 形态：先判断时间在第 0 位还是最后一位
        sample = rows[0]
        time_first = _looks_like_time(sample[0]) if len(sample) >= 5 else True
        if not time_first and _looks_like_time(sample[-1]):
            time_first = False
        else:
            time_first = True

        for r in rows:
            if not isinstance(r, (list, tuple)) or len(r) < 5:
                continue
            if time_first:
                ts_raw, body = r[0], r[1:6]
            else:
                ts_raw, body = r[-1], r[0:5]
            if len(body) < 4:
                continue
            rec = {"ts": _ts_to_dt(ts_raw)}
            rec["open"], rec["high"], rec["low"], rec["close"] = [float(x) for x in body[:4]]
            rec["volume"] = float(body[4]) if len(body) > 4 and body[4] is not None else 0.0
            recs.append(rec)

    df = pd.DataFrame(recs)
    if df.empty:
        raise ValueError("解析后没有有效 K 线")

    df = df.dropna(subset=["ts", "close"])
    df = df.drop_duplicates(subset=["ts"], keep="last")
    df = df.sort_values("ts")
    df = df.set_index("ts")
    df.index.name = "time"
    for c in _OHLCV:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["volume"] = df["volume"].fillna(0.0)
    return df[_OHLCV]


def _render_url(symbol: str, interval: str, limit: int) -> str:
    """填占位符；没有占位符则自动追加查询参数。"""
    import urllib.parse as _up
    url = MARKET_API_URL
    has_ph = any(p in url for p in ("{symbol}", "{interval}", "{limit}"))
    if has_ph:
        return (url.replace("{symbol}", _up.quote(str(symbol)))
                   .replace("{interval}", _up.quote(str(interval)))
                   .replace("{limit}", str(int(limit))))
    if MARKET_API_NO_PARAMS:
        return url
    sep = "&" if "?" in url else "?"
    q = _up.urlencode({"symbol": symbol, "interval": interval, "limit": int(limit)})
    return f"{url}{sep}{q}"


def fetch_custom(symbol=SYMBOL, interval=None, limit=PREVIEW_BARS) -> pd.DataFrame:
    """走用户提供的行情接口。"""
    iv = MARKET_API_INTERVAL or (interval or INTERVAL)
    url = _render_url(symbol, iv, limit)

    headers = {"User-Agent": "lhk-signal-alert/1.0", "Accept": "application/json"}
    if MARKET_API_KEY:
        headers[MARKET_API_KEY_HEADER] = MARKET_API_KEY_PREFIX + MARKET_API_KEY

    resp = requests.get(url, headers=headers, timeout=MARKET_API_TIMEOUT)
    resp.raise_for_status()
    try:
        obj = resp.json()
    except ValueError:
        raise ValueError(f"接口返回的不是 JSON（前 120 字符：{resp.text[:120]!r}）")

    fmt = MARKET_API_FORMAT
    if fmt == "binance" and isinstance(obj, list):
        obj = {"data": obj}
    rows = _find_rows(obj)
    if not rows:
        raise ValueError("响应里定位不到 K 线数组，用 --probe 查看结构后告诉我")

    df = _rows_to_df(rows)
    if len(df) > limit:
        df = df.iloc[-limit:]
    return _drop_unclosed(df, interval or INTERVAL)


# ======================= 行情获取（多源回退） =======================
def _drop_unclosed(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    mins = {"5m": 5, "15m": 15, "30m": 30, "1h": 60, "2h": 120, "4h": 240, "1d": 1440}.get(interval, 15)
    if df.empty:
        return df
    now = datetime.now(timezone.utc)
    last_open = df.index[-1]
    if (now - last_open).total_seconds() < mins * 60:
        return df.iloc[:-1]
    return df


def fetch_klines(symbol=SYMBOL, interval=INTERVAL, limit=PREVIEW_BARS) -> pd.DataFrame:
    """返回已收线 OHLCV，索引为 UTC 时间。
    优先用自定义接口（MARKET_API_URL），失败再依次尝试 币安 / OKX / Bybit。"""
    errs = []
    cols = ["open", "high", "low", "close", "volume"]

    if MARKET_API_URL:
        try:
            out = fetch_custom(symbol, interval, limit)
            if len(out):
                log(f"行情来源：自定义接口（{len(out)} 根已收线）")
                return out
            errs.append("自定义接口: 空数据")
        except Exception as e:
            errs.append(f"自定义接口: {e}")

    try:
        r = requests.get(f"{BINANCE_BASE}/api/v3/klines",
                         params={"symbol": symbol, "interval": interval, "limit": limit},
                         timeout=10,
                         proxies={"http": HTTP_PROXY, "https": HTTP_PROXY} if HTTP_PROXY else None)
        r.raise_for_status()
        df = pd.DataFrame(r.json(), columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "qav", "trades", "tbb", "tbq", "ignore"])
        df = df[["open_time"] + cols].astype({c: float for c in cols})
        df.index = pd.to_datetime(df["open_time"], unit="ms", utc=True)
        out = _drop_unclosed(df[cols], interval)
        if len(out):
            return out
        errs.append("binance: 空数据")
    except Exception as e:
        errs.append(f"binance: {e}")

    try:
        bar = {"5m": "5m", "15m": "15m", "30m": "30m", "1h": "1H", "4h": "4H", "1d": "1D"}.get(interval, "15m")
        inst = symbol.replace("USDT", "-USDT")
        r = requests.get("https://www.okx.com/api/v5/market/candles",
                         params={"instId": inst, "bar": bar, "limit": min(limit, 300)},
                         timeout=10)
        r.raise_for_status()
        data = r.json()["data"][::-1]
        df = pd.DataFrame(data, columns=["ts", "open", "high", "low", "close",
                                         "vol", "volCcy", "volCcyQuote", "confirm"])
        df = df[df["confirm"] == "1"]
        df = df.rename(columns={"vol": "volume"})
        df = df[["ts"] + cols].astype({c: float for c in cols})
        df.index = pd.to_datetime(df["ts"].astype("int64"), unit="ms", utc=True)
        out = _drop_unclosed(df[cols], interval)
        if len(out):
            return out
        errs.append("okx: 空数据")
    except Exception as e:
        errs.append(f"okx: {e}")

    try:
        iv = {"5m": "5", "15m": "15", "30m": "30", "1h": "60", "4h": "240", "1d": "D"}.get(interval, "15")
        r = requests.get("https://api.bybit.com/v5/market/kline",
                         params={"category": "spot", "symbol": symbol, "interval": iv,
                                 "limit": min(limit, 1000)},
                         timeout=10)
        r.raise_for_status()
        data = r.json()["result"]["list"][::-1]
        df = pd.DataFrame(data, columns=["ts"] + cols + ["turnover"])
        df = df[["ts"] + cols].astype({c: float for c in cols})
        df.index = pd.to_datetime(df["ts"].astype("int64"), unit="ms", utc=True)
        out = _drop_unclosed(df[cols], interval)
        if len(out):
            return out
        errs.append("bybit: 空数据")
    except Exception as e:
        errs.append(f"bybit: {e}")

    raise RuntimeError("所有行情源都失败：\n  " + "\n  ".join(errs))


# ======================= 推送通道 =======================
FEISHU_CODE_HINT = {
    19001: "webhook 地址无效或机器人已删除/移出群。重新复制群机器人里的 Webhook 地址。",
    19002: "请求体格式不对（一般不会出现，除非手工改过脚本）。",
    19003: "机器人已被移出群，或群已解散。",
    19021: "签名校验失败：开了「签名校验」但 FEISHU_SECRET 没填或填错；也可能是本机时间偏差超过 1 小时，请校准系统时间。",
    19024: "关键词不匹配：群机器人设了「自定义关键词」，但消息里没有该词。把关键词改成「信号」，或改用「签名校验」。",
    9499: "请求过于频繁（上限 100 次/分钟、5 次/秒），稍后重试即可。",
}


def _feishu_sign(secret: str):
    ts = str(int(time.time()))
    string_to_sign = f"{ts}\n{secret}"
    sign = base64.b64encode(
        hmac.new(string_to_sign.encode("utf-8"), b"", hashlib.sha256).digest()
    ).decode("utf-8")
    return ts, sign


def send_feishu(title: str, body: str) -> bool:
    """飞书群自定义机器人。支持开启签名校验的机器人。"""
    hook = os.getenv("FEISHU_WEBHOOK", "").strip()
    if not hook:
        return False
    secret = os.getenv("FEISHU_SECRET", "").strip()
    payload = {"msg_type": "text", "content": {"text": f"{title}\n{body}"}}
    if secret:
        ts, sign = _feishu_sign(secret)
        payload["timestamp"] = ts
        payload["sign"] = sign

    for attempt in range(1, 3):
        try:
            r = requests.post(hook, json=payload, timeout=10)
            j = {}
            try:
                j = r.json()
            except Exception:
                pass
            code = j.get("code", j.get("StatusCode"))
            if (code == 0) or (code is None and r.ok):
                log("飞书：发送成功")
                return True
            hint = FEISHU_CODE_HINT.get(code, "")
            log(f"飞书：返回异常 {j or r.text[:200]}"
                + (f"\n  → {hint}" if hint else ""))
        except Exception as e:
            log(f"飞书：第 {attempt} 次失败 {e}")
        if attempt == 1:
            time.sleep(2)
    return False


def push(title: str, body: str) -> bool:
    """按已配置的环境变量逐个尝试推送，任一成功即 True。"""
    tried, ok_any = [], False

    if os.getenv("FEISHU_WEBHOOK", "").strip():
        tried.append("飞书")
        ok_any |= send_feishu(title, body)

    key = os.getenv("SERVERCHAN_KEY", "").strip()
    if key:
        tried.append("ServerChan")
        try:
            r = requests.post(f"https://sctapi.ftqq.com/{key}.send",
                              data={"title": title, "desp": body.replace("\n", "\n\n")},
                              timeout=10)
            ok_any |= bool(r.ok and r.json().get("code") == 0)
        except Exception as e:
            log(f"[warn] ServerChan 失败: {e}")

    token = os.getenv("PUSHPLUS_TOKEN", "").strip()
    if token:
        tried.append("PushPlus")
        try:
            r = requests.post("https://www.pushplus.plus/send",
                              json={"token": token, "title": title,
                                    "content": body, "template": "markdown"}, timeout=10)
            ok_any |= bool(r.ok and r.json().get("code") == 200)
        except Exception as e:
            log(f"[warn] PushPlus 失败: {e}")

    hook = os.getenv("WECOM_WEBHOOK", "").strip()
    if hook:
        tried.append("企业微信")
        try:
            r = requests.post(hook, json={"msgtype": "markdown",
                                          "markdown": {"content": f"**{title}**\n{body}"}},
                              timeout=10)
            ok_any |= bool(r.ok and r.json().get("errcode") == 0)
        except Exception as e:
            log(f"[warn] 企业微信失败: {e}")

    dhook = os.getenv("DINGTALK_WEBHOOK", "").strip()
    if dhook:
        tried.append("钉钉")
        try:
            url = dhook
            secret = os.getenv("DINGTALK_SECRET", "").strip()
            if secret:
                ts = str(round(time.time() * 1000))
                sign = base64.b64encode(hmac.new(
                    secret.encode(), f"{ts}\n{secret}".encode(), hashlib.sha256).digest()).decode()
                url = f"{dhook}&timestamp={ts}&sign={urllib.parse.quote_plus(sign)}"
            r = requests.post(url, json={"msgtype": "markdown",
                                         "markdown": {"title": title, "text": f"### {title}\n\n{body}"}},
                              timeout=10)
            ok_any |= bool(r.ok and r.json().get("errcode") == 0)
        except Exception as e:
            log(f"[warn] 钉钉失败: {e}")

    tg_token = os.getenv("TG_TOKEN", "").strip()
    tg_chat = os.getenv("TG_CHAT_ID", "").strip()
    if tg_token and tg_chat:
        tried.append("Telegram")
        try:
            r = requests.post(f"https://api.telegram.org/bot{tg_token}/sendMessage",
                              json={"chat_id": tg_chat, "text": f"{title}\n{body}"}, timeout=10)
            ok_any |= bool(r.ok and r.json().get("ok"))
        except Exception as e:
            log(f"[warn] Telegram 失败: {e}")

    if not tried:
        log("!! 未配置任何推送通道，仅打印到终端：")
        log(f"{title}\n{body}")
        return False
    log(f"推送通道：{', '.join(tried)} → {'成功' if ok_any else '全部失败'}")
    return ok_any


# ======================= 主流程 =======================
def fmt_price(p: float) -> str:
    """按价格量级自适应小数位。统一 .2f 会把 0.002784 这样的币显示成 0.00。"""
    p = float(p)
    if p >= 1:
        return f"{p:.2f}"
    s = f"{p:.8f}".rstrip("0")
    _, _, frac = s.partition(".")
    if len(frac) < 2:          # 至少保留两位小数，避免出现 "0.5"
        s = f"{p:.2f}"
    return s


def build_message(dir_sign: int, bar_time: str, price: float, late_bars: int = 0):
    direction_txt = "做多 🟢" if dir_sign > 0 else "做空 🔴"
    title = f"【{'多' if dir_sign > 0 else '空'}信号】{SYMBOL} {INTERVAL} {direction_txt}"
    lines = [
        f"标的：{SYMBOL}（{INTERVAL}）",
        f"信号：{direction_txt}",
        f"触发 K 线：{bar_time} UTC",
        f"触发价（收盘）：{fmt_price(price)}",
        f"参数：L={LENGTH} 阈值={THRESH} 确认={CONFIRM} 冷却={COOLDOWN}",
    ]
    if late_bars > 0:
        lines.append(f"（迟到补推：该翻转已隔 {late_bars} 根 K 线才被发现）")
    lines.append("来源：自编指标「信号移动平均线」复刻计算，仅供参考，非投资建议")
    return title, "\n".join(lines)


def run_probe() -> int:
    """只打接口、不推送：把原始返回结构打印出来，方便适配解析规则。"""
    if not MARKET_API_URL:
        log("还没设置 MARKET_API_URL。先举例：")
        log('  export MARKET_API_URL="https://你的域名/api/klines?symbol={symbol}&interval={interval}&limit={limit}"')
        log("  如需鉴权再设 MARKET_API_KEY / MARKET_API_KEY_HEADER / MARKET_API_KEY_PREFIX")
        return 1

    iv = MARKET_API_INTERVAL or INTERVAL
    url = _render_url(SYMBOL, iv, 10)
    log(f"=== 探测模式 ===\n请求地址：{url}")
    headers = {"User-Agent": "lhk-signal-alert/1.0", "Accept": "application/json"}
    if MARKET_API_KEY:
        masked = MARKET_API_KEY[:4] + "***" + MARKET_API_KEY[-2:] if len(MARKET_API_KEY) > 8 else "***"
        log(f"鉴权头：{MARKET_API_KEY_HEADER}: {MARKET_API_KEY_PREFIX}{masked}")
        headers[MARKET_API_KEY_HEADER] = MARKET_API_KEY_PREFIX + MARKET_API_KEY
    else:
        log("鉴权头：无（未设 MARKET_API_KEY）")

    try:
        resp = requests.get(url, headers=headers, timeout=MARKET_API_TIMEOUT)
    except Exception as e:
        log(f"❌ 请求失败：{e}")
        log("   公司网络可能需要代理，或域名写错。")
        return 1

    log(f"HTTP {resp.status_code}  返回 {len(resp.content)} 字节")
    if resp.status_code != 200:
        log(f"❌ 非 200。返回前 500 字符：\n{resp.text[:500]}")
        return 1

    try:
        obj = resp.json()
    except ValueError:
        log(f"❌ 不是 JSON。前 500 字符：\n{resp.text[:500]}")
        return 1

    dump = json.dumps(obj, ensure_ascii=False, indent=2)
    out_path = os.path.join(_HERE, "probe_sample.json")
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(dump)
        log(f"✅ 原始返回已存到：{out_path}")
    except Exception as e:
        log(f"（保存失败，不影响查看：{e}）")

    log("=== 返回结构（截断 1500 字符）===")
    log(dump[:1500])

    rows = _find_rows(obj)
    if not rows:
        log("\n⚠️ 自动定位不到 K 线数组。请把上面保存的 probe_sample.json 发我，我按你的结构改解析。")
        return 0

    log(f"\n找到疑似 K 线数组：{len(rows)} 条，第一条 = {rows[0]}")
    try:
        df = _rows_to_df(rows)
    except Exception as e:
        log(f"\n⚠️ 能定位到数组但解析失败：{e}。同样把 probe_sample.json 发我。")
        return 0

    log(f"\n✅ 解析成功：{len(df)} 根")
    log("--- 最后 3 根（未剔除未收线）---")
    log(df.tail(3).to_string())
    dropped = _drop_unclosed(df, INTERVAL)
    log(f"\n剔除未收线后剩 {len(dropped)} 根，若要算信号至少需要 {LENGTH + 5} 根")
    return 0


def run_test() -> int:
    """发一条测试消息，验证 webhook 是否配置正确。"""
    log("=== 测试模式：发送一条测试消息 ===")
    title = f"【测试】{SYMBOL} {INTERVAL} 信号推送通道自检"
    body = "\n".join([
        "这是一条测试消息，收到即说明推送通道配置成功。",
        f"发送时间：{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC",
        f"参数：L={LENGTH} 阈值={THRESH} 确认={CONFIRM} 冷却={COOLDOWN}",
    ])
    ok = push(title, body)
    if not ok:
        log("未收到成功回执。请检查：")
        log("  1. FEISHU_WEBHOOK 是否完整（以 https://open.feishu.cn/open-apis/bot/v2/hook/ 开头）")
        log("  2. 若机器人开启了「签名校验」，必须同时设置 FEISHU_SECRET")
        log("  3. 机器人是否已被移出群 / 群是否设置了关键词限制")
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="自编指标多空翻转 → 外部推送")
    ap.add_argument("--test", action="store_true", help="只发送一条测试消息")
    ap.add_argument("--probe", action="store_true", help="只探测行情接口结构，不推送")
    ap.add_argument("--dry", action="store_true", help="算一遍但不推送（调试用）")
    args = ap.parse_args()

    if args.probe:
        return run_probe()
    if args.test:
        return run_test()

    try:
        df = fetch_klines()
    except Exception as e:
        log("❌ 取不到行情，本次跳过。")
        for line in str(e).splitlines():
            log("   " + line)
        log("")
        log("排查顺序：")
        log("  1. 设了 MARKET_API_URL 的话，先跑 --probe 看接口是否通、字段是否认得出")
        log("  2. 公司网络常挡交易所域名；可挂代理，或改用你自己的行情接口")
        log("  3. 若你的接口周期值不是 15m（比如要 15），设 MARKET_API_INTERVAL")
        return 2

    if len(df) < LENGTH + 5:
        log(f"K 线不足（{len(df)} 根），跳过")
        return 0

    close = df["close"]
    flips, ma, direction = find_flips(close)
    if not flips:
        log("当前区间内没有有效翻转")
        return 0

    last_i, last_dir = flips[-1]
    last_bar_time = close.index[last_i]
    last_price = float(close.iloc[last_i])
    cur_dir = int(direction.iloc[-1])
    this_bar = last_bar_time.strftime("%Y-%m-%d %H:%M")

    state = {}
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                state = json.load(f)
        except Exception:
            state = {}

    prev_sent = state.get("last_bar_time")
    latest_bar = close.index[-1].strftime("%Y-%m-%d %H:%M")
    latest_price = float(close.iloc[-1])
    log(f"最新已收线 K 线：{latest_bar} UTC  收盘 {fmt_price(latest_price)}")
    log(f"最近一次翻转 K 线：{this_bar} UTC  收盘 {fmt_price(last_price)}")
    log(f"最近一次有效翻转：{this_bar} → {'多' if last_dir > 0 else '空'}"
        f"（当前方向：{'多' if cur_dir > 0 else '空'}）")

    # 只要「最近一次有效翻转」这根 K 线还没推过，就补推。
    # 旧逻辑要求 last_i == len(close)-1（翻转必须正好是最新一根），
    # 但 GitHub 定时实际间隔中位数 ~42 分钟，15 分钟的窗口经常踩不中 → 永久漏推。
    late_bars = (len(close) - 1) - last_i
    is_new = (prev_sent != this_bar) and (late_bars <= MAX_LATE_BARS)
    if not is_new:
        if prev_sent == this_bar:
            reason = "这根 K 线的信号已推送过，跳过（防重复）"
        elif late_bars > MAX_LATE_BARS:
            reason = (f"最近翻转已隔 {late_bars} 根 K 线，超过补推上限 {MAX_LATE_BARS} 根，跳过"
                      "（多半是首次运行或状态文件丢失，避免推一条过时信号）")
        else:
            reason = "最后一根不是新翻转，不推送"
        log(reason)
        state.update({"symbol": SYMBOL, "interval": INTERVAL,
                      "last_flip_bar": this_bar, "last_flip_dir": last_dir,
                      "last_check_utc": datetime.now(timezone.utc).isoformat()})
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
        return 0

    if late_bars > 0:
        log(f"⏱ 迟到补推：该翻转已隔 {late_bars} 根 K 线（定时任务上一轮没踩中窗口）")

    title, body = build_message(last_dir, this_bar, last_price, late_bars=late_bars)
    if args.dry:
        log("=== [dry] 本应推送的内容 ===")
        log(title)
        log(body)
        return 0
    ok = push(title, body)

    state.update({
        "symbol": SYMBOL, "interval": INTERVAL,
        "last_bar_time": this_bar, "last_flip_bar": this_bar,
        "last_flip_dir": last_dir, "last_price": last_price,
        "last_push_ok": bool(ok),
        "last_check_utc": datetime.now(timezone.utc).isoformat(),
    })
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

# ------------------------------------------------------------------
# 常驻运行（每 15 分钟一次，错开整点避开收线抖动）：
#   crontab -e
#   1,16,31,46 * * * * cd /path/to/dir && /usr/bin/python3 lhk_signal_alert.py >> run.log 2>&1
# ------------------------------------------------------------------
