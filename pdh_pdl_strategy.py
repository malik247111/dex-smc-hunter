import os
import time
import requests
from google import genai
from pdh_pdl_strategy import (
    StrategyConfig,
    TokenData,
    Verdict,
    evaluate_pdh_pdl_strategy,
)

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
ACCOUNT_BALANCE_USD = float(os.environ.get("ACCOUNT_BALANCE_USD", "1000"))

# Strategy config tuned slightly for real Solana micro-cap launches
PDH_PDL_CONFIG = StrategyConfig(
    max_first_4h_ath_mc=200_000.0,
    min_lp_usd=15_000.0,
    max_top10_holders_pct=25.0,
    max_active_bundles_pct=5.0,  # 0.0 skips almost all pump/raydium launches
)


def fetch_solana_candidates():
    boosts_url = "https://api.dexscreener.com/token-boosts/latest/v1"
    resp = requests.get(boosts_url, timeout=15)
    resp.raise_for_status()
    boosts = resp.json()

    sol_addresses = []
    seen = set()
    for item in boosts:
        if item.get("chainId") == "solana":
            addr = item.get("tokenAddress")
            if addr and addr not in seen:
                seen.add(addr)
                sol_addresses.append(addr)
        if len(sol_addresses) >= 25:
            break

    if not sol_addresses:
        return []

    pairs_url = f"https://api.dexscreener.com/tokens/v1/solana/{','.join(sol_addresses)}"
    pairs_resp = requests.get(pairs_url, timeout=15)
    pairs_resp.raise_for_status()
    pairs = pairs_resp.json()

    candidates = []
    seen_pairs = set()
    for pair in pairs:
        if pair.get("chainId") != "solana":
            continue
        base = pair.get("baseToken", {})
        ca = base.get("address")
        pair_address = pair.get("pairAddress")
        if not ca or not pair_address or ca in seen_pairs:
            continue

        liq = float((pair.get("liquidity") or {}).get("usd") or 0)
        vol_24h = float((pair.get("volume") or {}).get("h24") or 0)
        fdv = float(pair.get("fdv") or 0)
        price_usd = float(pair.get("priceUsd") or 0)
        txns_1h = (pair.get("txns") or {}).get("h1") or {}
        buys_1h = int(txns_1h.get("buys") or 0)
        sells_1h = int(txns_1h.get("sells") or 0)
        total_1h = buys_1h + sells_1h
        buy_ratio = (buys_1h / total_1h * 100) if total_1h > 0 else 0
        price_change_1h = float((pair.get("priceChange") or {}).get("h1") or 0)
        price_change_24h = float((pair.get("priceChange") or {}).get("h24") or 0)

        if liq < 12000 or vol_24h < liq * 4.0 or total_1h < 20:
            continue

        seen_pairs.add(ca)
        candidates.append({
            "name": base.get("name", "Unknown"),
            "symbol": base.get("symbol", "UNKNOWN"),
            "ca": ca,
            "pair_address": pair_address,
            "price": price_usd,
            "liquidity_usd": round(liq, 2),
            "volume_24h_usd": round(vol_24h, 2),
            "vol_liq_ratio": round(vol_24h / liq, 2),
            "fdv": round(fdv, 2),
            "buys_1h": buys_1h,
            "sells_1h": sells_1h,
            "buy_ratio_1h": round(buy_ratio, 1),
            "price_change_1h": price_change_1h,
            "price_change_24h": price_change_24h,
        })

    return candidates[:8]


def fetch_rugcheck_audit(ca: str) -> dict:
    """Pulls basic safety flags from RugCheck public API."""
    defaults = {
        "lp_burned_or_locked": False,
        "mint_and_freeze_revoked": False,
        "has_token2022_red_flags": False,
        "top10_holders_pct": 100.0,
        "active_bundles_or_insiders_pct": 0.0,
    }
    try:
        r = requests.get(f"https://api.rugcheck.xyz/v1/tokens/{ca}/report", timeout=10)
        if r.status_code != 200:
            return defaults
        data = r.json()

        mint_revoked = data.get("mintAuthority") is None
        freeze_revoked = data.get("freezeAuthority") is None

        top_holders = data.get("topHolders") or []
        top10_pct = sum(float(h.get("pct") or 0) for h in top_holders[:10])

        markets = data.get("markets") or []
        lp_locked = any(
            float((m.get("lp") or {}).get("lpLockedPct") or 0) >= 95.0
            for m in markets
        )

        risks = data.get("risks") or []
        risk_names = " ".join((x.get("name") or "").lower() for x in risks)
        token2022_flag = any(
            k in risk_names for k in ["permanent delegate", "transfer hook", "transfer fee"]
        )

        return {
            "lp_burned_or_locked": lp_locked,
            "mint_and_freeze_revoked": mint_revoked and freeze_revoked,
            "has_token2022_red_flags": token2022_flag,
            "top10_holders_pct": round(top10_pct, 2),
            "active_bundles_or_insiders_pct": 0.0,
        }
    except Exception:
        return defaults


def fetch_ohlcv(pair_address: str, timeframe: str, aggregate: int, limit: int = 24) -> list:
    """Fetches OHLCV candles from GeckoTerminal: [ts, open, high, low, close, vol]."""
    url = (
        f"https://api.geckoterminal.com/api/v2/networks/solana/pools/"
        f"{pair_address}/ohlcv/{timeframe}?aggregate={aggregate}&limit={limit}"
    )
    try:
        r = requests.get(url, timeout=10)
        if r.status_code != 200:
            return []
        candles = ((r.json().get("data") or {}).get("attributes") or {}).get("ohlcv_list") or []
        return sorted(candles, key=lambda c: c[0])  # oldest -> newest
    except Exception:
        return []


def detect_15m_bullish_choch(candles_15m: list) -> bool:
    """Lightweight bullish CHoCH check: latest close breaks above prior swing high after
      if len(candles_15m) < 6:
        return False
    highs = [float(c[2]) for c in candles_15m]
    lows = [float(c[3]) for c in candles_15m]
    closes = [float(c[4]) for c in candles_15m]

    swept_low = min(lows[-3:]) <= min(lows[-6:-3])
    broke_high = closes[-1] > max(highs[-5:-2])
    return swept_low and broke_high


def build_token_data(cand: dict) -> TokenData | None:
    candles_4h = fetch_ohlcv(cand["pair_address"], "hour", 4, limit=18)
    candles_15m = fetch_ohlcv(cand["pair_address"], "minute", 15, limit=12)
    if len(candles_4h) < 3 or cand["price"] <= 0 or cand["fdv"] <= 0:
        return None

    mc_scale = cand["fdv"] / cand["price"]

    first_4h = candles_4h[0]
    f_open, f_high, f_low, f_close = map(float, first_4h[1:5])
    candle_range = max(f_high - f_low, 1e-12)
    upper_wick = f_high - max(f_open, f_close)
    first_4h_red_or_wick = (f_close < f_open) or (upper_wick / candle_range >= 0.40)

    prev_day_4h = candles_4h[:-1][-6:]
    pdh_mc = round(max(float(c[2]) for c in prev_day_4h) * mc_scale, 2)
    pdl_mc = round(min(float(c[3]) for c in prev_day_4h) * mc_scale, 2)
    first_4h_ath_mc = round(f_high * mc_scale, 2)

    audit = fetch_rugcheck_audit(cand["ca"])
    return TokenData(
        symbol=cand["symbol"],
        contract_address=cand["ca"],
        first_4h_closed_red_or_wick=first_4h_red_or_wick,
        first_4h_ath_mc=first_4h_ath_mc,
        pdh_mc=pdh_mc,
        pdl_mc=pdl_mc,
        current_mc=cand["fdv"],
        ltf_15m_bullish_choch=detect_15m_bullish_choch(candles_15m),
        lp_usd=cand["liquidity_usd"],
        lp_burned_or_locked=audit["lp_burned_or_locked"],
        mint_and_freeze_revoked=audit["mint_and_freeze_revoked"],
        has_token2022_red_flags=audit["has_token2022_red_flags"],
        top10_holders_pct=audit["top10_holders_pct"],
        active_bundles_or_insiders_pct=audit["active_bundles_or_insiders_pct"],
    )


def format_pdh_pdl_alert(result) -> str:
    tag = "🚨 *PDH/PDL EXECUTE*" if result.verdict == Verdict.EXECUTE else "👀 *PDH/PDL WATCH (WAIT CHoCH)*"
    lines = [
        f"{tag} — *{result.symbol}*",
        f"- *CA:* `{result.contract_address}`",
        f"- *Verdict:* `{result.verdict.value}`",
    ]
    if result.entry_mc:
        lines.extend([
            f"- *Entry MC:* ${result.entry_mc:,.0f}",
            f"- *Hard SL:* ${result.hard_stop_loss_mc:,.0f}",
            f"- *TP1 (50% + BE):* ${result.tp1_mc:,.0f} (R:R {result.rr_tp1}x)",
            f"- *TP2 (PDH):* ${result.tp2_mc:,.0f} (R:R {result.rr_tp2}x)",
            f"- *Size (1% risk):* ${result.position_size_usd:,.2f} (max risk ${result.max_risk_usd:,.2f})",
        ])
    for r in result.reasons:
        lines.append(f"- _{r}_")
    return "\n".join(lines)


def analyze_with_gemini(candidates):
    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = f"""You are an institutional Solana DEX Smart Money Concepts (SMC) analyst. Review these filtered Solana candidates and select ONLY high-conviction setups with healthy liquidity, strong turnover, and clean momentum.

QUALIFICATION RULES:
1. Liquidity >= $12,000, Vol/Liq >= 4.0x, FDV balanced relative to volume/liquidity.
2. Either strong 1h buy momentum (>= 55% buys) OR a controlled intraday pullback on high volume into a demand/order block zone.
3. Reject extreme single-candle dumps or suspicious wash-trading metrics.

If NO tokens qualify cleanly, reply with the exact string: NO_QUALIFYING_TOKENS

Otherwise, output ONLY this exact Telegram format for each qualifying token (no intro or outro):

1. *[Token Name]*
   - *Symbol:* [SYMBOL]
   - *Contract Address:* `[CA]`
   - *Price:* $[Price]
   - *Liquidity:* $[Liquidity]
   - *24h Volume:* $[24h Volume] (Vol/Liq: [Ratio]x)
   - *FDV:* $[FDV]
   - *1h Buy/Sell Ratio:* [Buy %]% buys ([Buys] buys / [Sells] sells)
   - *SMC & Risk Note:* [1 concise, unvarnished sentence on SMC structure/pullback/expansion and primary risk]

End with:
_Quick Check: Verify RugCheck safety + confirm 15m/1H liquidity sweep and CHoCH/BOS into OB/FVG before entry._

CANDIDATES:
{candidates}
"""
    for model_name in ["gemini-3.5-flash-lite", "gemini-3.5-flash-lite", "gemini-2.5-flash-lite"]:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            return (response.text or "").strip()
        except Exception as e:
            if "503" in str(e) or "429" in str(e):
                time.sleep(10)
                continue
            raise
    return "NO_QUALIFYING_TOKENS"


def send_telegram(message):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "Markdown",
        "disable_web_page_preview": True,
    }
    resp = requests.post(url, json=payload, timeout=15)
    resp.raise_for_status()


def main():
    candidates = fetch_solana_candidates()
    print(f"Fetched {len(candidates)} candidate tokens passing on-chain thresholds.")
    if not candidates:
        return

    for cand in candidates:
        token_data = build_token_data(cand)
        if not token_data:
            continue
        result = evaluate_pdh_pdl_strategy(
            token_data,
            account_balance_usd=ACCOUNT_BALANCE_USD,
            cfg=PDH_PDL_CONFIG,
        )
        print(f"PDH/PDL [{cand['symbol']}]: {result.verdict.value} — {result.reasons}")
        if result.verdict in (Verdict.EXECUTE, Verdict.ALERT_WAIT_CHOCH):
            send_telegram(format_pdh_pdl_alert(result))
        time.sleep(1.5)

    alert = analyze_with_gemini(candidates)
    if not alert or "NO_QUALIFYING_TOKENS" in alert:
        print("No tokens passed Gemini SMC qualification.")
        return

    send_telegram(alert)
    print("Alert sent to Telegram.")


if __name__ == "__main__":
    main()
