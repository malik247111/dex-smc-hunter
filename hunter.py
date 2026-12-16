import os
import time
import requests
from google import genai

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
TELEGRAM_CHAT_ID = os.environ["TELEGRAM_CHAT_ID"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]

def fetch_solana_candidates():
    # Fetch latest boosted & active Solana pairs from DexScreener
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
        if not ca or ca in seen_pairs:
            continue

        liq = float((pair.get("liquidity") or {}).get("usd") or 0)
        vol_24h = float((pair.get("volume") or {}).get("h24") or 0)
        fdv = float(pair.get("fdv") or 0)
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
            "price": pair.get("priceUsd", "0"),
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

    alert = analyze_with_gemini(candidates)
    if not alert or "NO_QUALIFYING_TOKENS" in alert:
        print("No tokens passed Gemini SMC qualification.")
        return

    send_telegram(alert)
    print("Alert sent to Telegram.")

if __name__ == "__main__":
    main()
    
