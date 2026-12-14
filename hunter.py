import os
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
    seen_tokens = set()
    for p in pairs:
        base = p.get("baseToken", {})
        ca = base.get("address")
        if not ca or ca in seen_tokens:
            continue

        liq = float((p.get("liquidity") or {}).get("usd") or 0)
        vol_24h = float((p.get("volume") or {}).get("h24") or 0)
        fdv = float(p.get("fdv") or 0)
        txns_1h = (p.get("txns") or {}).get("h1") or {}
        buys_1h = int(txns_1h.get("buys") or 0)
        sells_1h = int(txns_1h.get("sells") or 0)
        total_1h = buys_1h + sells_1h
        price_change_1h = float((p.get("priceChange") or {}).get("h1") or 0)

        vol_liq_ratio = (vol_24h / liq) if liq > 0 else 0
        buy_pct = (buys_1h / total_1h * 100) if total_1h > 0 else 0

        # Tuned filters for slower market conditions (target: 3-5 setups/day)
        if (
            liq >= 12000
            and vol_liq_ratio >= 4.0
            and 60000 <= fdv <= 2000000
            and total_1h >= 40
            and (buy_pct >= 55.0 or (-25.0 <= price_change_1h <= -5.0))
        ):
            seen_tokens.add(ca)
            candidates.append({
                "name": base.get("name", "Unknown"),
                "symbol": base.get("symbol", "???"),
                "ca": ca,
                "price": p.get("priceUsd", "0"),
                "liquidity": round(liq, 2),
                "volume_24h": round(vol_24h, 2),
                "vol_liq_ratio": round(vol_liq_ratio, 2),
                "fdv": round(fdv, 2),
                "buys_1h": buys_1h,
                "sells_1h": sells_1h,
                "buy_pct_1h": round(buy_pct, 1),
                "price_change_1h": price_change_1h,
            })

    return candidates[:8]

def analyze_with_gemini(candidates):
    client = genai.Client(api_key=GEMINI_API_KEY)
    prompt = f"""You are an institutional Solana DEX & Smart Money Concepts (SMC) analyst. Analyze these filtered Solana token metrics and select ONLY the top 1 to 2 tokens with the cleanest intraday SMC potential while rejecting obvious distribution traps or dead order books.

QUALIFICATION RULES:
1. Liquidity >= $12,000, Vol/Liq >= 4.0x, FDV between $60k and $2M.
2. Either strong 1h buy momentum (>= 55% buys) OR a controlled -5% to -25% 1h pullback on strong 24h volume (potential liquidity sweep into a 15m/1H Order Block or Fair Value Gap).
3. Reject extreme single-candle dumps or suspiciously low tx counts vs volume.

If NO tokens qualify cleanly, reply with the exact word: NONE

Otherwise, output ONLY this exact Telegram format (use single *asterisks* for bolding, never double **):

1. *[Token Name]*
   - *Symbol:* [SYMBOL]
   - *Contract Address:* `[CA]`
   - *Price:* $[Price]
   - *Liquidity:* $[Liquidity]
   - *24h Volume:* $[24h Volume] (Vol/Liq: [Ratio]x)
   - *FDV:* $[FDV]
   - *1h Buy/Sell Ratio:* [Buy %]% buys ([Buys] buys / [Sells] sells)
   - *SMC & Risk Note:* [1 concise, unvarnished sentence identifying whether momentum is expanding or pulling back into a potential 15m/1H OB/FVG zone, plus the main liquidity/wallet risk.]

End with:
_Quick Check: Verify RugCheck safety + confirm 15m/1H liquidity sweep and CHoCH/BOS into OB/FVG before entry._

CANDIDATES:
{candidates}
"""
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )
    return (response.text or "").strip()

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
    print(f"Fetched {len(candidates)} candidate tokens passing on-chain thresholds.", flush=True)
    if not candidates:
        return

    alert = analyze_with_gemini(candidates)
    print(f"Gemini output: {alert[:120]}...", flush=True)
    if alert and alert.upper() != "NONE":
        send_telegram(alert)
        print("Telegram alert sent!", flush=True)

if __name__ == "__main__":
    main()
      
