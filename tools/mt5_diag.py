import MetaTrader5 as mt5
from config.mt5 import get_mt5_config

def main():
    login, password, server = get_mt5_config()
    assert mt5.initialize(), mt5.last_error()
    assert mt5.login(int(login), password, server), mt5.last_error()

    symbols = ["USDCHF", "USDJPY", "EURUSD"]
    for s in symbols:
        info = mt5.symbol_info(s)
        if info is None:
            print(s, "symbol_info=None", mt5.last_error())
            continue
        print("\n", s)
        print(" visible:", info.visible)
        print(" trade_mode:", info.trade_mode)
        print(" filling_mode:", getattr(info, "filling_mode", None))
        print(" filling_modes (bitmask):", getattr(info, "filling_modes", None))
        print(" trade_stops_level:", getattr(info, "trade_stops_level", None))
        print(" digits:", info.digits)

if __name__ == "__main__":
    main()
