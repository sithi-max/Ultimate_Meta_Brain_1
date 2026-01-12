import os

# Set these in PowerShell before running:
# $env:MT5_LOGIN="123456"
# $env:MT5_PASSWORD="yourpass"
# $env:MT5_SERVER="YourBroker-Server"

def get_mt5_config():
    login = os.getenv("MT5_LOGIN", "").strip()
    password = os.getenv("MT5_PASSWORD", "").strip()
    server = os.getenv("MT5_SERVER", "").strip()

    if not login or not password or not server:
        raise RuntimeError(
            "Missing MT5 credentials. Set MT5_LOGIN, MT5_PASSWORD, MT5_SERVER environment variables."
        )

    return int(login), password, server
