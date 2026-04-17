# Database configuration
DB_PATH = "../defi_protocols.db"

# Feature configuration
BASE_FEATURES = [
    'tx_count', 'tx_frequency', 'active_days',
    'gas_price_mean', 'gas_price_std',
    'value_sum', 'value_mean', 'value_std',
    'failed_tx_ratio', 'dust_tx_count'
]

# Add other feature group configurations as needed