def detect_user_address_column(df_columns: list) -> str:
    roles = [
        "user", "sender", "borrower", "lender", "from", 
        "account", "owner", "buyer", "supplier", "maker"
    ]
    for role in roles:
        for col in df_columns:
            if role in col.lower():  # case-insensitive check
                return col  # return original, exact column name
    return None

