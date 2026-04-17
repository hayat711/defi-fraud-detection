
import duckdb
import pandas as pd

def inspect_database(db_path="defi_protocols.db"):
    conn = duckdb.connect(db_path)
    
    # 1. List ALL database objects (more comprehensive than just tables)
    print("\n=== Database Contents ===")
    print(conn.execute("SELECT * FROM duckdb_tables()").fetchdf())
    
    # 2. Alternative way to list tables
    print("\n=== All Tables ===")
    print(conn.execute("PRAGMA show_tables").fetchdf())


    tables = conn.execute("SHOW TABLES").fetchall()
    for name in tables:
                print(name[0])
    

    # 3. Check if specific tables exist
    test_tables = ['proto_uniswap', 'proto_aave', 'proto_cream']
    for table in test_tables:
        exists = conn.execute(f"""
            SELECT EXISTS (
                SELECT 1 
                FROM information_schema.tables 
                WHERE table_name = '{table.lower()}'
            )
        """).fetchone()[0]
        print(f"Table {table} exists: {exists}")
        
        if exists:
            print(f"\nColumns in {table}:")
            print(conn.execute(f"DESCRIBE {table}").fetchdf())
            print("\nSample data:")
            print(conn.execute(f"SELECT * FROM {table} LIMIT 2").fetchdf())
    
    conn.close()

if __name__ == "__main__":
    inspect_database()