import duckdb
from pathlib import Path 
from typing import Dict, List, Union
import pandas as pd 

class DuckDBConnector:
        def __init__(self, db_path: str = "../defi_protocols.db"):
                self.db_path = Path(db_path)
                self.conn = duckdb.connect(str(self.db_path))

        

        def get_all_protocols(self) -> List[str]:
            """More robust protocol table discovery"""
            try:
                # Try multiple methods to find protocol tables
                methods = [
                    ("information_schema", "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"),
                    ("pragma", "PRAGMA show_tables"),
                    ("sqlite_master", "SELECT name FROM sqlite_master WHERE type='table'"),
                    ("duckdb_tables", "SELECT table_name FROM duckdb_tables()")
                ]

                tables = []
                for method_name, query in methods:
                    try:
                        result = self.conn.execute(query).fetchdf()
                        if not result.empty:
                            col_name = result.columns[0]
                            tables.extend(result[col_name].tolist())
                            self.logger.debug(f"Found {len(result)} tables via {method_name}")
                    except Exception as e:
                        self.logger.debug(f"Table discovery method {method_name} failed: {e}")
                        continue
                    
                # Filter for protocol tables and remove duplicates
                protocol_tables = list({t for t in tables if t.startswith('proto_')})
                return [t.replace('proto_', '') for t in protocol_tables]

            except Exception as e:
                self.logger.error(f"Error discovering tables: {e}")
                return []

        def execute_query(self, query: str) -> pd.DataFrame:
            """Execute query with better error handling"""
            try:
                return self.conn.execute(query).fetchdf()
            except Exception as e:
                self.logger.error(f"Query failed: {query}\nError: {e}")
                raise
            def get_protocol_data(self, protocol_name: str, limit: int = None) -> pd.DataFrame:
                    '''Get transaction data for a specific protocol'''
                    query = f'SELECT * FROM proto_{protocol_name.lower()}'
                    if limit:
                            query += f' LIMIT {limit}'
                    return self.execute_query(query)


        # In your DuckDBConnector class, modify get_all_protocols:
        def get_all_protocols(self) -> List[str]:
                """More robust table discovery"""
                try:
                        # Method 1
                        tables = self.execute_query("SELECT table_name FROM information_schema.tables")
                        # Method 2 if empty
                        if tables.empty:
                                tables = self.execute_query("PRAGMA show_tables")
                        # Method 3 as last resort
                        if tables.empty:
                                tables = self.execute_query("SELECT name FROM sqlite_master WHERE type='table'")
        
                        return [t.replace('proto_', '') for t in tables['table_name'].tolist() 
                                if t.startswith('proto_')]
                except Exception as e:
                        print(f"Error discovering tables: {e}")
                        return []
                
        def close(self):
                """Close the database connection"""
                self.conn.close()

        def __enter__(self):
                return self

        def __exit__(self, exc_type, exc_val, exc_tb):
                self.close()