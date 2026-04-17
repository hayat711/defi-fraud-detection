# main.py
from data.db_connector import DuckDBConnector
from features.base_features import TransactionalFeatures
import logging
import numpy as np
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)
    

def generate_features_for_address(address: str, db_path: str = "defi_protocols.db"):
    with DuckDBConnector(db_path) as db:
        logger.info(f"\n{'='*50}\nProcessing address: {address}\n{'='*50}")
        
        # First verify we can access tables
        protocols = db.get_all_protocols()
        logger.info(f"Discovered protocols: {protocols}")
        
        if not protocols:
            logger.error("No protocol tables found in database!")
            return None
        
        features = {}
        found_in_protocols = []
        
        for protocol in protocols:
            table_name = f"proto_{protocol}"
            logger.info(f"Checking {table_name} for address {address}...")
            
            try:
                # Verify table exists and get schema
                schema = db.execute_query(f"DESCRIBE {table_name}")
                logger.debug(f"Schema for {table_name}:\n{schema}")
                
                # Find potential address columns
                address_cols = [
                    col for col in schema['column_name']
                    if any(kw in col.lower() for kw in [
                        'address', 'from', 'to', 'user', 
                        'account', 'sender', 'receiver',
                        'borrower', 'lender', 'owner'
                    ])
                ]
                
                if not address_cols:
                    logger.warning(f"No address columns found in {table_name}")
                    continue
                
                # Build and execute query
                conditions = " OR ".join([f"LOWER({col}) = LOWER('{address}')" for col in address_cols])
                query = f"""
                SELECT * FROM {table_name} 
                WHERE {conditions}
                LIMIT 1000
                """
                logger.debug(f"Executing query:\n{query}")
                
                data = db.execute_query(query)
                if not data.empty:
                    logger.info(f"Found {len(data)} transactions in {table_name}")
                    protocol_features = TransactionalFeatures.calculate_all_features(data, address)
                    features[protocol] = protocol_features
                    found_in_protocols.append(protocol)
                else:
                    logger.debug(f"No matching transactions found in {table_name}")
                    
            except Exception as e:
                logger.error(f"Error processing {table_name}: {e}")
                continue
        
        if not features:
            logger.warning(f"No transactions found for {address} in any protocol")
            return None
        
        # Add metadata
        features['_meta'] = {
            'address': address,
            'protocols_found': found_in_protocols,
            'total_transactions': sum(f.get('tx_count', 0) for f in features.values())
        }
        return features

if __name__ == "__main__":
    test_addresses = [
        "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2",  # WETH
        "0xd9e1ce17f2641f24ae83637ab66a2cca9c378b9f",
        "0xd9e1ce17f2641f24ae83637ab66a2cca9c378b9f",  # SushiSwap Router
        "0xf164fc0ec4e93095b804a4795bbe1e041497b92a"   # Uniswap Router
    ]
    
    for address in test_addresses:
        features = generate_features_for_address(address)
        if features:
            print("\nExtracted Features:")
            print(json.dumps(features, indent=2, cls=NpEncoder))