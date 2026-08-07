import core.db_manipulation as database_interaction
from core.config.constants import COINBASE_SYMBOLS, KRAKEN_SYMBOLS, ROBIN_SYMBOLS
from core.wrappers.coinbase_wrapper import Coinbase_Wrapper


class Scanner():
    def __init__(self, client, socketio=None):
        self.client = client
        self.granularity = self.client.granularity
        
        self.socketio = socketio  # Store socketio
        self.coinbase = Coinbase_Wrapper(socketio=self.socketio)

        self.products = self.client.all_products
        self.df_manager = None
        self.coinbase_crypto = COINBASE_SYMBOLS
        self.robinhood_crypto = ROBIN_SYMBOLS
        self.kraken_crypto = KRAKEN_SYMBOLS


    def assign_attribute(self, df_manager):
        self.df_manager = df_manager

    def populate_manager(self, granularity, days_ago=None):
        """currently only using robinhood symbols"""

        print('Populating DF Manager')
        for symbol in self.coinbase_crypto:
            dict_df = database_interaction.get_historical_from_db(symbol, days_ago=days_ago)
            self.df_manager.add_to_manager(dict_df)
            
            

    def filter_products(self, symbol=None):
        print('Starting filter')    
        self.products_to_trade = symbol
        self.df_manager.products_to_trade = symbol
        if symbol is None:
            self.products_to_trade = self.kraken_crypto
            self.df_manager.products_to_trade = self.kraken_crypto
        """iterate over all available symbols and only go with volume that is above the average"""
        """iterate overal all availabel symbols and filter by only market cap greater than a value"""
