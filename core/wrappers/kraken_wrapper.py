import base64
import datetime as dt
import hashlib
import hmac
import logging
import os
import pickle as _pickle_module
import sys
import time
import urllib.parse
import uuid
from datetime import datetime

import pandas as pd
import requests
from dotenv import load_dotenv

logger = logging.getLogger(__name__)


def _pickle_response(name, data, directory='database'):
    """Save an API response to a pickle file for debugging/auditing."""
    try:
        os.makedirs(directory, exist_ok=True)
        filepath = os.path.join(directory, f'{name}.pkl')
        with open(filepath, 'wb') as f:
            _pickle_module.dump(data, f)
        logger.debug("Pickled response to %s", filepath)
    except Exception as e:
        logger.warning("Failed to pickle response '%s': %s", name, e)


class Kraken():

    def __init__(self, granularity: str=None):
        load_dotenv()
        self.api_key = os.getenv('API_KEY_KRAKEN') #API_ENV_KEY | KRAKEN
        self.api_secret = os.getenv('API_PRIVATE_KEY_KRAKEN') #API_SECRET_ENV_KEY | KRAKEN
        self.base_url = 'https://api.kraken.com'
        self.future_base_url = 'https://futures.kraken.com'
        self.headers = {
            'Content-Type': 'application/json',
            'Accept': 'application/json',
            'API-Key': self.api_key,
            'API-Sign': self.api_secret
        }

        self.headers_futures = {
            'Content-Type': 'application/json',
            'Accept': 'application/json',
            'APIKey': self.api_key,
            'Authent': self.api_key
        }

        self.granularity_map = {
            "ONE_MINUTE": 1,
            "FIVE_MINUTE": 5,
            "FIFTEEN_MINUTE": 15,
            "THIRTY_MINUTE": 30,
            "ONE_HOUR": 60,
            "FOUR_HOUR": 240,
            "ONE_DAY": 1440,
            "ONE_WEEK": 10080,
            "FIFTEEN_DAYS": 21600
        }
        if granularity == None:
            self.granularity = 'ONE_MINUTE'
        else:
            self.granularity = granularity
        if self.granularity not in self.granularity_map.keys():
            print(f'granularity must be one of the following: {[k for k in self.granularity_map.keys()]}')
            sys.exit()

        self.all_products = self.get_tradable_asset_pairs()
        self.time_to_wait = self.granularity_map[self.granularity] * 60
        self.nonce_counter = 1

    def get_nonce(self):
        if self.nonce_counter > 14:
            self.nonce_counter = 1
        base_nonce = int(time.time() * 10000)
        nonce = base_nonce + self.nonce_counter
        self.nonce_counter += 1
        return str(nonce)

    def get_kraken_signature(self, urlpath, data, secret):
        if 'public' in urlpath:
            self.headers = {
                'Content-Type': 'application/json',
                'Accept': 'application/json',
                'API-Key': self.api_key,
                'API-Sign': self.api_secret
            }
            return
        postdata = urllib.parse.urlencode(data)
        encoded = (str(data['nonce']) + postdata).encode('utf-8')
        message = urlpath.encode('utf-8') + hashlib.sha256(encoded).digest()
        mac = hmac.new(base64.b64decode(secret), message, hashlib.sha512)
        sigdigest = base64.b64encode(mac.digest())

        self.headers['API-Sign'] = sigdigest.decode()

        if 'private' in urlpath:
            self.headers['Content-Type'] = 'application/x-www-form-urlencoded; charset=utf-8'
        return #sigdigest.decode()

    def get_extended_balance(self, symbol):
        """gets how much volume we have bought for the symbol passed"""
        symbol_map = {'XXBTZUSD':'XXBT',
                      'XETHZUSD': 'XETH',
                      'XDGUSD': 'XXDG',
                      'SHIBUSD': 'SHIB',
                      'AVAXUSD': 'AVAX',
                      'BCHUSD': 'BCH',
                      'LINKUSD': 'LINK',
                      'UNIUSD': 'UNI',
                      'XLTCZUSD': 'XLTC',
                      'XXLMZUSD': 'XXLM',
                      'XETCZUSD': 'XETC',
                      'AAVEUSD': 'AAVE',
                      'XTZUSD': 'XTZ',
                      'COMPUSD': 'COMP'}
        url_path = '/0/private/BalanceEx'
        url = self.base_url + url_path
        nonce = self.get_nonce()
        data = {'nonce': nonce}

        self.get_kraken_signature(urlpath=url_path,data=data, secret=self.api_secret)

        response = requests.request("POST", url, headers=self.headers, data=data)

        data = response.json()
        all_held_data = data.get('result',{})

        symbol = symbol_map.get(symbol)
        if not symbol:
            raise ValueError(f"Symbol {symbol} not recognized in symbol_map")
        
        current_balance = 0.0
        
        for pair, amount in all_held_data.items():
            if symbol == pair:
                current_balance = amount['balance']
                break
        return current_balance



    def get_historical_data(self,pair: str, days_ago=None):
        """days_ago using kraken for some reason only gets 1 days worth datat"""
        if days_ago is not None:
            now = dt.datetime.now()
            since = now - dt.timedelta(days=days_ago)
            since = int(since.timestamp())
        else:
            since = days_ago

        function_url = self.base_url + '/0/public/OHLC?'
            
        parameters = '&'.join([f'pair={pair}' if pair else '',
                            f'interval={self.granularity_map[self.granularity]}' if self.granularity else '',
                            f'since={since}' if since else '']).strip('&')
        
        url = function_url + parameters
        
        payload = {}
        response = requests.request("GET", url, headers=self.headers, data=payload)

        data = response.json()
        error = data.get("error",[])
        result = data.get('result',{})
        symbol = list(result.keys())[0]
        symbol_data = result[symbol]


        df = pd.DataFrame(symbol_data, columns=["date", "open", "high", "low", "close", "vwap", "volume", "count"])
        df['date'] = pd.to_datetime(df['date'], unit='s')
        df.set_index('date', inplace=True)
        dict_df = {symbol: df}
        return dict_df


    def get_tradable_asset_pairs(self):
        url = self.base_url + '/0/public/AssetPairs'
        payload = {}

        response = requests.request("GET", url, headers=self.headers, data=payload)

        data = response.json()
        result = data.get('result', {})
        self.symbols_to_trade = list(result.keys())
        self._asset_pair_info = result  # cache full response for ordermin etc.
        return self.symbols_to_trade

    def get_minimum_order_size(self, symbol):
        """Return the exchange-mandated minimum order size for *symbol*.

        Reads the ``ordermin`` field from the cached AssetPairs response.
        Falls back to 0 if the field is missing or the symbol is unknown.
        """
        if not hasattr(self, '_asset_pair_info') or not self._asset_pair_info:
            self.get_tradable_asset_pairs()
        pair_info = self._asset_pair_info.get(symbol, {})
        return float(pair_info.get('ordermin', 0))
    
    def get_account_balance(self):
        """Gets ZUSD cash balance from Kraken. For total portfolio value use get_trade_balance()."""
        urlpath = '/0/private/Balance'
        url = self.base_url + urlpath
        nonce = self.get_nonce()
        data = {'nonce': nonce}

        # Compute signature
        self.get_kraken_signature(urlpath, data, self.api_secret)
        response = requests.post(url, headers=self.headers, data=data)

        response_data = response.json()
        if response_data.get('error'):
            print(f"Error: {response_data['error']}")
            # Return 0.0 instead of None so callers can safely do arithmetic
            return 0.0

        balance = response_data.get('result', {})
        zusd_balance = balance.get('ZUSD', '0')
        return float(zusd_balance)

    def get_trade_balance(self):
        """note this can also get unrealized profit/loss"""
        urlpath = '/0/private/TradeBalance'
        url = self.base_url + urlpath
        nonce = self.get_nonce()

        data = {'nonce': nonce,
                'asset': 'ZUSD'}

        self.get_kraken_signature(urlpath, data, self.api_secret)

        response = requests.request("POST", url, headers=self.headers, data=data)
        response_data = response.json()
        print(response_data)

        return float(response_data['result']['eb'])

    def any_open_orders(self, pickle=False):
        try:
            urlpath = '/0/private/OpenOrders'
            url = self.base_url + urlpath
            nonce = self.get_nonce()

            data = {'nonce': nonce,
                    'trades': True}

            self.get_kraken_signature(urlpath, data, self.api_secret)

            response = requests.request("POST", url, headers=self.headers, data=data)
            response_data = response.json()
            if pickle:
                _pickle_response('open_orders', response_data)
            open_data = response_data['result']['open']

            #returns False if theres no open orders
            if response_data['result']['open']=={}:
                return False
            else:
                #returns True if there are open orders
                return True
        except Exception as e:
            print("Error occured in any_open_oders()")
            return False
        
        # print(response_data['result']['open']=={})
        # print('-------------------------------------------------------------------')
        # for id in open_data:
        #     print(open_data)
        #     print('------------------------------------')
        #     print(open_data[id])
        #     print('---------------------')
        #     print(open_data[id]['descr'])
        #     print('*************************')
        # #print(f'Open Orders: {response.text}')


    def get_open_postions(self):
        urlpath = '/0/private/OpenPositions'
        url = self.base_url + urlpath
        nonce = self.get_nonce()

        data = {'nonce': nonce,
                'trades': True,
                'txid': 'string',
                'docalcs': False,
                'consolidation': 'market'
            }
        
        self.get_kraken_signature(urlpath=urlpath, data=data, secret=self.api_secret)
        response = requests.request("POST", url, headers=self.headers, data=data)
        print(response.text)

    def add_order(self, type_of_order, symbol, volume, price, pickle=False):
        if type_of_order not in ['buy', 'sell']:
            print('needs to be "buy" or "sell"')
        url_path = '/0/private/AddOrder'
        url = self.base_url + url_path
        nonce = self.get_nonce()

        txid = str(uuid.uuid4())
        time_date =  datetime.now().strftime('%D %H:%M:%S')

        data = {"nonce": nonce,
                'ordertype': 'limit',
                'type': type_of_order,
                'volume': volume,
                'pair': symbol,
                'price': price,
                'cl_ord_id' : txid}

        store_data = {
            'volume' : volume,
            'Amount' : price,
            'txid' : txid,
            'symbol' : symbol,
            'date_time' : time_date
        }
        self.get_kraken_signature(urlpath=url_path, data=data, secret=self.api_secret)

        response = requests.request("POST",url, headers=self.headers, data=data)
        response_data = response.json()

        if pickle:
            try:
                _pickle_response(f'order_{symbol}_{type_of_order}', response_data)
            except Exception as e:
                print(f"Warning: Could not pickle order response: {e}")

        return response_data

    def add_order_futures(self, process_before:str, order_type:str, symbol, type_of_order:str, limit_price:int, stop_price:int):

        if order_type not in ['lmt', 'post', 'ioc', 'mkt', 'stp', 'take_profit', 'trailing_stop']:
            print('Order type needs to be "lmt", "post", "ioc", "mkt", "stp", "take_profit", "trailing_stop"')
            return
        
        if type_of_order not in ['buy', 'sell']:
            print('needs to be "buy" or "sell"')
            return
        
        url_path = '/derivatives/api/v3/sendorder'
        url = self.base_url + url_path
        nonce = self.get_nonce()


        data = {
            "ProcessBefore": process_before, #"2023-11-08 19:56:35.441899+00:00",
            "orderType": order_type,
            "symbol": symbol,
            "side": type_of_order,
            "size": 0,
            "limitPrice": limit_price,
            "stopPrice": stop_price,
            "cliOrdId": nonce,
            "triggerSignal": "mark",
            "reduceOnly": True,
            "trailingStopMaxDeviation": 0,
            "trailingStopDeviationUnit": "PERCENT",
            "limitPriceOffsetValue": 0,
            "limitPriceOffsetUnit": "QUOTE_CURRENCY"
            }

        response = requests.request("POST",url, headers=self.headers_futures, data=data)
        response_data = response.json()

        return response_data

    def set_leverage(self, symbol:str, laverage:int):

        url_path = '/derivatives/api/v3/leveragepreferences'
        url = self.base_url + url_path

        data ={
            "symbol": symbol,
            "leverage": laverage
        }

        response = requests.request("POST",url, headers=self.headers_futures, data=data)
        response_data = response.json()

        return response_data
    def get_leverage(self):

        url_path = '/derivatives/api/v3/leveragepreferences'
        url = self.base_url + url_path

        data ={}

        response = requests.request("GET",url, headers=self.headers_futures, data=data)
        response_data = response.json()

        return response_data

    def edit_order(self, order_id, symbol, volume, price, *, side=None, pickle=False):
        try:
            url_path = '/0/private/EditOrder'
            url = self.base_url + url_path 
            data = {
                'nonce': self.get_nonce(),
                'pair': symbol,
                'txid': order_id,
                'volume': volume,
                'price':price
            }

            self.get_kraken_signature(
                urlpath = url_path,
                data = data,
                secret=self.api_secret)
            
            response = requests.request("POST",url=url, headers=self.headers, data=data)
            response_data = response.json()


            if pickle:
                _pickle_response(f'updated_order_{symbol}', response_data)
            logger.info("Kraken amended order %s", order_id)
            # Must return. Callers read txid from this to re-register the
            # order with the risk handler; returning None silently drops the
            # order from stop-loss enforcement.
            return response_data
        except Exception as exc:
            logger.error("Kraken edit_order failed for %s: %s", order_id, exc)
            return {"error": [f"edit_order failed: {exc}"], "result": {}}

    def get_closed_orders(self):
        urlpath = '/0/private/ClosedOrders'
        url = self.base_url + urlpath
        nonce = self.get_nonce()
        data = {'nonce': nonce,
                'trades': True}
        
        self.get_kraken_signature(urlpath, data, self.api_secret)
        response = requests.request("POST", url, headers=self.headers, data=data)
        print(response.text)

    def get_trade_volume(self):
            url_path = '/0/private/TradeVolume'
            url = self.base_url + url_path
            nonce = self.get_nonce()
            data = {'nonce': nonce,
                    'pair': "BTC/USD"
                }
            
            self.get_kraken_signature(url_path, data, self.api_secret)
            response = requests.request("POST", url, headers=self.headers, data=data)

            print(f'Volume: {response.text}')

    def get_order_book(self, symbol):
        url_path = '/0/public/Depth'
        query = f'?pair={symbol}'
        url_path += query
        url = self.base_url + url_path
        #nonce = self.get_nonce()
        data = {}

        self.get_kraken_signature(urlpath=url_path, data=data, secret=self.api_secret)

        response = requests.request('GET', url=url, headers=self.headers, data=data)
        print(response.text)

    def get_recent_spreads(self, symbol, type_of_order):
        url_path = '/0/public/Spread'
        queary = f'?pair={symbol}'
        url_path += queary
        url = self.base_url + url_path
        data = {}

        self.get_kraken_signature(url_path, data, self.api_secret)
        response = requests.request(
            "GET",
            url= url,
            headers = self.headers,
            data = data)
        data = response.json()
        key = list(data['result'].keys())[0]
        current_spread = data['result'][key][-1]
        if type_of_order == 'sell':
            new_price = current_spread[1]
        elif type_of_order == 'buy':
            new_price = current_spread[2]
        return new_price



# testing_kraken = Kraken()
# testing_kraken.get_trade_balance("ZUSD")
# testing_kraken.get_account_balance()
# testing_kraken.get_open_orders()
# testing_kraken.get_open_postions()