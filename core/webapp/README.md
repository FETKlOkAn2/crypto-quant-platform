# WebApp Backend API

Production-ready Flask + SocketIO backend for the cryptocurrency trading platform. Provides REST APIs for authentication, backtesting, risk management, and live trading, plus real-time WebSocket updates.

## Features

- **Authentication**: AWS Cognito integration with proxy endpoints for login/signup/password reset
- **Backtesting**: Run strategy backtests with historical data, save results, and retrieve history
- **Risk Management**: Configure and validate risk settings (risk percent, max drawdown, open trades)
- **Live Trading**: Start/stop live trading bots with real-time status updates
- **WebSockets**: Real-time log updates, trading status, and graph requests via SocketIO
- **CORS**: Configured for production (Amplify) and local development

## Quick Start

### Prerequisites

- Python 3.10+
- Virtual environment (recommended)
- Required environment variables (see `.env.example` below)

### Installation

```bash
# From the backend root directory
cd core/webapp

# Install dependencies (if not already done from root)
pip install -r ../../requirements.txt
```

### Environment Variables

Create a `.env` file in the backend root directory with these variables:

```bash
# Application
SECRET_KEY=your-super-secret-key-here-change-in-production

# AWS Cognito Authentication
COGNITO_APP_CLIENT_ID=your-cognito-client-id
COGNITO_APP_CLIENT_SECRET=your-cognito-client-secret
COGNITO_USER_POOL_ID=eu-north-1_oh72FkuWi
AWS_REGION=eu-north-1

# Database
DATABASE_PATH=/path/to/your/database/directory

# Optional: Trading & Backtest defaults
TRADING_DEFAULT_SIZING=1000
BACKTEST_DEFAULT_DAYS=30

# Database connection (only when using PostgreSQL)
DB_USER=your_db_user
DB_PASSWORD=your_db_password
DB_HOST=your_db_host
DB_PORT=1433
```

### Running Locally (Development)

**HTTP (no SSL):**
```bash
python -m core.webapp.app
```

**HTTPS (with SSL certificates):**
```bash
python -m core.webapp.app --certfile /path/to/cert.pem --keyfile /path/to/key.pem
```

The server will start on `http://0.0.0.0:5000` (or `https://0.0.0.0:5000` with SSL).

### Running in Production

See [Docker Deployment](#docker-deployment) below or use the Dockerfile in the root directory.

## API Endpoints

### Authentication (`/api`)

- `POST /api/proxy/login` - Login with username/password
- `POST /api/proxy/signup` - Register new user
- `POST /api/proxy/confirm-signup` - Confirm signup with verification code
- `POST /api/proxy/forgot-password` - Initiate password reset
- `POST /api/proxy/confirm-forgot-password` - Confirm password reset

### Backtesting (`/api`)

- `POST /api/backtest` - Run a backtest (requires auth)
  ```json
  {
    "symbol": "BTC-USD",
    "granularity": "ONE_HOUR",
    "strategy_obj": "RSI_ADX",
    "num_days": 30,
    "sizing": true,
    "best_params": {}
  }
  ```
- `GET /api/backtests` - Get backtest history (requires auth)
- `GET /api/backtest/health` - Health check (no auth)

### Risk Management (`/api`)

- `GET /api/risk` - Get user's risk settings (requires auth)
- `POST /api/risk` - Update risk settings (requires auth)
  ```json
  {
    "risk_percent": 0.02,
    "max_drawdown": 0.15,
    "max_open_trades": 3
  }
  ```
- `GET /api/risk/presets` - Get risk profile presets (requires auth)
- `POST /api/risk/validate` - Validate risk settings without saving (requires auth)
- `GET /api/risk/health` - Health check (no auth)

### Trading (`/api`)

- `POST /api/trading/start_trading` - Start live trading
- `POST /api/trading/stop_trading` - Stop live trading
- `GET /api/live_status` - Get current trading status

## WebSocket Events

Connect to the SocketIO server and use these events:

**Client → Server:**
- `connect` - Connect with authentication token
- `heartbeat` - Send heartbeat to keep connection alive
- `get_trading_status` - Request current trading status
- `request_graph` - Request graph for a symbol
  ```json
  {
    "symbol": "BTC-USD",
    "resamplingFactor": "15m"
  }
  ```
- `change_resampling` - Change resampling factor
  ```json
  {
    "factor": "30m"
  }
  ```

**Server → Client:**
- `connection_error` - Connection/re-authentication error
- `log_update` - Log message updates
  ```json
  {
    "message": "Live trading started",
    "type": "success",
    "timestamp": "2024-01-01T12:00:00"
  }
  ```
- `trading_status` - Trading status update
  ```json
  {
    "status": "active"
  }
  ```
- `graph_update` - Graph data update
  ```json
  {
    "symbol": "BTC-USD",
    "graph": "base64-encoded-png-image"
  }
  ```
- `heartbeat_ack` - Heartbeat acknowledgment

## Authentication

All protected endpoints require a Bearer token in the Authorization header:

```http
Authorization: Bearer <token>
```

The app supports two token types:
1. **AWS Cognito ID Token** (primary) - RS256 signed, verified with Cognito public keys
2. **Custom JWT** (fallback) - HS256 signed with SECRET_KEY for backward compatibility

For WebSocket connections, pass the token as:
- Query parameter: `?token=<token>`
- Or in auth object: `{ auth: { token: '<token>' } }`

## Architecture

```
core/webapp/
├── app.py                 # Flask app factory, SocketIO setup, CORS config
├── config.py             # Configuration class
├── api/                  # REST API blueprints
│   ├── auth.py          # Cognito authentication endpoints
│   ├── backtest_bp.py   # Backtesting endpoints
│   ├── risk_bp.py       # Risk management endpoints
│   ├── trading_bp.py    # Trading control endpoints
│   └── _keys_and_token.py # JWT/Cognito token verification
├── services/            # Business logic layer
│   ├── auth_service.py  # (Currently empty, extensible)
│   ├── backtest_service.py # Strategy mapping & backtest execution
│   └── trading_service.py  # Live trader instance management
└── websockets/          # WebSocket handlers
    ├── handlers.py      # SocketIO event handlers
    └── lambda.py        # AWS Lambda WebSocket handler (alternative)
```

## Docker Deployment

### Using Dockerfile (from root)

```bash
# Build the image
docker build -t crypto-trader-api .

# Run with environment variables
docker run -d \
  -p 5000:5000 \
  -e SECRET_KEY=your-secret-key \
  -e COGNITO_APP_CLIENT_ID=your-client-id \
  -e COGNITO_APP_CLIENT_SECRET=your-client-secret \
  -e DATABASE_PATH=/app/database \
  -v /path/to/local/database:/app/database \
  crypto-trader-api
```

### Using Docker Compose (Recommended)

See `docker-compose.yml` in the root directory for a complete setup with:
- Webapp container
- Database volume mounting
- Environment variable management
- Health checks

## Health Checks

Test the API health:

```bash
# Backtest API
curl http://localhost:5000/api/backtest/health

# Risk API
curl http://localhost:5000/api/risk/health
```

## Troubleshooting

### "Authentication failed" errors
- Check that `SECRET_KEY` is set and consistent across restarts
- Verify Cognito credentials are correct in `.env`
- Ensure tokens are being sent correctly in Authorization header

### "Database function not available" errors
- Verify `database_interaction` module has required functions
- Check database connection settings
- Ensure `DATABASE_PATH` points to valid directory

### WebSocket connection failures
- Check CORS origins include your frontend URL
- Verify token is passed correctly in connection request
- Check SocketIO logs in server console

### "No data found" in backtests
- Run `python -m core.coinbase_wrapper` to fetch historical data
- Verify `DATABASE_PATH` points to directory containing data files
- Check that requested symbol/granularity exists in database

## Development Notes

- The app uses `gevent` for async SocketIO support
- All API endpoints use structured logging
- Error handling includes detailed logging and user-friendly error messages
- CORS is configured for both production (Amplify) and local development ports

## Security Considerations

1. **SECRET_KEY**: Must be set in production. Use a strong random string.
2. **Cognito Secrets**: Never commit `.env` file. Use secrets management in production.
3. **CORS**: Update `allowed_origins` in `app.py` for your production frontend URL.
4. **SSL**: Use HTTPS in production. The Dockerfile includes self-signed certs for testing only.

## Next Steps

- Set up production environment variables
- Configure your frontend to connect to this API
- Test all endpoints with authentication
- Deploy using Docker or your preferred hosting platform

