-- ============================================
-- CORE TABLES
-- ============================================


-- Stock universe (NASDAQ stocks we track)
CREATE TABLE IF NOT EXISTS stocks (
    id SERIAL PRIMARY KEY,
    symbol VARCHAR(10) UNIQUE NOT NULL,
    company_name VARCHAR(255),
    sector VARCHAR(100),
    industry VARCHAR(100),
    market_cap BIGINT,
    is_active BOOLEAN DEFAULT TRUE,
    added_date DATE DEFAULT CURRENT_DATE,
    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_stocks_symbol ON stocks(symbol);
CREATE INDEX idx_stocks_active ON stocks(is_active);


-- Daily OHLCV data
CREATE TABLE IF NOT EXISTS daily_prices (
    id SERIAL PRIMARY KEY,
    stock_id INTEGER REFERENCES stocks(id) ON DELETE CASCADE,
    date DATE NOT NULL,
    open NUMERIC(12,4),
    high NUMERIC(12,4),
    low NUMERIC(12,4),
    close NUMERIC(12,4),
    volume BIGINT,
    adjusted_close NUMERIC(12,4),
    UNIQUE(stock_id, date)
);

CREATE INDEX idx_daily_prices_stock_date ON daily_prices(stock_id, date DESC);
CREATE INDEX idx_daily_prices_date ON daily_prices(date);


-- Precomputed daily metrics (saves query time)
CREATE TABLE IF NOT EXISTS daily_metrics (
    id SERIAL PRIMARY KEY,
    stock_id INTEGER REFERENCES stocks(id) ON DELETE CASCADE,
    date DATE NOT NULL,
    
    -- ==================== MOVING AVERAGES ====================
    sma_10 NUMERIC(12,4),
    sma_20 NUMERIC(12,4),
    sma_50 NUMERIC(12,4),
    sma_150 NUMERIC(12,4),
    sma_200 NUMERIC(12,4),
    
    ema_10 NUMERIC(12,4),
    ema_20 NUMERIC(12,4),
    ema_21 NUMERIC(12,4),
    ema_50 NUMERIC(12,4),
    ema_150 NUMERIC(12,4),
    ema_200 NUMERIC(12,4),
    
    -- ==================== DISTANCE FROM MAs ====================
    pct_from_52w_high NUMERIC(8,4),
    pct_from_52w_low NUMERIC(8,4),
    pct_from_10sma NUMERIC(8,4),
    pct_from_20sma NUMERIC(8,4),   
    pct_from_50sma NUMERIC(8,4),
    pct_from_150sma NUMERIC(8,4),
    pct_from_200sma NUMERIC(8,4),
    pct_from_10ema NUMERIC(8,4),
    pct_from_20ema NUMERIC(8,4),
    pct_from_21ema NUMERIC(8,4),
    pct_from_50ema NUMERIC(8,4),
    pct_from_150ema NUMERIC(8,4),    
    pct_from_200ema NUMERIC(8,4),
    
    -- ==================== MA RELATIONSHIPS ====================
    ma_stack_bullish BOOLEAN,
    sma_50_above_150 BOOLEAN,
    sma_150_above_200 BOOLEAN,
    sma_200_slope_positive BOOLEAN,
    
    -- ==================== VOLUME ====================
    volume_sma_10 BIGINT,
    volume_sma_20 BIGINT,
    volume_sma_50 BIGINT,
    dollar_volume BIGINT,
    relative_volume_10d NUMERIC(8,4),
    relative_volume_20d NUMERIC(8,4),
    up_down_volume_ratio_10d NUMERIC(8,4),
    
    -- ==================== VOLATILITY ====================
    adr_percent_5d NUMERIC(8,4),
    adr_percent_20d NUMERIC(8,4),
    atr_10 NUMERIC(12,4),
    atr_20 NUMERIC(12,4),
    volatility_contraction NUMERIC(8,4),
    gap_percent NUMERIC(8,4),
    
    -- ==================== PRICE ACTION ====================
    close_position_in_range NUMERIC(8,4),
    inside_day BOOLEAN,
    outside_day BOOLEAN,
    consecutive_up_days INTEGER,
    consecutive_down_days INTEGER,
    
    -- ==================== MOMENTUM ====================
    pct_change_1d NUMERIC(8,4),
    pct_change_3d NUMERIC(8,4),
    pct_change_5d NUMERIC(8,4),
    pct_change_10d NUMERIC(8,4),
    pct_change_20d NUMERIC(8,4),
    pct_change_50d NUMERIC(8,4),
    pct_change_65d NUMERIC(8,4),
    
    -- ==================== RELATIVE STRENGTH ====================
    rs_1w NUMERIC(8,4),
    rs_1m NUMERIC(8,4),
    rs_3m NUMERIC(8,4),
    rs_6m NUMERIC(8,4),
    rs_rank_1m INTEGER,
    rs_rank_3m INTEGER,
    rs_rank_6m INTEGER,
    rs_rank_composite INTEGER,
    rs_improving BOOLEAN,
    rs_new_high BOOLEAN,
    
    -- ==================== CONSOLIDATION ====================
    consolidation_days INTEGER,
    base_depth_percent NUMERIC(8,4),
    range_high_20d NUMERIC(12,4),
    range_low_20d NUMERIC(12,4),
    range_percent_20d NUMERIC(8,4),
    tightness_10d NUMERIC(8,4),
    
    -- ==================== BREAKOUT TRACKING ====================
    is_52w_high BOOLEAN,
    is_20d_high BOOLEAN,
    days_since_52w_high INTEGER,
    
    UNIQUE(stock_id, date)
);

-- Primary lookups
CREATE INDEX idx_daily_metrics_stock_date ON daily_metrics(stock_id, date DESC);
CREATE INDEX idx_daily_metrics_date ON daily_metrics(date);

-- Relative strength screening
CREATE INDEX idx_daily_metrics_rs_rank ON daily_metrics(date, rs_rank_3m DESC);
CREATE INDEX idx_daily_metrics_rs_composite ON daily_metrics(date, rs_rank_composite DESC);

-- Breakout scanning
CREATE INDEX idx_daily_metrics_52w_high ON daily_metrics(date, is_52w_high) 
    WHERE is_52w_high = TRUE;

-- Pullback setups
CREATE INDEX idx_daily_metrics_21ema_pullback ON daily_metrics(date, pct_from_21ema);

-- Episodic pivot detection
CREATE INDEX idx_daily_metrics_gaps ON daily_metrics(date, gap_percent DESC) 
    WHERE gap_percent > 4.0;

-- Volume surge detection  
CREATE INDEX idx_daily_metrics_volume_surge ON daily_metrics(date, relative_volume_20d DESC) 
    WHERE relative_volume_20d > 1.5;


-- ============================================
-- PATTERN/SETUP TABLES
-- ============================================


-- Detected episodic pivots (earnings gaps, news gaps)
CREATE TABLE IF NOT EXISTS episodic_pivots (
    id SERIAL PRIMARY KEY,
    stock_id INTEGER REFERENCES stocks(id) ON DELETE CASCADE,
    date DATE NOT NULL,
    
    -- Gap characteristics
    gap_percent NUMERIC(8,4),            -- Gap up %
    gap_type VARCHAR(50),                -- 'earnings', 'news', 'unknown'
    
    -- Volume on gap day
    volume_ratio NUMERIC(8,4),           -- Vol vs 20-day avg
    dollar_volume BIGINT,
    
    -- Price action
    close_vs_open NUMERIC(8,4),          -- (close-open)/open - did it hold?
    close_in_range NUMERIC(8,4),         -- Where in day's range did it close (0-1)
    
    -- Context
    rs_rank_at_gap INTEGER,
    pct_from_52w_high NUMERIC(8,4),
    
    -- Tracking
    pivot_high NUMERIC(12,4),            -- High of gap day (breakout level)
    is_valid BOOLEAN DEFAULT TRUE,       -- Still a valid setup?
    invalidated_date DATE,
    
    UNIQUE(stock_id, date)
);

CREATE INDEX idx_ep_stock_date ON episodic_pivots(stock_id, date DESC);
CREATE INDEX idx_ep_date ON episodic_pivots(date DESC);


-- High Tight Flag setups
CREATE TABLE IF NOT EXISTS high_tight_flags (
    id SERIAL PRIMARY KEY,
    stock_id INTEGER REFERENCES stocks(id) ON DELETE CASCADE,
    flag_start_date DATE NOT NULL,
    
    -- Prior move (the "pole")
    pole_start_date DATE,
    pole_gain_percent NUMERIC(8,4),      -- Gain in 8 weeks or less
    pole_days INTEGER,
    
    -- Flag characteristics  
    flag_depth_percent NUMERIC(8,4),     -- Max pullback from high
    flag_days INTEGER,                   -- Days in consolidation
    flag_tightness NUMERIC(8,4),         -- Avg daily range during flag
    
    -- Breakout level
    breakout_level NUMERIC(12,4),
    
    -- Volume pattern
    volume_contraction BOOLEAN,          -- Volume drying up in flag?
    
    -- Status
    status VARCHAR(20) DEFAULT 'active', -- 'active', 'triggered', 'failed', 'invalidated'
    triggered_date DATE,
    invalidated_date DATE,
    
    UNIQUE(stock_id, flag_start_date)
);

CREATE INDEX idx_htf_stock ON high_tight_flags(stock_id);
CREATE INDEX idx_htf_status ON high_tight_flags(status);


-- ============================================
-- MARKET CONTEXT
-- ============================================


-- SPY/QQQ daily data for relative strength calcs
CREATE TABLE IF NOT EXISTS index_prices (
    id SERIAL PRIMARY KEY,
    symbol VARCHAR(10) NOT NULL,         -- 'SPY', 'QQQ'
    date DATE NOT NULL,
    open NUMERIC(12,4),
    high NUMERIC(12,4),
    low NUMERIC(12,4),
    close NUMERIC(12,4),
    volume BIGINT,
    adjusted_close NUMERIC(12,4),
    UNIQUE(symbol, date)
);

CREATE INDEX idx_index_prices_symbol_date ON index_prices(symbol, date DESC);


-- Market regime tracking
CREATE TABLE IF NOT EXISTS market_regime (
    id SERIAL PRIMARY KEY,
    date DATE UNIQUE NOT NULL,
    spy_above_20sma BOOLEAN,
    spy_above_50sma BOOLEAN,
    spy_above_200sma BOOLEAN,
    qqq_above_20sma BOOLEAN,
    qqq_above_50sma BOOLEAN,
    advance_decline_ratio NUMERIC(8,4),
    new_highs INTEGER,
    new_lows INTEGER,
    regime VARCHAR(20)                   -- 'risk_on', 'risk_off', 'neutral'
);

CREATE INDEX idx_market_regime_date ON market_regime(date DESC);


-- ============================================
-- WATCHLIST / TRACKING
-- ============================================


CREATE TABLE IF NOT EXISTS watchlist (
    id SERIAL PRIMARY KEY,
    stock_id INTEGER REFERENCES stocks(id) ON DELETE CASCADE,
    setup_type VARCHAR(50),              -- 'episodic_pivot', 'htf', 'pullback', 'manual'
    added_date DATE DEFAULT CURRENT_DATE,
    trigger_price NUMERIC(12,4),         -- Breakout level
    stop_price NUMERIC(12,4),            -- Invalidation level
    notes TEXT,
    status VARCHAR(20) DEFAULT 'watching', -- 'watching', 'triggered', 'stopped', 'closed'
    UNIQUE(stock_id, setup_type, added_date)
);

CREATE INDEX idx_watchlist_status ON watchlist(status);
CREATE INDEX idx_watchlist_stock ON watchlist(stock_id);


-- ============================================
-- LOGGING
-- ============================================


CREATE TABLE IF NOT EXISTS data_updates (
    id SERIAL PRIMARY KEY,
    update_type VARCHAR(50),             -- 'daily_prices', 'universe', etc.
    started_at TIMESTAMP,
    completed_at TIMESTAMP,
    records_processed INTEGER,
    status VARCHAR(20),
    error_message TEXT
);

CREATE INDEX idx_data_updates_type_date ON data_updates(update_type, started_at DESC);
