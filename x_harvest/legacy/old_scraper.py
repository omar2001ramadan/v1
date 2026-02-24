from datetime import datetime, timezone
import requests
import json
import time
import itertools
import sys
import random
import os
from concurrent.futures import ThreadPoolExecutor
import logging
from collections import defaultdict
from urllib.parse import quote

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('scraper.log'),
        logging.StreamHandler()
    ]
)

ACCOUNTS = [
    {
        "cookies": {
            'guest_id': '',
            'auth_token': '',
            'ct0': '',
        },
        "headers": {
            'Authorization': '',
            'x-csrf-token': '',
            'User-Agent': '',
            'Content-Type': 'application/json',
        }
    },
    {
        "cookies": {
            'guest_id': '',
            'auth_token': '',
            'ct0': '',
        },
        "headers": {
            'Authorization': '',
            'x-csrf-token': '',
            'User-Agent': '',
            'Content-Type': 'application/json',
        }
    },
    {
        "cookies": {
            'auth_token': '',
            'ct0': '',
        },
        "headers": {
            'Authorization': '',
            'x-csrf-token': '',
            'User-Agent': '',
            'Content-Type': 'application/json',
        }
    }
]

FEATURES = {
    "includePromotedContent": False,
    "communities_web_enable_tweet_community_results_fetch": True,
    "responsive_web_grok_image_annotation_enabled": True,
    "graphql_is_translatable_rweb_tweet_is_translatable_enabled": True,
    "verified_phone_label_enabled": False,
    "responsive_web_grok_analysis_button_from_backend": True,
    "responsive_web_enhance_cards_enabled": True,
    "longform_notetweets_inline_media_enabled": True,
    "responsive_web_grok_analyze_button_fetch_trends_enabled": True,
    "responsive_web_twitter_article_tweet_consumption_enabled": True,
    "creator_subscriptions_tweet_preview_api_enabled": True,
    "payments_enabled": True,
    "responsive_web_edit_tweet_api_enabled": True,
    "longform_notetweets_rich_text_read_enabled": True,
    "view_counts_everywhere_api_enabled": True,
    "premium_content_api_read_enabled": True,
    "articles_preview_enabled": True,
    "creator_subscriptions_quote_tweet_preview_enabled": True,
    "c9s_tweet_anatomy_moderator_badge_enabled": True,
    "responsive_web_grok_analyze_post_followups_enabled": True,
    "rweb_video_screen_enabled": True,
    "responsive_web_graphql_skip_user_profile_image_extensions_enabled": True,
    "responsive_web_graphql_timeline_navigation_enabled": True,
    "rweb_tipjar_consumption_enabled": True,
    "responsive_web_jetfuel_frame": True,
    "profile_label_improvements_pcf_label_in_post_enabled": True,
    "responsive_web_grok_show_grok_translated_post": True,
    "responsive_web_grok_imagine_annotation_enabled": True,
    "tweet_awards_web_tipping_enabled": True,
    "tweet_with_visibility_results_prefer_gql_limited_actions_policy_enabled": True,
    "responsive_web_grok_share_attachment_enabled": True,
    "responsive_web_grok_community_note_auto_translation_is_enabled": True,
    "freedom_of_speech_not_reach_fetch_enabled": True,
    "standardized_nudges_misinfo": True,
    "longform_notetweets_consumption_enabled": True
}

URL = 'https://x.com/i/api/graphql/i-osUr1ggVtNkzSgVkUdrA/HomeTimeline'
spinner = itertools.cycle(['-', '\\', '|', '/'])

# Configuration
BATCH_SIZE = 100  # Increased from 70
REQUEST_TIMEOUT = 15  # Reduced from 30
BASE_DELAY = 0.5  # Base delay for active accounts
MAX_DELAY = 600  # Maximum delay (10 minutes)

# Try to load accounts from environment or config file
ACCOUNTS_CONFIG_FILE = os.getenv("ACCOUNTS_CONFIG_FILE", "accounts_config.json")
if os.path.exists(ACCOUNTS_CONFIG_FILE):
    try:
        with open(ACCOUNTS_CONFIG_FILE, 'r') as f:
            config_accounts = json.load(f)
            if isinstance(config_accounts, list) and len(config_accounts) > 0:
                ACCOUNTS = config_accounts
                logging.info(f"Loaded {len(ACCOUNTS)} accounts from {ACCOUNTS_CONFIG_FILE}")
    except Exception as e:
        logging.warning(f"Failed to load accounts from config file: {e}. Using default accounts.")

# Load previous state
try:
    state = json.load(open("scraper_state.json", "r"))
    saved_cursors = state.get("latest_cursors", [])
    # Ensure we have cursors for all accounts, padding with None if needed
    last_cursors = saved_cursors + [None] * max(0, len(ACCOUNTS) - len(saved_cursors))
    # Truncate if we have more cursors than accounts
    last_cursors = last_cursors[:len(ACCOUNTS)]
    seen_ids = set(state.get("last_seen_ids", []))
    # Load account tracking info
    account_empty_counts = state.get("account_empty_counts", [0] * len(ACCOUNTS))
    account_last_check = state.get("account_last_check", [0] * len(ACCOUNTS))
    scraper_start_time = state.get("scraper_start_time", time.time())
    
    # Load extended account state (with defaults for backward compatibility)
    account_rate_limit_until = state.get("account_rate_limit_until", [0] * len(ACCOUNTS))
    account_consecutive_rate_limits = state.get("account_consecutive_rate_limits", [0] * len(ACCOUNTS))
    account_requests_made = state.get("account_requests_made", [0] * len(ACCOUNTS))
    account_last_rate_limit_time = state.get("account_last_rate_limit_time", [0] * len(ACCOUNTS))
    account_health_scores = state.get("account_health_scores", [100] * len(ACCOUNTS))
    account_request_times = state.get("account_request_times", [[] for _ in range(len(ACCOUNTS))])
    account_success_count = state.get("account_success_count", [0] * len(ACCOUNTS))
    account_failure_count = state.get("account_failure_count", [0] * len(ACCOUNTS))
    account_invalid = state.get("account_invalid", [False] * len(ACCOUNTS))
except FileNotFoundError:
    last_cursors = [None] * len(ACCOUNTS)
    seen_ids = set()
    account_empty_counts = [0] * len(ACCOUNTS)
    account_last_check = [0] * len(ACCOUNTS)
    scraper_start_time = time.time()
    account_rate_limit_until = [0] * len(ACCOUNTS)
    account_consecutive_rate_limits = [0] * len(ACCOUNTS)
    account_requests_made = [0] * len(ACCOUNTS)
    account_last_rate_limit_time = [0] * len(ACCOUNTS)
    account_health_scores = [100] * len(ACCOUNTS)
    account_request_times = [[] for _ in range(len(ACCOUNTS))]
    account_success_count = [0] * len(ACCOUNTS)
    account_failure_count = [0] * len(ACCOUNTS)
    account_invalid = [False] * len(ACCOUNTS)

# Create sessions for connection pooling
account_sessions = [requests.Session() for _ in range(len(ACCOUNTS))]


def _build_proxy_url_from_env():
    direct = os.getenv("OX_PROXY_URL")
    if direct:
        return direct
    username = os.getenv("OX_USERNAME")
    password = os.getenv("OX_PASSWORD")
    if not username or not password:
        return None
    host = os.getenv("OX_HOST", "pr.oxylabs.io")
    port = os.getenv("OX_PORT", "7777")
    scheme = os.getenv("OX_SCHEME", "http")
    encoded_user = quote(username, safe="")
    encoded_password = quote(password, safe="")
    return f"{scheme}://{encoded_user}:{encoded_password}@{host}:{port}"


def _proxy_enabled():
    raw = os.getenv("OX_PROXY_ENABLED", "true").strip().lower()
    return raw in {"1", "true", "yes", "on"}


_proxy_url = _build_proxy_url_from_env() if _proxy_enabled() else None
if _proxy_url:
    for _session in account_sessions:
        _session.proxies = {"http": _proxy_url, "https": _proxy_url}
        _session.trust_env = False
    logging.info("Oxylabs proxy routing enabled for all scraper sessions.")
else:
    logging.warning("Proxy is disabled or not configured. Scraper will use direct network.")

# Track last 10 tweets
last_tweets = []

# ========== RATE LIMIT DETECTION ==========
def is_rate_limited(response):
    """Check if response indicates rate limiting."""
    if response.status_code == 429:  # Too Many Requests
        return True
    if response.status_code == 420:  # Enhance Your Calm
        return True
    if response.status_code == 403 and "rate limit" in response.text.lower():
        return True
    return False

def parse_rate_limit_headers(response):
    """Parse rate limit headers and return cooldown duration in seconds."""
    cooldown = None
    
    # Check retry-after header (most common)
    retry_after = response.headers.get('retry-after')
    if retry_after:
        try:
            cooldown = int(retry_after)
        except ValueError:
            pass
    
    # Check x-rate-limit-reset header
    rate_limit_reset = response.headers.get('x-rate-limit-reset')
    if rate_limit_reset:
        try:
            reset_time = int(rate_limit_reset)
            current_time = int(time.time())
            cooldown = max(reset_time - current_time, 60)  # At least 60 seconds
        except ValueError:
            pass
    
    # Default cooldown if no headers found
    if cooldown is None:
        cooldown = 60  # Default 1 minute
    
    return cooldown

def is_auth_error(response):
    """Check if response indicates authentication error."""
    return response.status_code in (401, 403) and not is_rate_limited(response)

# ========== ACCOUNT HEALTH SCORING ==========
def calculate_account_health(account_idx):
    """Calculate health score for an account (0-100)."""
    current_time = time.time()
    
    # Rate limited - score 0
    if account_rate_limit_until[account_idx] > current_time:
        return 0
    
    # Invalid account - score 0
    if account_invalid[account_idx]:
        return 0
    
    # Very unhealthy - many consecutive rate limits
    if account_consecutive_rate_limits[account_idx] > 3:
        return 10
    
    # Unhealthy - many empty responses
    if account_empty_counts[account_idx] > 5:
        return 30
    
    # Somewhat unhealthy - some empty responses
    if account_empty_counts[account_idx] > 2:
        return 70
    
    # Healthy
    return 100

def update_account_health_score(account_idx):
    """Update account health score."""
    account_health_scores[account_idx] = calculate_account_health(account_idx)

# ========== ADAPTIVE DELAY SYSTEM ==========
def get_adaptive_delay(account_idx, base_delay=BASE_DELAY):
    """Calculate adaptive delay for an account."""
    current_time = time.time()
    account_state = {
        'rate_limit_until': account_rate_limit_until[account_idx],
        'consecutive_rate_limits': account_consecutive_rate_limits[account_idx],
        'empty_count': account_empty_counts[account_idx]
    }
    
    # Rate limited - wait until cooldown expires
    if account_state['rate_limit_until'] > current_time:
        return account_state['rate_limit_until'] - current_time
    
    # Exponential backoff for consecutive rate limits
    if account_state['consecutive_rate_limits'] > 0:
        delay = 60 * (2 ** min(account_state['consecutive_rate_limits'], 4))
        return min(delay, MAX_DELAY)
    
    # Progressive backoff for empty responses
    if account_state['empty_count'] > 0:
        delay = min(30 * account_state['empty_count'], 300)
        return delay
    
    # Active account - add jitter to prevent thundering herd
    jitter = random.uniform(0, 0.5)
    return base_delay + jitter

# ========== STATE MANAGEMENT ==========
def save_state(cursors, ids, empty_counts, last_check_times):
    """Save state to file."""
    with open("scraper_state.json", "w") as f:
        json.dump({
            "latest_cursors": cursors,
            "last_seen_ids": list(ids),
            "account_empty_counts": empty_counts,
            "account_last_check": last_check_times,
            "scraper_start_time": scraper_start_time,
            "account_rate_limit_until": account_rate_limit_until,
            "account_consecutive_rate_limits": account_consecutive_rate_limits,
            "account_requests_made": account_requests_made,
            "account_last_rate_limit_time": account_last_rate_limit_time,
            "account_health_scores": account_health_scores,
            "account_request_times": account_request_times,
            "account_success_count": account_success_count,
            "account_failure_count": account_failure_count,
            "account_invalid": account_invalid
        }, f)

def count_dataset_lines():
    """Count total lines in dataset.jsonl"""
    try:
        with open("dataset.jsonl", "r") as f:
            return sum(1 for _ in f)
    except FileNotFoundError:
        return 0

def calculate_account_metrics(account_idx):
    """Calculate metrics for an account."""
    current_time = time.time()
    one_hour_ago = current_time - 3600
    
    # Count requests in last hour
    recent_requests = [t for t in account_request_times[account_idx] if t > one_hour_ago]
    requests_per_hour = len(recent_requests)
    
    # Calculate success rate
    total_requests = account_success_count[account_idx] + account_failure_count[account_idx]
    success_rate = (account_success_count[account_idx] / total_requests * 100) if total_requests > 0 else 0
    
    # Calculate rate limit frequency (rate limits per hour)
    rate_limit_frequency = account_consecutive_rate_limits[account_idx] if account_consecutive_rate_limits[account_idx] > 0 else 0
    
    return {
        "requests_per_hour": requests_per_hour,
        "success_rate": round(success_rate, 2),
        "rate_limit_frequency": rate_limit_frequency,
        "total_requests": total_requests,
        "success_count": account_success_count[account_idx],
        "failure_count": account_failure_count[account_idx]
    }

def save_stats(total_collected, active_accounts, last_10_tweets):
    """Save scraper stats for API consumption"""
    current_time = time.time()
    
    # Check if all accounts are rate limited
    all_rate_limited = all(
        account_rate_limit_until[i] > current_time or account_invalid[i]
        for i in range(len(ACCOUNTS))
    )
    
    stats = {
        "total_dataset_lines": count_dataset_lines(),
        "tweets_collected_this_session": total_collected,
        "active_accounts": active_accounts,
        "total_accounts": len(ACCOUNTS),
        "scraper_start_time": scraper_start_time,
        "uptime_seconds": current_time - scraper_start_time,
        "last_10_tweets": last_10_tweets,
        "last_updated": datetime.now(timezone.utc).isoformat(),
        "all_accounts_rate_limited": all_rate_limited,
        "account_status": [
            {
                "account_id": i,
                "is_active": account_empty_counts[i] == 0 and not account_invalid[i],
                "is_rate_limited": account_rate_limit_until[i] > current_time,
                "is_invalid": account_invalid[i],
                "empty_count": account_empty_counts[i],
                "health_score": account_health_scores[i],
                "consecutive_rate_limits": account_consecutive_rate_limits[i],
                "next_check_delay": get_adaptive_delay(i),
                "last_check": account_last_check[i],
                "rate_limit_until": account_rate_limit_until[i],
                "metrics": calculate_account_metrics(i)
            }
            for i in range(len(ACCOUNTS))
        ]
    }
    
    with open("scraper_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

def save_jsonl(tweets, buffer_size=100):
    """Save tweets to JSONL file with buffering."""
    with open("dataset.jsonl", "a", encoding="utf-8", buffering=buffer_size * 1024) as f:
        for tweet in tweets:
            f.write(json.dumps(tweet, ensure_ascii=False) + "\n")

def should_check_account(account_idx, current_time):
    """Determine if an account should be checked based on its state.
    
    Args:
        account_idx: Index of the account
        current_time: Current unix timestamp
        
    Returns:
        True if account should be checked now, False otherwise
    """
    # Don't check invalid accounts
    if account_invalid[account_idx]:
        return False
    
    # Don't check if rate limited
    if account_rate_limit_until[account_idx] > current_time:
        return False
    
    # Check if enough time has passed since last check
    last_check = account_last_check[account_idx]
    required_delay = get_adaptive_delay(account_idx)
    time_since_last_check = current_time - last_check
    
    return time_since_last_check >= required_delay

def fetch_tweets(account_idx, cursor=None, count=BATCH_SIZE, max_retries=3):
    """Fetch tweets with retry logic and rate limit handling."""
    account = ACCOUNTS[account_idx]
    session = account_sessions[account_idx]
    
    variables = {"count": count, "includePromotedContent": False, "cursor": cursor}
    payload = {"variables": variables, "features": FEATURES}
    
    request_start_time = time.time()
    
    for attempt in range(max_retries):
        try:
            resp = session.post(
                URL,
                headers=account["headers"],
                cookies=account["cookies"],
                json=payload,
                timeout=REQUEST_TIMEOUT
            )
            
            # Track request
            account_requests_made[account_idx] += 1
            account_request_times[account_idx].append(time.time())
            # Keep only last hour of request times
            one_hour_ago = time.time() - 3600
            account_request_times[account_idx] = [t for t in account_request_times[account_idx] if t > one_hour_ago]
            
            # Handle rate limiting
            if is_rate_limited(resp):
                cooldown = parse_rate_limit_headers(resp)
                account_rate_limit_until[account_idx] = time.time() + cooldown
                account_consecutive_rate_limits[account_idx] += 1
                account_last_rate_limit_time[account_idx] = time.time()
                account_failure_count[account_idx] += 1
                update_account_health_score(account_idx)
                
                logging.warning(f"Account {account_idx} rate limited. Cooldown: {cooldown}s. Attempt {attempt + 1}/{max_retries}")
                
                if attempt < max_retries - 1:
                    # Wait before retry (but don't wait full cooldown on retry)
                    time.sleep(min(cooldown / 2, 30))
                    continue
                return None, "rate_limited"
            
            # Handle auth errors
            if is_auth_error(resp):
                account_invalid[account_idx] = True
                account_failure_count[account_idx] += 1
                update_account_health_score(account_idx)
                logging.error(f"Account {account_idx} authentication failed (status {resp.status_code}). Marking as invalid.")
                return None, "auth_error"
            
            # Handle other non-200 status codes
            if resp.status_code != 200:
                logging.warning(f"Account {account_idx} returned status {resp.status_code}. Attempt {attempt + 1}/{max_retries}")
                account_failure_count[account_idx] += 1
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
                    continue
                return None, "error"
            
            # Success - reset rate limit counters
            account_consecutive_rate_limits[account_idx] = 0
            account_success_count[account_idx] += 1
            update_account_health_score(account_idx)
            
            return resp.json(), "success"
        
        except (requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                requests.exceptions.RequestException) as e:
            logging.error(f"Account {account_idx} network error on attempt {attempt + 1}/{max_retries}: {type(e).__name__} - {str(e)}")
            account_failure_count[account_idx] += 1
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt  # Exponential backoff: 1s, 2s, 4s
                logging.info(f"Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
            else:
                logging.error(f"Max retries reached for account {account_idx}.")
                return None, "network_error"
        
        except Exception as e:
            logging.error(f"Account {account_idx} unexpected error: {type(e).__name__} - {str(e)}")
            account_failure_count[account_idx] += 1
            return None, "error"
    
    return None, "max_retries"

def parse_tweets(data):
    parsed = []
    new_cursor = None
    instructions = data.get("data", {}).get("home", {}).get("home_timeline_urt", {}).get("instructions", [])
    for ins in instructions:
        entries = ins.get("entries", [])
        for entry in entries:
            entry_id = entry.get("entryId", "")
            if entry_id.startswith("cursor-bottom-") or entry_id.startswith("cursor-top-"):
                new_cursor = entry.get("content", {}).get("value")
            content = entry.get("content", {})
            item = content.get("itemContent", {}).get("tweet_results", {}).get("result", {})
            if not item or item.get("__typename") != "Tweet":
                continue
            core_user = item.get("core", {}).get("user_results", {}).get("result", {})
            legacy_user = core_user.get("legacy", {}) or item.get("legacy", {}).get("user", {})

            user_core_info = core_user.get("core", {})
            user_name = user_core_info.get("name") or legacy_user.get("name")
            screen_name = user_core_info.get("screen_name") or legacy_user.get("screen_name")

            tweet_id = item.get("rest_id") or item.get("legacy", {}).get("id_str")
            if tweet_id in seen_ids:
                continue

            # Extract media URLs
            media_urls = []
            extended_entities = item.get("legacy", {}).get("extended_entities", {})
            if extended_entities and "media" in extended_entities:
                for media_item in extended_entities["media"]:
                    media_url = media_item.get("media_url_https")
                    if media_url:
                        media_urls.append(media_url)

            tweet = {
                "id_str": tweet_id,
                "text": item.get("legacy", {}).get("full_text"),
                "created_at": item.get("legacy", {}).get("created_at"),
                "saved_at": datetime.now(timezone.utc).isoformat(),
                "user_name": user_name,
                "screen_name": screen_name,
                "likes": item.get("legacy", {}).get("favorite_count"),
                "impressions": item.get("views", {}).get("count"),
                "media_url_https": media_urls,
                "post_image_description": item.get("post_image_description"),
                "creator": {
                    "is_blue_verified": core_user.get("is_blue_verified"),
                    "followers_count": legacy_user.get("followers_count"),
                    "following_count": legacy_user.get("friends_count"),
                    "posts_count": legacy_user.get("statuses_count"),
                    "media_count": legacy_user.get("media_count"),
                }
            }

            parsed.append(tweet)
            seen_ids.add(tweet_id)
    return parsed, new_cursor

# Main loop using ThreadPoolExecutor
total_collected = 0
current_cursors = last_cursors
consecutive_failures = 0
MAX_CONSECUTIVE_FAILURES = 10

logging.info("Starting tweet scraper with intelligent account rotation...")
logging.info(f"Monitoring {len(ACCOUNTS)} accounts")

with ThreadPoolExecutor(max_workers=len(ACCOUNTS)) as executor:
    while True:
        try:
            current_time = time.time()
            
            # Determine which accounts should be checked this cycle (prioritize healthy accounts)
            accounts_to_check = []
            account_priorities = []
            
            for i in range(len(ACCOUNTS)):
                if should_check_account(i, current_time):
                    health_score = account_health_scores[i]
                    accounts_to_check.append(i)
                    account_priorities.append((health_score, i))
            
            # Sort by health score (highest first)
            account_priorities.sort(reverse=True)
            accounts_to_check = [idx for _, idx in account_priorities]
            
            # If no accounts are due for checking, wait a bit
            if not accounts_to_check:
                next_check_times = []
                for i in range(len(ACCOUNTS)):
                    delay = get_adaptive_delay(i)
                    next_check = account_last_check[i] + delay - current_time
                    next_check_times.append(max(1, next_check))
                
                wait_time = min(next_check_times) if next_check_times else 60
                logging.info(f"All accounts on backoff. Next check in {wait_time:.0f}s")
                time.sleep(wait_time)
                continue
            
            # Log which accounts we're checking
            active_accounts = [i for i in accounts_to_check if account_empty_counts[i] == 0]
            backoff_accounts = [i for i in accounts_to_check if account_empty_counts[i] > 0]
            
            if active_accounts:
                logging.debug(f"Checking active accounts: {active_accounts}")
            if backoff_accounts:
                logging.info(f"Re-checking backed-off accounts: {backoff_accounts}")
            
            # Fetch from selected accounts in parallel
            futures = {}
            for i in accounts_to_check:
                future = executor.submit(fetch_tweets, i, cursor=current_cursors[i])
                futures[future] = i
            
            # Process results
            new_data_collected = 0
            successful_fetches = 0
            
            for future, account_idx in futures.items():
                result, status = future.result()
                account_last_check[account_idx] = time.time()  # Update check time
                
                if not result:
                    if status == "rate_limited":
                        logging.warning(f"Account {account_idx} rate limited. Will retry after cooldown.")
                    elif status == "auth_error":
                        logging.error(f"Account {account_idx} authentication failed. Skipping.")
                    else:
                        logging.debug(f"Account {account_idx} returned no data (status: {status})")
                    continue
                
                successful_fetches += 1
                try:
                    tweets, new_cursor = parse_tweets(result)
                    
                    if tweets:
                        # Account returned data - reset empty count
                        if account_empty_counts[account_idx] > 0:
                            logging.info(f"Account {account_idx} is active again! (was backed off for {account_empty_counts[account_idx]} cycles)")
                        account_empty_counts[account_idx] = 0
                        account_consecutive_rate_limits[account_idx] = 0  # Reset on success
                        update_account_health_score(account_idx)
                        
                        save_jsonl(tweets)
                        total_collected += len(tweets)
                        new_data_collected += len(tweets)
                        logging.info(f"✓ Account {account_idx}: Collected {len(tweets)} new tweets")
                        
                        # Update last 10 tweets
                        for tweet in tweets:
                            last_tweets.insert(0, {
                                "text": tweet.get("text", "")[:100] + "..." if len(tweet.get("text", "")) > 100 else tweet.get("text", ""),
                                "screen_name": tweet.get("screen_name"),
                                "likes": tweet.get("likes"),
                                "saved_at": tweet.get("saved_at")
                            })
                        last_tweets = last_tweets[:10]  # Keep only last 10
                    else:
                        # No tweets returned - increment empty count
                        account_empty_counts[account_idx] += 1
                        delay = get_adaptive_delay(account_idx)
                        update_account_health_score(account_idx)
                        logging.info(f"✗ Account {account_idx}: No new tweets (empty count: {account_empty_counts[account_idx]}, next check in {delay:.1f}s)")
                    
                    if new_cursor:
                        current_cursors[account_idx] = new_cursor
                        
                except Exception as e:
                    logging.error(f"Error parsing tweets from account {account_idx}: {type(e).__name__} - {str(e)}")
                    account_failure_count[account_idx] += 1
                    continue

            # Save state after each cycle
            save_state(current_cursors, seen_ids, account_empty_counts, account_last_check)
            
            # Update display and save stats
            active_count = sum(1 for count in account_empty_counts if count == 0)
            save_stats(total_collected, active_count, last_tweets)
            sys.stdout.write(f"\rTotal: {total_collected} tweets | Active accounts: {active_count}/{len(ACCOUNTS)} {next(spinner)}")
            sys.stdout.flush()

            # Track consecutive failures
            if successful_fetches == 0:
                consecutive_failures += 1
                logging.warning(f"All checked accounts failed. Consecutive failures: {consecutive_failures}/{MAX_CONSECUTIVE_FAILURES}")
                
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    wait_time = 60  # Wait 1 minute if all accounts consistently fail
                    logging.warning(f"Too many consecutive failures. Waiting {wait_time} seconds before retry...")
                    time.sleep(wait_time)
                    consecutive_failures = 0  # Reset after long wait
                else:
                    time.sleep(10)
            else:
                consecutive_failures = 0  # Reset on success
                
                if new_data_collected == 0:
                    # All accounts returned no new data, short wait
                    time.sleep(3)
                else:
                    # Active accounts - use adaptive delay
                    if accounts_to_check:
                        min_delay = min(get_adaptive_delay(i) for i in accounts_to_check)
                        time.sleep(max(min_delay, BASE_DELAY))
                    else:
                        time.sleep(BASE_DELAY)
        
        except KeyboardInterrupt:
            logging.info("\nScraper stopped by user. Saving state...")
            save_state(current_cursors, seen_ids, account_empty_counts, account_last_check)
            logging.info("State saved. Exiting.")
            break
        
        except Exception as e:
            logging.error(f"Unexpected error in main loop: {type(e).__name__} - {str(e)}")
            logging.info("Continuing scraper despite error...")
            time.sleep(5)  # Brief pause before continuing
