import os
import time
import logging
from anthropic import Anthropic
from openai import OpenAI
from dotenv import load_dotenv
from prompts import DIRECT_PREDICTION, NARRATIVE_PREDICTION

load_dotenv()

# API key variables
ANTHROPIC_API_KEY = os.environ.get('ANTHROPIC_API_KEY')
OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY')
GEMINI_API_KEY= os.environ.get('GEMINI_API_KEY')
DEEPSEEK_API_KEY = os.environ.get('DEEPSEEK_API_KEY')

max_retries = 7 # max wait time is 128 seconds
base_delay = 2

MODEL_REGISTRY = {
    'claude-3.5-sonnet': {
        'provider': 'anthropic',
        'model_id': 'claude-3-5-sonnet-20240620',
        'api_key_env': 'ANTHROPIC_API_KEY',
        'base_url': None,
        'max_tokens': 4096,
        'rate_limit': 1000
    },
    'claude-3.6-sonnet': {
        'provider': 'anthropic',
        'model_id': 'claude-3-5-sonnet-20241022',
        'api_key_env': 'ANTHROPIC_API_KEY',
        'base_url': None,
        'max_tokens': 4096,
        'rate_limit': 1000
    },
    'claude-3.6-haiku': {
        'provider': 'anthropic',
        'model_id': 'claude-3-5-haiku-20241022',
        'api_key_env': 'ANTHROPIC_API_KEY',
        'base_url': None,
        'max_tokens': 4096,
        'rate_limit': 1000
    },
    'gpt-4o': {
        'provider': 'openai',
        'model_id': 'gpt-4o-2024-08-06',
        'api_key_env': 'OPENAI_API_KEY',
        'base_url': None,
        'max_tokens': 4096,
        'rate_limit': 10000
    },
    'gpt-4o-mini': {
        'provider': 'openai',
        'model_id': 'gpt-4o-mini-2024-07-18',
        'api_key_env': 'OPENAI_API_KEY',
        'base_url': None,
        'max_tokens': 4096,
        'rate_limit': 10000
    },
    'gpt-4.1': {
        'provider': 'openai',
        'model_id': 'gpt-4.1-2025-04-14',
        'api_key_env': 'OPENAI_API_KEY',
        'base_url': None,
        'max_tokens': 4096,
        'rate_limit': 10000
    },
    'o4-mini': {
        'provider': 'openai',
        'model_id': 'o4-mini-2025-04-16',
        'api_key_env': 'OPENAI_API_KEY',
        'base_url': None,
        'max_completion_tokens': 8192,
        'rate_limit': 10000
    },
    'o3': {
        'provider': 'openai',
        'model_id': 'o3-2025-04-16',
        'api_key_env': 'OPENAI_API_KEY',
        'base_url': None,
        'max_completion_tokens': 8192,
        'rate_limit': 5000
    },
    'gemini-2-flash': {
        'provider': 'openai_compatible',
        'model_id': 'gemini-2.0-flash',
        'api_key_env': 'GEMINI_API_KEY',
        'base_url': 'https://generativelanguage.googleapis.com/v1beta/openai/',
        'max_tokens': 4096,
        'rate_limit': 150
    },
    # v3-03-24
    'deepseek-v3': {
        'provider': 'openai_compatible',
        'model_id': 'deepseek-chat',
        'api_key_env': 'DEEPSEEK_API_KEY',
        'base_url': 'https://api.deepseek.com',
        'max_tokens': 8000,
        'rate_limit': 40
    },
    # r1-0528
    'deepseek-r1': {
        'provider': 'openai_compatible',
        'model_id': 'deepseek-reasoner',
        'api_key_env': 'DEEPSEEK_API_KEY',
        'base_url': 'https://api.deepseek.com',
        'max_tokens': 8000,
        'rate_limit': 40
    },
    'qwen3-235b': {
        'provider': 'openai_compatible',
        'model_id': 'qwen/qwen3-235b-a22b-04-28',
        'api_key_env': 'OPENROUTER_API_KEY',
        'base_url': 'https://openrouter.ai/api/v1',
        'max_tokens': 4096,
        'rate_limit': 200
    },
    'qwen3-32b': {
        'provider': 'openai_compatible',
        'model_id': 'qwen/qwen3-32b-04-28',
        'api_key_env': 'OPENROUTER_API_KEY',
        'base_url': 'https://openrouter.ai/api/v1',
        'max_tokens': 4096,
        'rate_limit': 200
    },
    'llama3-405b': {
        'provider': 'openai_compatible',
        'model_id': 'meta-llama/llama-3.1-405b-instruct',
        'api_key_env': 'OPENROUTER_API_KEY',
        'base_url': 'https://openrouter.ai/api/v1',
        'max_tokens': 4096,
        'rate_limit': 200
    }
}

def _prepare_prompt_input(question_details, formatted_articles=None, mode='direct'):
    """Prepare prompt input based on mode."""
    base_input = {
        "title": question_details["title"],
        "background": question_details.get("background", ""),
        "resolution_criteria": question_details.get("resolution_criteria", ""),
        "fine_print": question_details.get("fine_print", ""),
        "today": question_details["open_time"]
    }
    
    if formatted_articles is not None:
        base_input["formatted_articles"] = formatted_articles
    
    if mode == 'narrative':
        base_input["date"] = question_details["open_time"]
        base_input["scheduled_resolve_time"] = question_details.get("scheduled_resolve_time", "")
    
    return base_input

def _call_anthropic_api(model_config, prompt, temperature=None):
    """Call Anthropic API with retry logic."""
    client = Anthropic(api_key=os.environ.get(model_config['api_key_env']))
    
    for attempt in range(max_retries):
        try:
            kwargs = {
                'model': model_config['model_id'],
                'max_tokens': model_config['max_tokens'],
                'messages': [{"role": "user", "content": prompt}]
            }
            if temperature is not None:
                kwargs['temperature'] = temperature
                
            response = client.messages.create(**kwargs)
            return response.content[0].text
        except Exception as e:
            if attempt < max_retries - 1:
                delay = base_delay * (2 ** attempt)
                logging.warning(f"Anthropic API error on attempt {attempt + 1}/{max_retries}. Retrying in {delay} seconds... Error: {e}")
                time.sleep(delay)
            else:
                logging.error(f"Anthropic API error persisted after {max_retries} retries: {e}")
                return None

def _call_openai_compatible_api(model_config, prompt, temperature=None):
    """Call OpenAI-compatible API with retry logic."""
    client = OpenAI(
        api_key=os.environ.get(model_config['api_key_env']),
        base_url=model_config['base_url']
    )
    
    for attempt in range(max_retries):
        try:
            kwargs = {
                'model': model_config['model_id'],
                'messages': [{"role": "user", "content": prompt}]
            }
            
            # Handle different token limit parameter names
            if 'max_completion_tokens' in model_config:
                # For o-series models (o1, o3, o4-mini), use max_completion_tokens
                kwargs['max_completion_tokens'] = model_config['max_completion_tokens']
            elif 'max_tokens' in model_config:
                # For regular models, use max_tokens
                kwargs['max_tokens'] = model_config['max_tokens']
            
            if temperature is not None:
                kwargs['temperature'] = temperature
            if model_config.get('stream') is not None:
                kwargs['stream'] = model_config['stream']
            if model_config.get('background') is not None:
                kwargs['background'] = model_config['background']
                
            response = client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content
            
            # Check for blank or empty responses and treat as temporary failure
            if not content or not content.strip():
                raise ValueError("Received blank response from API")
            
            return content
        except Exception as e:
            if attempt < max_retries - 1:
                delay = base_delay * (2 ** attempt)
                logging.warning(f"API error on attempt {attempt + 1}/{max_retries}. Retrying in {delay} seconds... Error: {e}")
                time.sleep(delay)
            else:
                logging.error(f"API error persisted after {max_retries} retries: {e}")
                return None

def get_prediction(model_key, question_details, formatted_articles, mode='direct'):
    """Generic prediction function for any model in the registry."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_key}. Available models: {list(MODEL_REGISTRY.keys())}")
    
    model_config = MODEL_REGISTRY[model_key]
    api_key = os.environ.get(model_config['api_key_env'])
    
    if not api_key:
        raise ValueError(f"Missing API key for {model_key}: {model_config['api_key_env']}")
    
    prompt_input = _prepare_prompt_input(question_details, formatted_articles, mode)
    
    # Models that don't support temperature
    temperature_unsupported_models = ['o4-mini', 'o3']
    
    if mode == 'narrative':
        prompt_template = NARRATIVE_PREDICTION
        # Only set temperature for models that support it
        temperature = None if model_key in temperature_unsupported_models else 0.5
    else:  # direct mode
        prompt_template = DIRECT_PREDICTION
        temperature = None
    
    prompt = prompt_template.format(**prompt_input)
    
    if model_config['provider'] == 'anthropic':
        return _call_anthropic_api(model_config, prompt, temperature)
    else:  # openai or openai_compatible
        return _call_openai_compatible_api(model_config, prompt, temperature)

def get_baseline_prediction(model_key, question_details):
    """Generic baseline prediction function for any model in the registry."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_key}. Available models: {list(MODEL_REGISTRY.keys())}")
    
    model_config = MODEL_REGISTRY[model_key]
    api_key = os.environ.get(model_config['api_key_env'])
    
    if not api_key:
        raise ValueError(f"Missing API key for {model_key}: {model_config['api_key_env']}")
    
    prompt_input = _prepare_prompt_input(question_details, None, 'baseline')
    prompt = DIRECT_PREDICTION_BASELINE.format(**prompt_input)
    
    if model_config['provider'] == 'anthropic':
        return _call_anthropic_api(model_config, prompt)
    else:  # openai or openai_compatible
        return _call_openai_compatible_api(model_config, prompt)
